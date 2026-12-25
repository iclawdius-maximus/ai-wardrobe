/**
 * Style onboarding persistence — USER-scope style preferences (Onboard v2).
 *
 * SCOPE (differs from Style Prefs v1): the f7827e4 stylePreferences module
 * is DEVICE-scoped (style_preferences table keyed by device_id / subject id).
 * The onboarding flow's selections are USER-LEVEL as per the onboarding spec
 * and are persisted on a per-user record: the `user_style_preferences`
 * Supabase table, keyed by `user_ref`.
 *
 * USER IDENTITY: `user_ref` is the app's stable user identifier — today the
 * staged-flow subject id from wardrobeStore (auth is parked per
 * app/_layout.tsx since 2026-12-02; the same identity approach2_subjects and
 * the device-scope style_preferences table use). When auth ships, the
 * userRef parameters at the load/save seams below are the single place to
 * swap in the auth user id
 * (migrating any existing subject-keyed rows is a follow-up concern).
 *
 * DATA MODEL: two independent arrays on one row —
 *   - selfStyleIds   (stage 1): "What styles do you enjoy wearing?"
 *   - partnerStyleIds (stage 2): "What style preferences do you enjoy in partners?"
 *   - onboardCompleted: set on final confirm; the two-stage modal must never
 *     re-show to a user who finished or explicitly skipped it.
 *
 * RELATION TO STYLE PREFS v1 (device scope): v1's Settings style-pills
 * editor and its style_ids array remain the device-scope feature and keep
 * working unchanged. Intended merge semantics (parent review note, also
 * documented in the migration + styleGrammarBridge): outfit generation
 * should eventually PREFER the user-scope selfStyleIds when populated,
 * falling back to the device-scope array. Partner style ids are captured
 * for partner-facing features and are NOT read by outfit generation.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';

const MIRROR_KEY = '@ai_wardrobe_style_onboarding_v1';

export interface StyleOnboardingRecord {
  selfStyleIds: string[];
  partnerStyleIds: string[];
  onboardCompleted: boolean;
}

const EMPTY_RECORD: StyleOnboardingRecord = {
  selfStyleIds: [],
  partnerStyleIds: [],
  onboardCompleted: false,
};

function sanitizeIds(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((v): v is string => typeof v === 'string' && v.length > 0)
    : [];
}

export function sanitizeRecord(value: unknown): StyleOnboardingRecord {
  if (!value || typeof value !== 'object') return EMPTY_RECORD;
  const rec = value as Partial<StyleOnboardingRecord>;
  return {
    selfStyleIds: sanitizeIds(rec.selfStyleIds),
    partnerStyleIds: sanitizeIds(rec.partnerStyleIds),
    onboardCompleted: Boolean(rec.onboardCompleted),
  };
}

/* Mirror helpers (AsyncStorage mirror mirrors stylePreferences' offline
 * pattern: instant reopen + offline reads; Supabase is primary). */

export async function readLocalOnboardingMirror(): Promise<StyleOnboardingRecord> {
  try {
    const raw = await AsyncStorage.getItem(MIRROR_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    return sanitizeRecord(parsed);
  } catch {
    return EMPTY_RECORD;
  }
}

async function writeLocalMirror(record: StyleOnboardingRecord): Promise<void> {
  try {
    await AsyncStorage.setItem(MIRROR_KEY, JSON.stringify(record));
  } catch {
    // non-fatal: mirror is a cache, primary is Supabase
  }
}

/**
 * Load the user's onboarding record: server-first, falling back to the local
 * mirror on any failure (same contract as stylePreferences.loadStylePrefs).
 * `userRef` comes from wardrobeStore (subject id = the app's user identity).
 */
export async function loadStyleOnboarding(
  userRef?: string | null,
): Promise<StyleOnboardingRecord> {
  const ref = userRef?.trim();
  if (!ref) return readLocalOnboardingMirror();
  try {
    const res = await supabase
      .from('user_style_preferences')
      .select('self_style_ids, partner_style_ids, onboard_completed')
      .eq('user_ref', ref)
      .maybeSingle();
    if (!res.error && res.data) {
      const row = res.data as {
        self_style_ids?: unknown;
        partner_style_ids?: unknown;
        onboard_completed?: unknown;
      };
      const record: StyleOnboardingRecord = {
        selfStyleIds: sanitizeIds(row.self_style_ids),
        partnerStyleIds: sanitizeIds(row.partner_style_ids),
        onboardCompleted: Boolean(row.onboard_completed),
      };
      await writeLocalMirror(record);
      return record;
    }
  } catch {
    // fall through to mirror
  }
  return readLocalOnboardingMirror();
}

/**
 * Persist the onboarding selections server-side (upsert on user_ref — the
 * "user/profile record" write for this flow) and refresh the local mirror.
 * Called ONCE at stage 2's final confirm/skip; stage 1 merely carries its
 * selection forward into stage 2's state.
 */
export async function saveStyleOnboarding(
  userRef: string | null | undefined,
  selfStyleIds: string[],
  partnerStyleIds: string[],
  onboardCompleted: boolean,
): Promise<void> {
  const record: StyleOnboardingRecord = {
    selfStyleIds,
    partnerStyleIds,
    onboardCompleted,
  };
  await writeLocalMirror(record);
  const ref = userRef?.trim();
  if (!ref) return; // mirror-only when no user identity yet (pre-bootstrap)
  try {
    const { error } = await supabase
      .from('user_style_preferences')
      .upsert(
        {
          user_ref: ref,
          self_style_ids: record.selfStyleIds,
          partner_style_ids: record.partnerStyleIds,
          onboard_completed: record.onboardCompleted,
        },
        { onConflict: 'user_ref' },
      );
    if (error) {
      console.warn('[styleOnboarding] upsert failed; local mirror kept', error.message);
    }
  } catch (e) {
    console.warn('[styleOnboarding] upsert threw; local mirror kept', e);
  }
}
