/**
 * Hair preferences persistence (Hairstyles v1, Plan B).
 *
 * Persistence model MIRRORS stylePreferences.ts (Style Prefs v1):
 * - Primary store: Supabase `user_hair_preferences` table, keyed by
 *   user_ref (the staged-flow subject/device identity — same scope
 *   approach2_subjects and user_style_preferences use; auth parked).
 * - Mirror: AsyncStorage `@ai_wardrobe_hair_prefs_v1` for offline reads.
 * - RLS: permissive anon policies per
 *   supabase/migrations/20261225120000_user_hair_preferences.sql.
 *
 * HAIR DATA NEVER TOUCHES OUTFIT RENDERS (spec decision 2): nothing in
 * outfitGen/stagedPipeline reads this module or the table. Garment renders
 * run against the BODY PLATE exclusively — a hair change cannot invalidate
 * or re-render any outfit. Asserted by __tests__/staged/HairInvariants.test.ts.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';

const MIRROR_KEY = '@ai_wardrobe_hair_prefs_v1';
const ANON_USER_KEY = '@ai_wardrobe_hair_user_ref';

export interface HairPreferencesRecord {
  hairstyleId: string;
  hairColor: string;
  favorites: string[];
}

const EMPTY: HairPreferencesRecord = { hairstyleId: '', hairColor: '', favorites: [] };

/** True iff `userRef` is a real signed-in Supabase account scope (`auth_<uid>`).
 * All hair headshot uploads, plate segmentation, head renders, and private plate
 * probes are strictly gated behind an authenticated `auth_` identity. */
export function isAuthenticatedHairRef(userRef: string | null | undefined): boolean {
  if (typeof userRef !== 'string') return false;
  const trimmed = userRef.trim();
  return trimmed.startsWith('auth_') && trimmed.length > 'auth_'.length;
}

/** Resolve the user scope id: SIGNED-IN ACCOUNT FIRST (auth bridge —
 * stable across devices/reinstalls), then the staged-flow subjectId, else
 * a stable bootstrapped anonymous id (created on first hair use).
 *
 * Awaits `supabase.auth.getSession()` first so AsyncStorage session
 * restoration (and expired access-token refresh) completes before we ever
 * decide to fall back to a device/anon ref. Auth lookup errors are logged
 * explicitly rather than silently swallowed. */
export async function resolveHairUserId(subjectId?: string | null): Promise<string> {
  const auth = supabase.auth;
  if (auth) {
    try {
      if (typeof auth.getSession === 'function') {
        const { data: sessionData, error: sessionErr } = await auth.getSession();
        if (sessionErr) {
          console.warn(
            '[hairPreferences] getSession error:',
            sessionErr.message,
          );
        }
        const sessionUid = sessionData?.session?.user?.id?.trim();
        if (sessionUid) return `auth_${sessionUid}`;
      }
      if (typeof auth.getUser === 'function') {
        const { data, error } = await auth.getUser();
        if (error && !/Auth session missing/i.test(error.message ?? '')) {
          console.warn('[hairPreferences] getUser error:', error.message);
        }
        const uid = data?.user?.id?.trim();
        if (uid) return `auth_${uid}`;
      }
    } catch (err) {
      console.warn(
        '[hairPreferences] auth lookup threw; falling back to device scope:',
        String((err as Error)?.message ?? err),
      );
    }
  }
  const trimmed = subjectId?.trim();
  if (trimmed) return trimmed;
  try {
    const existing = await AsyncStorage.getItem(ANON_USER_KEY);
    if (existing) return existing;
    const created = `anon_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    await AsyncStorage.setItem(ANON_USER_KEY, created);
    return created;
  } catch {
    return 'anon_unknown_user';
  }
}

function sanitize(raw: unknown): HairPreferencesRecord | null {
  if (!raw || typeof raw !== 'object') return null;
  const rec = raw as Record<string, unknown>;
  const favorites = Array.isArray(rec.favorites)
    ? rec.favorites.filter((v): v is string => typeof v === 'string')
    : [];
  return {
    hairstyleId: typeof rec.hairstyleId === 'string' ? rec.hairstyleId : '',
    hairColor: typeof rec.hairColor === 'string' ? rec.hairColor : '',
    favorites,
  };
}

/** Local mirror read (offline-first, no network). */
export async function readLocalHairPrefs(): Promise<HairPreferencesRecord> {
  try {
    const raw = await AsyncStorage.getItem(MIRROR_KEY);
    return sanitize(raw ? JSON.parse(raw) : null) ?? EMPTY;
  } catch {
    return EMPTY;
  }
}

async function writeLocalMirror(prefs: HairPreferencesRecord): Promise<void> {
  try {
    await AsyncStorage.setItem(MIRROR_KEY, JSON.stringify(prefs));
  } catch {
    // non-fatal: mirror is a cache, primary is Supabase
  }
}

/**
 * Server read (user_ref row); falls back to the local mirror on any
 * failure. Returns the EMPTY record when no row exists.
 */
export async function loadHairPrefs(
  subjectId?: string | null,
  fallbackToLocal = true,
): Promise<HairPreferencesRecord> {
  try {
    const userRef = await resolveHairUserId(subjectId);
    const res = await supabase
      .from('user_hair_preferences')
      .select('hairstyle_id, hair_color, favorites')
      .eq('user_ref', userRef)
      .maybeSingle();
    const data = res.data as
      | { hairstyle_id?: string; hair_color?: string; favorites?: string[] }
      | null;
    if (!res.error && data) {
      const rec: HairPreferencesRecord = {
        hairstyleId: data.hairstyle_id ?? '',
        hairColor: data.hair_color ?? '',
        favorites: Array.isArray(data.favorites)
          ? data.favorites.filter((v) => typeof v === 'string')
          : [],
      };
      await writeLocalMirror(rec);
      return rec;
    }
  } catch {
    // fall through to mirror
  }
  if (fallbackToLocal) return readLocalHairPrefs();
  return EMPTY;
}

/** Upsert the full user_ref row and refresh the local mirror. */
async function upsertHairPrefs(
  userRef: string,
  prefs: HairPreferencesRecord,
): Promise<void> {
  await writeLocalMirror(prefs);
  try {
    const { error } = await supabase
      .from('user_hair_preferences')
      .upsert(
        {
          user_ref: userRef,
          hairstyle_id: prefs.hairstyleId,
          hair_color: prefs.hairColor,
          favorites: prefs.favorites,
        },
        { onConflict: 'user_ref' },
      );
    if (error) {
      console.warn('[hairPreferences] upsert failed; local mirror kept', error.message);
    }
  } catch (e) {
    console.warn('[hairPreferences] upsert threw; local mirror kept', e);
  }
}

/**
 * Apply (persist) the active hairstyle + colorway. Called by the picker's
 * Apply button BEFORE the single head render job is queued — persistence
 * is optimistic and never blocked by the render (failure keeps the
 * previous head; spec seam-fail rule).
 */
export async function applyHairChoice(
  hairstyleId: string,
  hairColor: string,
  subjectId?: string | null,
): Promise<HairPreferencesRecord> {
  const userRef = await resolveHairUserId(subjectId);
  const current = await loadHairPrefs(subjectId);
  const next: HairPreferencesRecord = { ...current, hairstyleId, hairColor };
  await upsertHairPrefs(userRef, next);
  return next;
}

/** Toggle a `styleId@color` favorite key; returns the resulting strip. */
export async function toggleHairFavorite(
  favoriteKey: string,
  subjectId?: string | null,
): Promise<string[]> {
  const userRef = await resolveHairUserId(subjectId);
  const current = await loadHairPrefs(subjectId);
  const favorites = current.favorites.includes(favoriteKey)
    ? current.favorites.filter((f) => f !== favoriteKey)
    : [...current.favorites, favoriteKey];
  await upsertHairPrefs(userRef, { ...current, favorites });
  return favorites;
}
