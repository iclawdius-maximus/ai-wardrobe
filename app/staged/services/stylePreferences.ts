/**
 * Style preferences storage — device-scoped persistence (Style Preferences v1).
 *
 * Persistence model MIRRORS the app's staged-flow conventions:
 * - Primary store: Supabase `style_preferences` table, keyed by device_id
 *   (the subject/device identity the staged flow already carries — see
 *   wardrobeStore.generateSubjectId(), the same scope approach2_subjects uses
 *   with anon RLS; auth is parked per app/_layout.tsx, so per-user scope is
 *   not applicable yet).
 * - Mirror: AsyncStorage `@ai_wardrobe_style_prefs_v1` for offline reads and
 *   instant reopen, following wardrobeStore's STORAGE_KEY pattern.
 * - RLS: permissive anon policies per supabase/migrations/20261224...
 *   _style_preferences.sql (matches 20261208101000_anon_subjects_upsert_rls).
 *
 * On device identity: subjectId from wardrobeStore is used when available.
 * For a logged-out install before the staged flow generates a subject, the
 * module falls back to a bootstrapped anonymous id that is stable per device.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';

const MIRROR_KEY = '@ai_wardrobe_style_prefs_v1';
const ANON_DEVICE_KEY = '@ai_wardrobe_device_id';

/** Resolve the device scope id: staged-flow subjectId when known, else a
 * stable bootstrapped anonymous id (created on first use). */
export async function resolveDeviceId(subjectId?: string | null): Promise<string> {
  const trimmed = subjectId?.trim();
  if (trimmed) return trimmed;
  try {
    const existing = await AsyncStorage.getItem(ANON_DEVICE_KEY);
    if (existing) return existing;
    const created = `anon_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    await AsyncStorage.setItem(ANON_DEVICE_KEY, created);
    return created;
  } catch {
    return 'anon_unknown_device';
  }
}

/** Local mirror read (offline-first, no network). */
export async function readLocalStylePrefs(): Promise<string[]> {
  try {
    const raw = await AsyncStorage.getItem(MIRROR_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    if (Array.isArray(parsed)) return parsed.filter((v): v is string => typeof v === 'string');
  } catch {
    // corrupt/unreadable mirror — treat as empty
  }
  return [];
}

async function writeLocalMirror(styleIds: string[]): Promise<void> {
  try {
    await AsyncStorage.setItem(MIRROR_KEY, JSON.stringify(styleIds));
  } catch {
    // non-fatal: mirror is a cache, primary is Supabase
  }
}

/** Server read; falls back to the local mirror on any failure. */
export async function loadStylePrefs(
  subjectId?: string | null,
  fallbackToLocal = true,
): Promise<string[]> {
  try {
    const deviceId = await resolveDeviceId(subjectId);
    const res = await supabase
      .from('style_preferences')
      .select('style_ids')
      .eq('device_id', deviceId)
      .maybeSingle();
    const data = res.data as { style_ids?: string[] } | null;
    if (!res.error && data?.style_ids) {
      const ids = data.style_ids.filter((v) => typeof v === 'string');
      await writeLocalMirror(ids);
      return ids;
    }
  } catch {
    // fall through to mirror
  }
  if (fallbackToLocal) return readLocalStylePrefs();
  return [];
}

/**
 * Toggle a single style id server-side (upsert, matching the per-device row
 * model) and refresh the local mirror. Returns the resulting id array.
 */
export async function toggleStylePref(
  styleId: string,
  enabled: boolean,
  subjectId?: string | null,
): Promise<string[]> {
  const deviceId = await resolveDeviceId(subjectId);
  const current = subjectId !== undefined ? await loadStylePrefs(subjectId) : [];
  const next = enabled
    ? current.includes(styleId)
      ? current
      : [...current, styleId]
    : current.filter((id) => id !== styleId);
  await writeLocalMirror(next);
  try {
    const upsert: { device_id: string; style_ids: string[] } = {
      device_id: deviceId,
      style_ids: next,
    };
    const { error } = await supabase
      .from('style_preferences')
      .upsert(upsert, { onConflict: 'device_id' });
    if (error) {
      console.warn('[stylePreferences] upsert failed; local mirror kept', error.message);
    }
  } catch (e) {
    console.warn('[stylePreferences] upsert threw; local mirror kept', e);
  }
  return next;
}
