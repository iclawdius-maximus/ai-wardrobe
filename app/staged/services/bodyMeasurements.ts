/**
 * Body measurements persistence (Body Measurements v1).
 *
 * Persistence model MIRRORS hairPreferences.ts (Hairstyles v1 + privacy lockdown):
 * - Primary store: Supabase `user_body_measurements` table keyed by `user_ref`
 *   (`auth_<uid>` when signed in; staged-flow `subjectId` or bootstrapped anon
 *   ref pre-login).
 * - Mirror: AsyncStorage `@ai_wardrobe_body_measurements_v1` for instant
 *   offline-first hydration and cross-restart persistence even before sign-in.
 * - RLS: post-privacy-lockdown policies per
 *   supabase/migrations/20261226171500_user_body_measurements.sql — NO public/anon
 *   SELECT/UPDATE/DELETE; authenticated users read/write/delete ONLY their own
 *   `auth_<uid>` row; anon INSERT permitted for pre-login first-write.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';
import {
  deriveBodyType,
  formatBodyTypeLabel,
  isPositiveNumber,
  type MeasurementGender,
} from './bodyTypeLogic';

const MIRROR_KEY = '@ai_wardrobe_body_measurements_v1';
const ANON_USER_KEY = '@ai_wardrobe_body_meas_user_ref';

export interface BodyMeasurementsRecord {
  shoulders: number | null;
  hips: number | null;
  waist: number | null;
  height: number | null;
  weight: number | null;
  gender: MeasurementGender | null;
}

export const EMPTY_BODY_MEASUREMENTS: BodyMeasurementsRecord = {
  shoulders: null,
  hips: null,
  waist: null,
  height: null,
  weight: null,
  gender: null,
};

/**
 * Resolve the user scope id: SIGNED-IN ACCOUNT FIRST (`auth_<uid>`), then
 * staged-flow `subjectId`, else a stable bootstrapped anonymous id.
 * Mirrors `resolveHairUserId` in hairPreferences.ts.
 */
export async function resolveBodyMeasurementsUserId(
  subjectId?: string | null,
): Promise<string> {
  const auth = supabase.auth;
  if (auth) {
    try {
      if (typeof auth.getSession === 'function') {
        const { data: sessionData, error: sessionErr } = await auth.getSession();
        if (sessionErr) {
          console.warn(
            '[bodyMeasurements] getSession error:',
            sessionErr.message,
          );
        }
        const sessionUid = sessionData?.session?.user?.id?.trim();
        if (sessionUid) return `auth_${sessionUid}`;
      }
      if (typeof auth.getUser === 'function') {
        const { data, error } = await auth.getUser();
        if (error && !/Auth session missing/i.test(error.message ?? '')) {
          console.warn('[bodyMeasurements] getUser error:', error.message);
        }
        const uid = data?.user?.id?.trim();
        if (uid) return `auth_${uid}`;
      }
    } catch (err) {
      console.warn(
        '[bodyMeasurements] auth lookup threw; falling back to device scope:',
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

function toPositiveOrNull(raw: unknown): number | null {
  if (raw === null || raw === undefined || raw === '') return null;
  const n = typeof raw === 'number' ? raw : Number(raw);
  return isPositiveNumber(n) ? n : null;
}

function toGenderOrNull(raw: unknown): MeasurementGender | null {
  return raw === 'female' || raw === 'male' ? raw : null;
}

function sanitize(raw: unknown): BodyMeasurementsRecord | null {
  if (!raw || typeof raw !== 'object') return null;
  const rec = raw as Record<string, unknown>;
  return {
    shoulders: toPositiveOrNull(rec.shoulders),
    hips: toPositiveOrNull(rec.hips),
    waist: toPositiveOrNull(rec.waist),
    height: toPositiveOrNull(rec.height),
    weight: toPositiveOrNull(rec.weight),
    gender: toGenderOrNull(rec.gender),
  };
}

/** Local mirror read (offline-first, no network). */
export async function readLocalBodyMeasurements(): Promise<BodyMeasurementsRecord> {
  try {
    const raw = await AsyncStorage.getItem(MIRROR_KEY);
    return sanitize(raw ? JSON.parse(raw) : null) ?? EMPTY_BODY_MEASUREMENTS;
  } catch {
    return EMPTY_BODY_MEASUREMENTS;
  }
}

async function writeLocalMirror(record: BodyMeasurementsRecord): Promise<void> {
  try {
    await AsyncStorage.setItem(MIRROR_KEY, JSON.stringify(record));
  } catch {
    // non-fatal: mirror is local cache, primary is Supabase
  }
}

/**
 * Server read (`user_body_measurements` by `user_ref`); falls back to the
 * local AsyncStorage mirror on any failure or when logged out (anon SELECT is
 * blocked by privacy lockdown RLS).
 */
export async function loadBodyMeasurements(
  subjectId?: string | null,
  fallbackToLocal = true,
): Promise<BodyMeasurementsRecord> {
  try {
    const userRef = await resolveBodyMeasurementsUserId(subjectId);
    const res = await supabase
      .from('user_body_measurements')
      .select('shoulders, hips, waist, height, weight, gender')
      .eq('user_ref', userRef)
      .maybeSingle();
    const data = res.data as Record<string, unknown> | null;
    if (!res.error && data) {
      const rec = sanitize(data) ?? EMPTY_BODY_MEASUREMENTS;
      await writeLocalMirror(rec);
      return rec;
    }
  } catch {
    // fall through to local mirror
  }
  if (fallbackToLocal) return readLocalBodyMeasurements();
  return EMPTY_BODY_MEASUREMENTS;
}

/**
 * Persist all six fields to AsyncStorage mirror first (optimistic, guarantees
 * local persistence across restarts), then upsert into Supabase
 * `user_body_measurements` onConflict `user_ref`.
 */
export async function saveBodyMeasurements(
  record: BodyMeasurementsRecord,
  subjectId?: string | null,
): Promise<BodyMeasurementsRecord> {
  const clean: BodyMeasurementsRecord = {
    shoulders: toPositiveOrNull(record.shoulders),
    hips: toPositiveOrNull(record.hips),
    waist: toPositiveOrNull(record.waist),
    height: toPositiveOrNull(record.height),
    weight: toPositiveOrNull(record.weight),
    gender: toGenderOrNull(record.gender),
  };

  await writeLocalMirror(clean);

  try {
    const userRef = await resolveBodyMeasurementsUserId(subjectId);
    const { error } = await supabase
      .from('user_body_measurements')
      .upsert(
        {
          user_ref: userRef,
          shoulders: clean.shoulders,
          hips: clean.hips,
          waist: clean.waist,
          height: clean.height,
          weight: clean.weight,
          gender: clean.gender,
        },
        { onConflict: 'user_ref' },
      );
    if (error) {
      console.warn(
        '[bodyMeasurements] upsert failed; local mirror kept',
        error.message,
      );
    }
  } catch (e) {
    console.warn('[bodyMeasurements] upsert threw; local mirror kept', e);
  }

  return clean;
}

/** Compact Settings row subtitle (e.g. "Female · Hourglass" or "65 in · 135 lb" or ""). */
export function formatBodyMeasurementsSummary(
  record: BodyMeasurementsRecord,
): string {
  const parts: string[] = [];
  if (record.gender) {
    parts.push(record.gender === 'female' ? 'Female' : 'Male');
  }
  const bodyType = deriveBodyType(record);
  if (bodyType) {
    parts.push(formatBodyTypeLabel(bodyType));
  } else if (record.height || record.weight) {
    if (record.height) parts.push(`${record.height} in`);
    if (record.weight) parts.push(`${record.weight} lb`);
  }
  return parts.join(' · ');
}
