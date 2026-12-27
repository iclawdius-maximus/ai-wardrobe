/**
 * Body photo validation & server-side hydration helpers for the Staged flow.
 *
 * Adapted from the reference `bodyPhoto` patterns (`resolveExistingBodyPhoto`,
 * `isValidBodyPhotoUrl`) so users who already have a valid body photo on file
 * in Supabase (`profiles.model_photo_url`, `profiles.body_scan_photos`,
 * `approach2_subjects`, or completed `approach2_jobs` avatar builds) are never
 * trapped in a forced re-capture loop when local AsyncStorage is cleared.
 */

import { supabase } from '../../../lib/supabase';
import { resolveApproach2StorageUri } from '../../../lib/approach2/storageUrls';
import type { AvatarProfile } from '../types';

export type BodyPhotoSource = 'camera' | 'gallery';

export interface ProfileBodyPhotoFields {
  model_photo_url?: string | null;
  body_scan_photos?: string[] | null;
  body_scan_status?: string | null;
}

export interface ExistingBodyPhotoInfo {
  hasExistingPhoto: boolean;
  existingPhotoUrl: string | null;
  source: 'model_photo_url' | 'body_scan_photos' | null;
  hasCompletedScan: boolean;
}

interface Approach2SubjectRow {
  subject_id?: string | null;
  avatar_id?: string | null;
  avatar_preview_uri?: string | null;
  measurements_cm?: Record<string, number> | null;
  px_per_cm?: number | null;
  updated_at?: string | null;
}

interface Approach2AvatarJobRow {
  id?: string | null;
  payload?: Record<string, unknown> | null;
  render_uri?: string | null;
  result?: Record<string, unknown> | null;
  created_at?: string | null;
}

const VIDEO_EXT_RE = /\.(mp4|mov|m4v|webm|avi|mkv)(\?.*)?$/i;
const REMOTE_PHOTO_SCHEME_RE = /^(?:r2|https?):\/\//i;

export const REMOTE_HYDRATION_TIMEOUT_MS = 4000;

/**
 * Returns true if the URL is a non-empty photo/image URL and NOT a video file
 * (preserving the rule that .mp4/.mov body-scan videos must not be treated as
 * still body photos). Accepts canonical `r2://`, `https://`, `http://`, and
 * local `file://` URIs.
 */
export function isValidBodyPhotoUrl(url: string | null | undefined): url is string {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (!trimmed) return false;
  if (VIDEO_EXT_RE.test(trimmed)) return false;
  return true;
}

/**
 * Returns true if the URL is a valid remote/server-readable body photo URI
 * (`r2://`, `https://`, or `http://`) — excludes device-local `file://` /
 * `ph://` / `content://` paths that only exist on the originating device.
 */
export function isRemoteBodyPhotoUrl(url: string | null | undefined): url is string {
  if (!isValidBodyPhotoUrl(url)) return false;
  return REMOTE_PHOTO_SCHEME_RE.test(url.trim());
}

/**
 * Detect whether a user profile already has a usable body photo on file, checking
 * `model_photo_url` first and falling back to any valid non-video image in
 * `body_scan_photos`.
 */
export function resolveExistingBodyPhoto(
  profile: ProfileBodyPhotoFields | null | undefined,
): ExistingBodyPhotoInfo {
  if (!profile) {
    return {
      hasExistingPhoto: false,
      existingPhotoUrl: null,
      source: null,
      hasCompletedScan: false,
    };
  }

  const hasCompletedScan = profile.body_scan_status === 'complete';

  if (isValidBodyPhotoUrl(profile.model_photo_url)) {
    return {
      hasExistingPhoto: true,
      existingPhotoUrl: profile.model_photo_url.trim(),
      source: 'model_photo_url',
      hasCompletedScan,
    };
  }

  if (Array.isArray(profile.body_scan_photos)) {
    const validImage = profile.body_scan_photos.find((entry) => isValidBodyPhotoUrl(entry));
    if (validImage) {
      return {
        hasExistingPhoto: true,
        existingPhotoUrl: validImage.trim(),
        source: 'body_scan_photos',
        hasCompletedScan,
      };
    }
  }

  return {
    hasExistingPhoto: false,
    existingPhotoUrl: null,
    source: null,
    hasCompletedScan,
  };
}

function subjectRowToAvatarProfile(row: Approach2SubjectRow): AvatarProfile | null {
  if (!row || !isValidBodyPhotoUrl(row.avatar_preview_uri)) return null;
  const subjectId = typeof row.subject_id === 'string' && row.subject_id.trim()
    ? row.subject_id.trim()
    : null;
  if (!subjectId) return null;
  const previewUri = row.avatar_preview_uri.trim();
  const avatarId =
    typeof row.avatar_id === 'string' && row.avatar_id.trim()
      ? row.avatar_id.trim()
      : `av_${subjectId}_mode3a`;
  const pxPerCm =
    typeof row.px_per_cm === 'number' && Number.isFinite(row.px_per_cm) && row.px_per_cm > 0
      ? row.px_per_cm
      : 4.8;
  const measurementsCm =
    row.measurements_cm && typeof row.measurements_cm === 'object' && !Array.isArray(row.measurements_cm)
      ? row.measurements_cm
      : undefined;

  return {
    avatarId,
    subjectId,
    frontImageUrl: previewUri,
    avatarUri: previewUri,
    pxPerCm,
    measurementsCm,
    createdAt: typeof row.updated_at === 'string' && row.updated_at ? row.updated_at : new Date().toISOString(),
  };
}

function avatarJobRowToAvatarProfile(row: Approach2AvatarJobRow): AvatarProfile | null {
  if (!row) return null;
  const payload = (row.payload && typeof row.payload === 'object' ? row.payload : {}) as Record<
    string,
    unknown
  >;
  const result = (row.result && typeof row.result === 'object' ? row.result : {}) as Record<
    string,
    unknown
  >;

  const renderUri = isValidBodyPhotoUrl(row.render_uri) ? row.render_uri.trim() : null;
  const previewUri = isValidBodyPhotoUrl(result.preview_uri as string | null | undefined)
    ? String(result.preview_uri).trim()
    : null;
  const payloadFront = isValidBodyPhotoUrl(payload.front_image_url as string | null | undefined)
    ? String(payload.front_image_url).trim()
    : null;

  const avatarUri = renderUri || previewUri || payloadFront;
  if (!avatarUri) return null;

  const subjectId =
    typeof payload.subject_id === 'string' && payload.subject_id.trim()
      ? payload.subject_id.trim()
      : `subj_hydrated_${String(row.id || 'remote').slice(0, 8)}`;
  const avatarId =
    typeof payload.avatar_id === 'string' && payload.avatar_id.trim()
      ? payload.avatar_id.trim()
      : `av_${subjectId}_mode3a`;
  const bodyHeightPx =
    typeof result.body_height_px === 'number' ? result.body_height_px : undefined;

  return {
    avatarId,
    subjectId,
    frontImageUrl: payloadFront || avatarUri,
    avatarUri,
    pxPerCm: 4.8,
    bodyHeightPx,
    createdAt: typeof row.created_at === 'string' && row.created_at ? row.created_at : new Date().toISOString(),
  };
}

async function querySupabaseForExistingAvatar(
  preferredSubjectId?: string,
): Promise<AvatarProfile | null> {
  // 1. Authenticated user's `profiles` row (model_photo_url or body_scan_photos)
  try {
    const sessionRes = await supabase.auth?.getSession?.();
    const userId = sessionRes?.data?.session?.user?.id;
    if (userId) {
      let profileRow: ProfileBodyPhotoFields | null = null;
      const primary = await supabase
        .from('profiles')
        .select('model_photo_url, body_scan_photos, body_scan_status')
        .eq('id', userId)
        .maybeSingle();

      if (!primary.error && primary.data) {
        profileRow = primary.data as ProfileBodyPhotoFields;
      } else if (primary.error) {
        // Fallback when `model_photo_url` column is absent on older schemas
        const fallback = await supabase
          .from('profiles')
          .select('body_scan_photos, body_scan_status')
          .eq('id', userId)
          .maybeSingle();
        if (!fallback.error && fallback.data) {
          profileRow = fallback.data as ProfileBodyPhotoFields;
        }
      }

      const resolved = resolveExistingBodyPhoto(profileRow);
      if (resolved.hasExistingPhoto && resolved.existingPhotoUrl) {
        return {
          avatarId: `av_${userId}_profile`,
          subjectId: preferredSubjectId?.trim() || userId,
          frontImageUrl: resolved.existingPhotoUrl,
          avatarUri: resolved.existingPhotoUrl,
          pxPerCm: 4.8,
          createdAt: new Date().toISOString(),
        };
      }
    }
  } catch {
    // Non-fatal: auth may be parked or offline; continue to subject/job fallbacks.
  }

  // 2. `approach2_subjects` (anon SELECT enabled; matches staged-flow installs with auth parked)
  try {
    if (preferredSubjectId?.trim()) {
      const exact = await supabase
        .from('approach2_subjects')
        .select('subject_id, avatar_id, avatar_preview_uri, measurements_cm, px_per_cm, updated_at')
        .eq('subject_id', preferredSubjectId.trim())
        .maybeSingle();
      if (!exact.error && exact.data) {
        const mapped = subjectRowToAvatarProfile(exact.data as Approach2SubjectRow);
        if (mapped) return mapped;
      }
    }

    const recentSubjects = await supabase
      .from('approach2_subjects')
      .select('subject_id, avatar_id, avatar_preview_uri, measurements_cm, px_per_cm, updated_at')
      .not('avatar_preview_uri', 'is', null)
      .order('updated_at', { ascending: false })
      .limit(10);

    if (!recentSubjects.error && Array.isArray(recentSubjects.data)) {
      const rows = recentSubjects.data as Approach2SubjectRow[];
      // Prefer server-readable remote URIs (r2://, https://) over stale device-local file:// URIs
      for (const row of rows) {
        if (isRemoteBodyPhotoUrl(row.avatar_preview_uri)) {
          const mapped = subjectRowToAvatarProfile(row);
          if (mapped) return mapped;
        }
      }
      for (const row of rows) {
        const mapped = subjectRowToAvatarProfile(row);
        if (mapped) return mapped;
      }
    }
  } catch {
    // Non-fatal; continue to completed avatar jobs fallback.
  }

  // 3. Completed `approach2_jobs` (`job_type = 'avatar'`, `status = 'complete'`)
  // Auth Gate v1 privacy guard: only match jobs belonging to the caller's own
  // `preferredSubjectId` so a fresh logged-out install never hydrates another
  // user's avatar from the shared job table.
  if (preferredSubjectId?.trim()) {
    try {
      const recentJobs = await supabase
        .from('approach2_jobs')
        .select('id, payload, render_uri, result, created_at')
        .eq('job_type', 'avatar')
        .eq('status', 'complete')
        .order('created_at', { ascending: false })
        .limit(10);

      if (!recentJobs.error && Array.isArray(recentJobs.data)) {
        const rows = recentJobs.data as Approach2AvatarJobRow[];
        const matching = rows.find(
          (r) =>
            r?.payload &&
            typeof r.payload === 'object' &&
            (r.payload as Record<string, unknown>).subject_id === preferredSubjectId.trim(),
        );
        if (matching) {
          const mapped = avatarJobRowToAvatarProfile(matching);
          if (mapped) return mapped;
        }
      }
    } catch {
      // Non-fatal fail-open
    }
  }

  return null;
}

/**
 * Hydrate an existing valid body photo / studio twin from Supabase when local
 * AsyncStorage is empty or missing an avatar. Always fails open (returns `null`)
 * on network/RLS errors or timeout so offline startup is never blocked.
 */
async function hydrateSignedAvatarUris(
  profile: AvatarProfile | null,
): Promise<AvatarProfile | null> {
  if (!profile) return null;
  const [signedAvatarUri, signedFrontUri] = await Promise.all([
    resolveApproach2StorageUri(profile.avatarUri),
    resolveApproach2StorageUri(profile.frontImageUrl),
  ]);
  if (
    signedAvatarUri === profile.avatarUri &&
    signedFrontUri === profile.frontImageUrl
  ) {
    return profile;
  }
  return {
    ...profile,
    avatarUri: signedAvatarUri,
    frontImageUrl: signedFrontUri,
  };
}

export async function fetchExistingBodyPhotoFromSupabase(
  preferredSubjectId?: string,
  options: { timeoutMs?: number } = {},
): Promise<AvatarProfile | null> {
  const timeoutMs = options.timeoutMs ?? REMOTE_HYDRATION_TIMEOUT_MS;
  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    const timeoutPromise = new Promise<null>((resolve) => {
      timer = setTimeout(() => resolve(null), timeoutMs);
    });
    const raw = await Promise.race([
      querySupabaseForExistingAvatar(preferredSubjectId),
      timeoutPromise,
    ]);
    return await hydrateSignedAvatarUris(raw);
  } catch {
    return null;
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
  }
}
