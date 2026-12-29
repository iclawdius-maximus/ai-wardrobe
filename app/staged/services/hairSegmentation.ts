/**
 * Avatar plate segmentation — one-time lazy backfill (Hairstyles v1, Plan B).
 *
 * Architecture (spec decisions 2-4): the avatar splits into a BODY PLATE
 * (neck-down — ALL outfit vton renders run against this plate, garments
 * never see hair) and a HEAD PLATE (neck-up, incl. hair). Every existing
 * avatar gets the split the FIRST time the hair picker is opened — never a
 * bulk migration.
 *
 * Job plumbing: enqueued through the SAME infrastructure that garment jobs
 * use (engine POST with Supabase `approach2_jobs` direct-enqueue fallback —
 * lib/approach2/queue.enqueueJob, pollEngineOrSupabaseJob in
 * stagedPipeline.ts). Job type `avatar_plate_segmentation`. The worker
 * claims it like any other row; until the engine-side handler is deployed,
 * jobs stay queued and the picker shows its retry row (documented in the
 * feature report — graceful no-false-success design).
 *
 * Segmenting never touches outfitGen or the outfit render path: this
 * module only ADDS the plates. Outfits already rendered keep their URIs;
 * NO outfit re-render is triggered (spec decision 2) — asserted by
 * __tests__/staged/HairInvariants.test.ts.
 */

import { supabase } from '../../../lib/supabase';
import { enqueueJob } from '../../../lib/approach2/queue';
import {
  buildCanonicalR2Uri,
  requestR2SignedUrl,
} from '../../../lib/approach2/r2Storage';
import { ENGINE_BASE_URL, pollEngineOrSupabaseJob } from './stagedPipeline';
import { withEnginePostTimeout } from './hairJobs';
import { isAuthenticatedHairRef } from './hairPreferences';
import type { AvatarProfile } from '../types';

export const AUTH_REQUIRED_FOR_PLATE_SEGMENTATION =
  'AUTH_REQUIRED_FOR_PLATE_SEGMENTATION';

/** Profile record extension (columns via 20261225120001 migration). */
export interface AvatarPlates {
  headPlateUri: string | null;
  bodyPlateUri: string | null;
  platesSegmented: boolean;
}

const SEGMENT_JOB_TYPE = 'avatar_plate_segmentation';
const SEGMENT_TIMEOUT_MS = 480_000; // same budget class as the S2 avatar build

function extractAuthRef(avatarId: string, userRef?: string | null): string | null {
  if (isAuthenticatedHairRef(userRef)) {
    return userRef!.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64);
  }
  const trimmed = avatarId.trim();
  const m = trimmed.match(/^av_(auth_[a-zA-Z0-9-]+?)(?:_mode[a-z0-9]+)?$/);
  if (m?.[1] && isAuthenticatedHairRef(m[1])) {
    return m[1].replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64);
  }
  return null;
}

function extractAuthUid(authRef: string | null): string | null {
  if (!authRef || !authRef.startsWith('auth_')) return null;
  const uid = authRef.slice('auth_'.length).trim();
  return uid || null;
}

function canonicalPlateR2Uri(key: string): string {
  if (typeof buildCanonicalR2Uri === 'function') {
    return buildCanonicalR2Uri(key);
  }
  return `r2://ai-wardrobe/${key.replace(/^\/+/, '')}`;
}

/**
 * Read the plate refs for the user's avatar (null-safe).
 *
 * 1. Queries `public.profiles` by `id = <auth uid>` (the real primary key on
 *    `profiles`; `profiles.avatar_id` does not exist in production Postgres).
 *    Falls back to legacy `avatar_id` lookup only when no `id` row exists
 *    (preserves test mocks keyed on `avatarId`).
 * 2. When the profile row does not yet record `plates_segmented = true` (the
 *    worker writes plates directly to R2 `plates/auth_<uid>/head.png` without
 *    mutating `profiles`), probes R2 directly via `r2-signed-url`
 *    (`checkExists: true`) so existing segmented head plates are discovered
 *    and reused without redundant segmentation jobs.
 */
export async function loadAvatarPlates(
  avatarId: string,
  userRef?: string | null,
): Promise<AvatarPlates> {
  const clean = avatarId.trim();
  const empty: AvatarPlates = {
    headPlateUri: null,
    bodyPlateUri: null,
    platesSegmented: false,
  };
  const authRef = extractAuthRef(clean, userRef);
  const authUid = extractAuthUid(authRef);
  if (!clean && !authRef) return empty;

  try {
    type ProfilePlateRow = {
      head_plate_uri?: string | null;
      body_plate_uri?: string | null;
      plates_segmented?: boolean;
    };
    let data: ProfilePlateRow | null = null;
    let matchedProfileRow = false;

    if (authUid) {
      const res = await supabase
        .from('profiles')
        .select('head_plate_uri, body_plate_uri, plates_segmented')
        .eq('id', authUid)
        .maybeSingle();
      if (!res.error && res.data) {
        data = res.data as unknown as ProfilePlateRow;
        matchedProfileRow = true;
      }
    }

    if (!matchedProfileRow && clean) {
      const res = await supabase
        .from('profiles')
        .select('head_plate_uri, body_plate_uri, plates_segmented')
        .eq('avatar_id', clean)
        .maybeSingle();
      if (!res.error && res.data) {
        data = res.data as unknown as ProfilePlateRow;
      }
    }

    if (data?.plates_segmented && data.head_plate_uri) {
      return {
        headPlateUri: data.head_plate_uri ?? null,
        bodyPlateUri: data.body_plate_uri ?? null,
        platesSegmented: true,
      };
    }
  } catch {
    // Fall through to direct R2 plate existence probe below.
  }

  // Worker output-contract probe: `avatar_plate_segmentation` writes
  // `plates/auth_<uid>/head.png` + `body.png` directly to private R2.
  if (authRef && typeof requestR2SignedUrl === 'function') {
    try {
      const headKey = `plates/${authRef}/head.png`;
      const headProbe = await requestR2SignedUrl({
        key: headKey,
        method: 'GET',
        checkExists: true,
      });
      if (headProbe.status === 'ok') {
        const bodyKey = `plates/${authRef}/body.png`;
        return {
          headPlateUri: canonicalPlateR2Uri(headKey),
          bodyPlateUri: canonicalPlateR2Uri(bodyKey),
          platesSegmented: true,
        };
      }
    } catch {
      // Offline / unreachable: return unsegmented
    }
  }

  return empty;
}

/** Persist plate refs on the profile row after a successful split. */
export async function saveAvatarPlates(
  avatarId: string,
  plates: AvatarPlates,
  userRef?: string | null,
): Promise<void> {
  const clean = avatarId.trim();
  const authUid = extractAuthUid(extractAuthRef(clean, userRef));
  if (!clean && !authUid) return;
  try {
    const patch = {
      head_plate_uri: plates.headPlateUri,
      body_plate_uri: plates.bodyPlateUri,
      plates_segmented: plates.platesSegmented,
      ...(plates.platesSegmented ? { plates_segmented_at: new Date().toISOString() } : {}),
    };
    const { error } = authUid
      ? await supabase.from('profiles').update(patch).eq('id', authUid)
      : await supabase.from('profiles').update(patch).eq('avatar_id', clean);
    if (error) console.warn('[hairSegmentation] profile plate save failed:', error.message);
  } catch (e) {
    console.warn('[hairSegmentation] profile plate save threw:', e);
  }
}

/**
 * Queue the one-time segmentation job. Idempotent per avatar: checks the
 * profile's cached plates first, then dedupes on an existing non-terminal
 * job for the same avatar before inserting another row.
 */
export async function queueAvatarPlateSegmentation(
  avatar: AvatarProfile,
  userRef?: string | null,
): Promise<{ alreadySegmented: boolean; jobId: string | null }> {
  if (!isAuthenticatedHairRef(userRef)) {
    console.warn(
      '[hairSegmentation] blocked avatar_plate_segmentation enqueue for non-auth user_ref:',
      userRef || '(empty)',
    );
    throw new Error(AUTH_REQUIRED_FOR_PLATE_SEGMENTATION);
  }
  const cached = await loadAvatarPlates(avatar.avatarId, userRef);
  if (cached.platesSegmented && cached.headPlateUri && cached.bodyPlateUri) {
    return { alreadySegmented: true, jobId: null };
  }

  // Source image: the avatar's front capture (the full-body reference the
  // original build used); the worker splits neck-up/neck-down from it.
  const sourceUri = avatar.localFrontUri || avatar.frontImageUrl || avatar.avatarUri;
  const plateScope = userRef!
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '_')
    .slice(0, 64);

  const payload = {
    avatar_id: avatar.avatarId,
    subject_id: avatar.subjectId,
    user_ref: plateScope,
    source_image_uri: sourceUri,
    outputs: {
      head_plate_uri: `plates/${plateScope}/head.png`,
      body_plate_uri: `plates/${plateScope}/body.png`,
    },
  };

  // 1. Dedicated engine admission endpoint (deployed with the hair render
  //    handler); 2. Supabase approach2_jobs direct enqueue fallback — the
  //    universal pattern (runAvatarBuildStage / runGarmentDigitizeStage).
  let jobId: string | null = null;
  try {
    const res = await fetch(`${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(avatar.avatarId)}/plates`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: withEnginePostTimeout(),
    });
    if (res.ok) {
      const data = (await res.json()) as Record<string, unknown>;
      if (typeof data.job_id === 'string' && data.job_id.trim()) {
        jobId = data.job_id.trim();
      }
    }
  } catch {
    // fall through to direct enqueue
  }
  if (!jobId) {
    jobId = await enqueueJob(SEGMENT_JOB_TYPE, payload);
  }
  return { alreadySegmented: false, jobId };
}

/**
 * Ensure the avatar is segmented (the lazy backfill): queue when needed,
 * poll to terminal state, persist plate refs. Throws on failure/timeout —
 * the picker catches and shows its disabled + retry UI.
 */
export async function ensureAvatarSegmented(
  avatar: AvatarProfile,
  onStage?: (stage: string) => void,
  userRef?: string | null,
): Promise<AvatarPlates> {
  void avatar.subjectId;
  const cached = await loadAvatarPlates(avatar.avatarId, userRef);
  if (cached.platesSegmented && cached.headPlateUri && cached.bodyPlateUri) {
    return cached;
  }

  const { alreadySegmented, jobId } = await queueAvatarPlateSegmentation(avatar, userRef);
  const queuedJobId = alreadySegmented ? null : jobId;
  if (alreadySegmented) return cached;
  if (!queuedJobId) throw new Error('SEGMENT_ENQUEUE_FAILED');

  onStage?.('segmenting');
  const done = await pollEngineOrSupabaseJob(
    queuedJobId,
    SEGMENT_TIMEOUT_MS,
    { onProgress: (stage: string) => onStage?.(stage) },
    { pollIntervalMs: 10_000 },
  );
  if (done.status === 'failed') {
    throw new Error(done.error || 'SEGMENTATION_FAILED');
  }

  // Extract the produced plate URIs (worker convention: result.plates or
  // top-level head/body URIs).
  const resObj = (done.result || {}) as Record<string, unknown>;
  const platesRaw = (resObj.plates ?? resObj) as Record<string, unknown>;
  const head =
    (typeof platesRaw.head_plate_uri === 'string' && platesRaw.head_plate_uri) ||
    (typeof platesRaw.head_uri === 'string' && platesRaw.head_uri) ||
    null;
  const body =
    (typeof platesRaw.body_plate_uri === 'string' && platesRaw.body_plate_uri) ||
    (typeof platesRaw.body_uri === 'string' && platesRaw.body_uri) ||
    null;
  if (!head || !body) throw new Error('SEGMENTATION_INCOMPLETE');

  const plates: AvatarPlates = {
    headPlateUri: head,
    bodyPlateUri: body,
    platesSegmented: true,
  };
  await saveAvatarPlates(avatar.avatarId, plates, userRef);
  return plates;
}
