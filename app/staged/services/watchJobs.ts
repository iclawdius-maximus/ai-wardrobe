/**
 * Watch render jobs (Watches v1) — mirrors `app/staged/services/hairJobs.ts`.
 *
 * Enqueues `watch_render` via `POST /v2/avatar/{avatar_id}/watches/render`
 * (with Supabase `approach2_jobs` direct-enqueue fallback), polls to terminal
 * state, and enforces the seam-fail fallback rule:
 *   - On `WATCH_SEAM_CHECK_FAILED` / transient failure, retries ONCE.
 *   - Never replaces a previously displayed render on failure.
 *
 * OUTFIT INVARIANT: jobs here are strictly `watch_render` — never `outfit_render`
 * or VTON. Nothing here calls `runOutfitRenderStage`.
 */

import { enqueueJob } from '../../../lib/approach2/queue';
import { withEnginePostTimeout } from './hairJobs';
import { isAuthenticatedHairRef } from './hairPreferences';
import { ENGINE_BASE_URL, pollEngineOrSupabaseJob } from './stagedPipeline';

export const WATCH_RENDER_JOB_TYPE = 'watch_render';
export const AUTH_REQUIRED_FOR_WATCH_RENDER = 'AUTH_REQUIRED_FOR_WATCH_RENDER';
const WATCH_RENDER_TIMEOUT_MS = 480_000;

export type WatchWristSide = 'left' | 'right';

export interface WatchRenderRequest {
  userRef: string;
  avatarId: string;
  subjectId?: string;
  watchId: string;
  watchPlateUri: string;
  baseAvatarUri: string;
  poseId?: string;
  wrist?: WatchWristSide;
  watchStyleId?: string;
  caseMm?: number;
  seed?: number;
}

export interface WatchRenderResult {
  watchRenderUri: string;
  watchLayerUri: string | null;
  watchPlateUri: string;
  poseId: string;
  wrist: WatchWristSide;
  seamPassed: boolean;
  retriedOnce: boolean;
}

function buildWatchRenderPayload(req: WatchRenderRequest): Record<string, unknown> {
  return {
    user_ref: req.userRef,
    avatar_id: req.avatarId,
    ...(req.subjectId ? { subject_id: req.subjectId } : {}),
    watch_id: req.watchId,
    watch_plate_uri: req.watchPlateUri,
    base_avatar_uri: req.baseAvatarUri,
    pose_id: req.poseId || 'wrist_show',
    wrist: req.wrist || 'left',
    watch_style_id: req.watchStyleId || 'custom_upload',
    case_mm: req.caseMm ?? 40.0,
    seam_check: true,
    seed: req.seed ?? 42,
  };
}

/**
 * Admit one `watch_render` job (engine POST → Supabase direct enqueue fallback).
 * Hard-blocks non-auth identities (`userRef` must start with `auth_`).
 */
export async function enqueueWatchRenderJob(
  req: WatchRenderRequest,
): Promise<string> {
  if (!isAuthenticatedHairRef(req.userRef)) {
    console.warn(
      '[watchJobs] blocked watch_render enqueue for non-auth user_ref:',
      req.userRef || '(empty)',
    );
    throw new Error(AUTH_REQUIRED_FOR_WATCH_RENDER);
  }
  const body = buildWatchRenderPayload(req);
  let jobId: string | null = null;
  try {
    const res = await fetch(
      `${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(req.avatarId)}/watches/render`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: withEnginePostTimeout(),
      },
    );
    if (res.ok) {
      const data = (await res.json()) as Record<string, unknown>;
      if (typeof data.job_id === 'string' && data.job_id.trim()) {
        jobId = data.job_id.trim();
      }
    }
  } catch {
    // Fall through to direct enqueue
  }
  if (!jobId) {
    jobId = await enqueueJob(WATCH_RENDER_JOB_TYPE, body);
  }
  return jobId;
}

export function extractWatchRenderUris(
  resObj: Record<string, unknown>,
  fallbackRenderUri?: string | null,
): {
  watchRenderUri: string | null;
  watchLayerUri: string | null;
  watchPlateUri: string | null;
  poseId: string;
  wrist: WatchWristSide;
  seamPassed: boolean;
} {
  const watchRenderUri =
    (typeof resObj.watch_render_uri === 'string' && resObj.watch_render_uri) ||
    (typeof fallbackRenderUri === 'string' && fallbackRenderUri) ||
    null;
  const watchLayerUri =
    (typeof resObj.watch_layer_uri === 'string' && resObj.watch_layer_uri) ||
    null;
  const watchPlateUri =
    (typeof resObj.watch_plate_uri === 'string' && resObj.watch_plate_uri) ||
    null;
  const poseId =
    typeof resObj.pose_id === 'string' && resObj.pose_id.trim()
      ? resObj.pose_id.trim()
      : 'wrist_show';
  const rawWrist = String(resObj.wrist ?? '').trim().toLowerCase();
  const wrist: WatchWristSide = rawWrist === 'right' ? 'right' : 'left';
  const seam = resObj.seam_check;
  const seamPassed =
    seam === undefined ? Boolean(watchRenderUri) : seam === true || seam === 'passed';
  return {
    watchRenderUri,
    watchLayerUri,
    watchPlateUri,
    poseId,
    wrist,
    seamPassed,
  };
}

/**
 * Poll ONE `watch_render` job to terminal state and validate the seam contract.
 */
export async function pollWatchRenderJob(
  jobId: string,
  fallbackPlateUri: string,
  onStage?: (stage: string) => void,
): Promise<WatchRenderResult> {
  onStage?.('rendering');
  const done = await pollEngineOrSupabaseJob(
    jobId,
    WATCH_RENDER_TIMEOUT_MS,
    { onProgress: (stage: string) => onStage?.(stage) },
    { pollIntervalMs: 10_000 },
  );
  if (done.status === 'failed') {
    throw new Error(done.error || 'WATCH_RENDER_FAILED');
  }
  const resObj = (done.result || {}) as Record<string, unknown>;
  const uris = extractWatchRenderUris(resObj, done.render_uri ?? null);
  if (!uris.watchRenderUri) throw new Error('WATCH_RENDER_INCOMPLETE');
  if (!uris.seamPassed) throw new Error('WATCH_SEAM_CHECK_FAILED');
  return {
    watchRenderUri: uris.watchRenderUri,
    watchLayerUri: uris.watchLayerUri,
    watchPlateUri: uris.watchPlateUri || fallbackPlateUri,
    poseId: uris.poseId,
    wrist: uris.wrist,
    seamPassed: true,
    retriedOnce: false,
  };
}

/**
 * Render with seam-fail fallback:
 *   attempt 1 → seam fail → keep previous render intact + ONE auto-retry →
 *   attempt 2 fail → throw so caller shows retry without overwriting previous render.
 */
export async function renderWatchWithSeamFallback(
  req: WatchRenderRequest,
  onStage?: (stage: string) => void,
): Promise<WatchRenderResult> {
  try {
    const jobId = await enqueueWatchRenderJob(req);
    return await pollWatchRenderJob(jobId, req.watchPlateUri, onStage);
  } catch (firstErr) {
    const retryable =
      firstErr instanceof Error &&
      (firstErr.message === 'WATCH_SEAM_CHECK_FAILED' ||
        firstErr.message === 'WATCH_RENDER_FAILED' ||
        firstErr.message === 'WATCH_RENDER_INCOMPLETE' ||
        firstErr.message === 'TIMEOUT');
    if (!retryable) throw firstErr;
    onStage?.('seam_retry');
    const retryReq: WatchRenderRequest = {
      ...req,
      seed: (req.seed ?? 42) + 137,
    };
    const jobId2 = await enqueueWatchRenderJob(retryReq);
    const second = await pollWatchRenderJob(jobId2, req.watchPlateUri, onStage);
    return { ...second, retriedOnce: true };
  }
}
