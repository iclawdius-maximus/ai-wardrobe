/**
 * Hair render jobs (Hairstyles v1, Plan B) —
 *   1. Single head job on Apply: user's HEAD PLATE base × hairstyle ×
 *      colorway → a new head plate artifact (small, one job). Cache key:
 *      (user, hairstyle, color) — re-applying a favorite with the same
 *      triple reuses the cached plate instantly (no job).
 *   2. Catalog batch manifest runner (scripts/run_hair_catalog_batch.mjs +
 *      features/hairstyles/head_template_batch_manifest.json): ONE
 *      pre-rendered head per (hairstyle × color) on the GENERIC neutral
 *      head, fired OFF-BY-DEFAULT when render capacity is confirmed
 *      (report). Deck cards read the generated templates when present
 *      (hairTemplateAssets) and fall back to exemplar crops until then.
 *
 * SEAM QUALITY RULE (spec, the #1 failure band): the composited result is
 * validated; on seam-check failure the PREVIOUS head is kept silently and
 * the job is requeued ONCE; a second failure surfaces only the retry
 * option — a bad composite is NEVER displayed.
 *
 * OUTFIT INVARIANT (spec decision 2): jobs here are `head_render` /
 * `avatar_plate_segmentation` only — NEVER outfit_render/vton. Nothing in
 * this module (or anywhere in the hair feature) calls runOutfitRenderStage
 * or writes garments/outfits. Asserted by
 * __tests__/staged/HairInvariants.test.ts.
 */

import { enqueueJob } from '../../../lib/approach2/queue';
import { isAuthenticatedHairRef } from './hairPreferences';
import { ENGINE_BASE_URL, pollEngineOrSupabaseJob } from './stagedPipeline';

export const HEAD_RENDER_JOB_TYPE = 'head_render';
export const AUTH_REQUIRED_FOR_HEAD_RENDER = 'AUTH_REQUIRED_FOR_HEAD_RENDER';
const HEAD_RENDER_TIMEOUT_MS = 480_000; // small job; avatar-build-class budget

/** Hermes/RN lacks AbortSignal.timeout — timer-based engine POST timeout
 * (same shape as stagedPipeline.withPostTimeout, standalone for hair modules). */
export function withEnginePostTimeout(timeoutMs = 45_000): AbortSignal {
  const combo = new AbortController();
  const t = setTimeout(() => combo.abort(new Error('Engine POST timeout')), timeoutMs);
  try { (t as unknown as { unref?: () => void }).unref?.(); } catch {}
  return combo.signal;
}

export interface HeadRenderRequest {
  userRef: string;
  avatarId: string;
  headPlateUri: string;
  bodyPlateUri: string | null;
  hairstyleId: string;
  hairColor: string;
}

export interface HeadRenderResult {
  headPlateUri: string;
  compositeUri: string | null;
  seamPassed: boolean;
  retriedOnce: boolean;
}

function runForRequest(req: HeadRenderRequest): Record<string, unknown> {
  return {
    user_ref: req.userRef,
    avatar_id: req.avatarId,
    base_head_plate_uri: req.headPlateUri,
    hairstyle_id: req.hairstyleId,
    hair_color: req.hairColor,
    seam_check: true, // worker MUST run the neck-line/scale/lighting gate (spec)
  };
}

/** One admission attempt (engine POST → Supabase direct enqueue fallback).
 * Hard-blocks non-auth identities (`userRef` must start with `auth_`). */
export async function enqueueHeadRenderJob(req: HeadRenderRequest): Promise<string> {
  if (!isAuthenticatedHairRef(req.userRef)) {
    console.warn(
      '[hairJobs] blocked head_render enqueue for non-auth user_ref:',
      req.userRef || '(empty)',
    );
    throw new Error(AUTH_REQUIRED_FOR_HEAD_RENDER);
  }
  let jobId: string | null = null;
  try {
    const res = await fetch(`${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(req.avatarId)}/head`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(runForRequest(req)),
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
    jobId = await enqueueJob(HEAD_RENDER_JOB_TYPE, runForRequest(req));
  }
  return jobId;
}

function extractPlateUris(resObj: Record<string, unknown>): {
  headPlateUri: string | null;
  compositeUri: string | null;
  seamPassed: boolean;
} {
  const head =
    (typeof resObj.head_plate_uri === 'string' && resObj.head_plate_uri) ||
    (typeof resObj.head_uri === 'string' && resObj.head_uri) ||
    null;
  const composite =
    (typeof resObj.composite_uri === 'string' && resObj.composite_uri) ||
    (typeof resObj.composed_uri === 'string' && resObj.composed_uri) ||
    null;
  const seam = resObj.seam_check;
  const seamPassed = seam === undefined ? Boolean(head) : seam === true || seam === 'passed';
  return { headPlateUri: head, compositeUri: composite, seamPassed };
}

/**
 * Wait for ONE head job to a terminal state and validate it. Resolves
 * with the validated result or throws (SEAM_CHECK_FAILED / job failure) —
 * the caller (applyHairChoiceWithRender) owns the fallback/retry policy.
 */
export async function pollHeadRenderJob(
  jobId: string,
  onStage?: (stage: string) => void,
): Promise<HeadRenderResult> {
  onStage?.('rendering');
  const done = await pollEngineOrSupabaseJob(
    jobId,
    HEAD_RENDER_TIMEOUT_MS,
    { onProgress: (stage: string) => onStage?.(stage) },
    { pollIntervalMs: 10_000 },
  );
  if (done.status === 'failed') {
    throw new Error(done.error || 'HEAD_RENDER_FAILED');
  }
  const resObj = (done.result || {}) as Record<string, unknown>;
  const uris = extractPlateUris(resObj);
  if (!uris.headPlateUri) throw new Error('HEAD_RENDER_INCOMPLETE');
  if (!uris.seamPassed) throw new Error('SEAM_CHECK_FAILED');
  return {
    headPlateUri: uris.headPlateUri,
    compositeUri: uris.compositeUri,
    seamPassed: true,
    retriedOnce: false,
  };
}

/**
 * Apply flow with the seam-fail fallback policy:
 *   attempt 1 → seam fail → keep previous head + ONE auto-retry →
 *   attempt 2 fail → surface the retry option (picker re-enables; previous
 *   head intact). A bad composite is NEVER surfaced.
 */
export async function renderHeadWithSeamFallback(
  req: HeadRenderRequest,
  onStage?: (stage: string) => void,
): Promise<HeadRenderResult> {
  try {
    const first = await pollHeadRenderJob(await enqueueHeadRenderJob(req), onStage);
    return first;
  } catch (firstErr) {
    const retryable =
      firstErr instanceof Error &&
      (firstErr.message === 'SEAM_CHECK_FAILED' ||
        firstErr.message === 'HEAD_RENDER_FAILED' ||
        firstErr.message === 'HEAD_RENDER_INCOMPLETE' ||
        firstErr.message === 'TIMEOUT');
    if (!retryable) throw firstErr;
    onStage?.('seam_retry');
    const second = await pollHeadRenderJob(await enqueueHeadRenderJob(req), onStage);
    return { ...second, retriedOnce: true };
  }
}

/**
 * Generic-head catalog batch runner — ONE reusable function, not wired to
 * any UI. Called by scripts/run_hair_catalog_batch.mjs (Node side, fired
 * manually when J confirms render capacity). Enqueues a `head_render` job
 * per (hairstyle × colorway) against the GENERIC neutral head plate and
 * polls each to terminal state. Returns per-item status; never throws
 * mid-batch (collected in the report).
 */
export async function runHeadCatalogBatch(
  items: Array<{
    userRef: string;
    hairstyleId: string;
    hairColor: string;
    genericHeadPlateUri: string;
    avatarId: string;
  }>,
  onItemDone?: (index: number, status: 'complete' | 'failed', uri: string | null) => void,
): Promise<Array<{ hairstyleId: string; hairColor: string; status: string; headPlateUri: string | null }>> {
  const results: Array<{
    hairstyleId: string;
    hairColor: string;
    status: string;
    headPlateUri: string | null;
  }> = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const req: HeadRenderRequest = {
      userRef: item.userRef,
      avatarId: item.avatarId,
      headPlateUri: item.genericHeadPlateUri,
      bodyPlateUri: null,
      hairstyleId: item.hairstyleId,
      hairColor: item.hairColor,
    };
    try {
      const done = await pollHeadRenderJob(await enqueueHeadRenderJob(req));
      results.push({
        hairstyleId: item.hairstyleId,
        hairColor: item.hairColor,
        status: 'complete',
        headPlateUri: done.headPlateUri,
      });
      onItemDone?.(i, 'complete', done.headPlateUri);
    } catch (err) {
      results.push({
        hairstyleId: item.hairstyleId,
        hairColor: item.hairColor,
        status: String((err as Error)?.message ?? err),
        headPlateUri: null,
      });
      onItemDone?.(i, 'failed', null);
    }
  }
  return results;
}
