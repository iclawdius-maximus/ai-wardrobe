/**
 * Staged First-Run Pipeline Client.
 *
 * Reuses `lib/approach2/queue.ts` (Supabase Storage `captures/<id>/` +
 * `approach2_jobs` fallback) and the Fly Engine Server
 * (`https://ai-wardrobe-approach2-engine.fly.dev`).
 *
 * Polling contract: poll job status every 10 seconds (`POLL_INTERVAL_MS = 10_000`),
 * honoring the <= 5 minute capture-to-reveal budget. Auto-retries transient errors
 * up to 2x invisibly within the owning stage.
 */

import { parseAvatarLayersPayload } from '../../../lib/approach2/pipeline';
import { traceEvent } from '../../../lib/approach2/trace';
import type { AvatarLayerAsset } from '../../../lib/approach2/types';
import {
  enqueueJob,
  pollJobUntilDone,
  uploadCaptureImage,
  type QueuedJob,
} from '../../../lib/approach2/queue';
import { isCanonicalR2Uri } from '../../../lib/approach2/r2Storage';
import { resolveApproach2StorageUri } from '../../../lib/approach2/storageUrls';
import {
  NEUTRAL_POSE_ID,
  SLOT_DISPLAY_LABEL,
  SLOT_Z_INDEX,
  type AvatarPoseSummary,
  type AvatarProfile,
  type DigitizedGarment,
  type GarmentPhotoSource,
  type LiveJobProgress,
  type PoseId,
  type QueueJobItem,
  type QueueJobStatus,
  type SavedOutfitAccessory,
  type StageHistoryEntry,
  type UiGarmentSlot,
} from '../types';
import { parseRetryStage } from '../utils/jobStages';

export const ENGINE_BASE_URL = (
  (typeof process !== 'undefined' && process.env?.EXPO_PUBLIC_APPROACH2_ENGINE_URL) ||
  'https://ai-wardrobe-approach2-engine.fly.dev'
)
  .trim()
  .replace(/\/+$/, '');

export const ENGINE_V2_BASE_URL = (
  (typeof process !== 'undefined' && process.env?.EXPO_PUBLIC_APPROACH2_ENGINE_V2_URL) ||
  'https://ai-wardrobe-approach2-engine-v2.fly.dev'
)
  .trim()
  .replace(/\/+$/, '');

export const KEEP_ALIVE_ENGINE_URLS: readonly string[] = Array.from(
  new Set([ENGINE_BASE_URL, ENGINE_V2_BASE_URL].filter(Boolean)),
);

export const POLL_INTERVAL_MS = 10_000;
export const DIGITIZE_POLL_INTERVAL_MS = 2_000;
export const LIVE_STAGE_POLL_INTERVAL_MS = 2_000;
export const KEEP_ALIVE_INTERVAL_MS = 45_000; // <60s so both engines stay well inside the 120s hard-fuse window
export const PREWARM_RELEASE_GUARD_MS = 15_000; // D1 fix: never release within 15s of a foreground/Generate prewarm trigger
export const ENGINE_POST_TIMEOUT_MS = 45_000; // hard cap on engine submits — stalled fetches never hang the stage

let lastPrewarmTriggerAtMs = 0;

export function markPrewarmTrigger(nowMs: number = Date.now()): void {
  lastPrewarmTriggerAtMs = nowMs;
}

export function getLastPrewarmTriggerAtMs(): number {
  return lastPrewarmTriggerAtMs;
}

export function resetPrewarmTriggerTimestampForTests(): void {
  lastPrewarmTriggerAtMs = 0;
}

function withPostTimeout(signal?: AbortSignal): AbortSignal {
  // Hermes (RN) has NO AbortSignal.timeout and NO DOMException — both crashed the
  // engine POST on-device with "undefined is not a function" (J incident 2026-12-24,
  // proven via server-receivable traces). Timer-based implementation instead.
  const combo = new AbortController();
  if (!signal) {
    const t = setTimeout(() => combo.abort(new Error('Engine POST timeout')), ENGINE_POST_TIMEOUT_MS);
    // unref-ish best effort: if the timer API lacks it, ignore
    try { (t as unknown as { unref?: () => void }).unref?.(); } catch {}
    return combo.signal;
  }
  const onAbort = () => {
    clearTimeout(timer);
    combo.abort(signal.reason);
  };
  const timer = setTimeout(() => combo.abort(new Error('Engine POST timeout')), ENGINE_POST_TIMEOUT_MS);
  try { (timer as unknown as { unref?: () => void }).unref?.(); } catch {}
  if (signal.aborted) {
    clearTimeout(timer);
    combo.abort(signal.reason);
    return combo.signal;
  }
  signal.addEventListener('abort', onAbort, { once: true });
  return combo.signal;
}
export const STAGE_JOB_TIMEOUT_MS = {
  avatar: 480_000, // S2: 8 min cold-boot coverage
  digitize: 900_000, // S4: 15 min (J 2026-12-04: slow RunPod cold boots ran 6-33 min; 5-min cap showed false failures)
  render: 540_000, // S5: 9 min (sequential FASHN passes per garment + QA retry)
} as const;
export const RENDER_JOB_TIMEOUT_MS = STAGE_JOB_TIMEOUT_MS.render;
export const MAX_TRANSIENT_RETRIES = 1;

export class NonRetryableStageError extends Error {
  readonly nonRetryable = true;
  constructor(message: string) {
    super(message);
    this.name = 'NonRetryableStageError';
  }
}

export interface StageJobCallbacks {
  onProgress?: (stageLabel: string, elapsedSec: number) => void;
  /** Structured live job updates emitted on admission and every poll tick (B2 / Spec §4). */
  onJobUpdate?: (update: LiveJobProgress) => void;
  signal?: AbortSignal;
  /** Optional P4 accessories applied in a single combined post-pass (not individual layers). */
  accessories?: SavedOutfitAccessory[];
}

export interface EngineJobStatus {
  job_id?: string;
  id?: string;
  job_type?: string;
  status: string;
  stage?: string;
  engine?: string | null;
  render_uri?: string | null;
  cutout_uri?: string | null;
  stage_history?: StageHistoryEntry[] | null;
  stage_estimates?: Record<string, number> | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
}

function parseStageEstimates(raw: unknown): Record<string, number> | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
      out[k] = v;
    }
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

function parseStageHistory(raw: unknown): StageHistoryEntry[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: StageHistoryEntry[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    if (typeof rec.stage === 'string' && typeof rec.seconds === 'number') {
      out.push({
        stage: rec.stage,
        seconds: rec.seconds,
        ...(typeof rec.skipped === 'boolean' ? { skipped: rec.skipped } : {}),
      });
    }
  }
  return out;
}

function extractCutoutUri(data: EngineJobStatus): string | null {
  if (typeof data.cutout_uri === 'string' && data.cutout_uri.trim()) {
    return data.cutout_uri.trim();
  }
  const res = data.result;
  if (res && typeof res === 'object') {
    const cu = (res as Record<string, unknown>).cutout_uri;
    if (typeof cu === 'string' && cu.trim()) return cu.trim();
  }
  if (typeof data.render_uri === 'string' && data.render_uri.trim()) {
    return data.render_uri.trim();
  }
  return null;
}

function sanitizeGarmentPhotoSource(
  raw: unknown,
  fallback: GarmentPhotoSource = 'flat-lay',
): GarmentPhotoSource {
  if (typeof raw !== 'string') return fallback;
  const val = raw.trim().toLowerCase();
  if (val === 'model' || val === 'worn' || val === 'on-model' || val === 'on_model') {
    return 'model';
  }
  if (val === 'flat-lay' || val === 'flat_lay' || val === 'flatlay' || val === 'flat') {
    return 'flat-lay';
  }
  return fallback;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new Error('CANCELLED');
  }
}

async function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) throw new Error('CANCELLED');
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('CANCELLED'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export async function pollEngineOrSupabaseJob(
  jobId: string,
  timeoutMs: number,
  callbacks: StageJobCallbacks = {},
  options: {
    pollIntervalMs?: number;
    estimatedSec?: number;
    stageEstimates?: Record<string, number>;
  } = {},
): Promise<EngineJobStatus> {
  const pollIntervalMs = options.pollIntervalMs ?? POLL_INTERVAL_MS;
  const started = Date.now();
  const deadline = started + timeoutMs;
  let lastEstimates = options.stageEstimates;

  const emitUpdate = (data: EngineJobStatus, elapsedSec: number) => {
    const resObj = (data.result || {}) as Record<string, unknown>;
    const rawStage = String(data.stage ?? data.status ?? 'working');
    const retryInfo = parseRetryStage(rawStage);
    const est =
      parseStageEstimates(data.stage_estimates) ??
      parseStageEstimates(resObj.stage_estimates) ??
      lastEstimates;
    if (est) lastEstimates = est;
    const hist =
      parseStageHistory(data.stage_history) ?? parseStageHistory(resObj.stage_history);
    const cutoutUri = extractCutoutUri(data);
    callbacks.onProgress?.(rawStage, elapsedSec);
    callbacks.onJobUpdate?.({
      jobId,
      status: String(data.status || 'pending'),
      stage: rawStage,
      elapsedSec,
      estimatedSec: options.estimatedSec,
      stageEstimates: est,
      stageHistory: hist,
      cutoutUri,
      retrying: retryInfo.retrying,
      retryStage: retryInfo.retryStage,
      hasPolled: true,
    });
  };

  while (Date.now() < deadline) {
    throwIfAborted(callbacks.signal);
    const elapsedSec = Math.floor((Date.now() - started) / 1000);

    // 1. Try Fly Engine Server GET /v2/jobs/{jobId}
    try {
      const res = await fetch(`${ENGINE_BASE_URL}/v2/jobs/${encodeURIComponent(jobId)}`, {
        signal: withPostTimeout(callbacks.signal),
      });
      if (res.ok) {
        const data = (await res.json()) as EngineJobStatus;
        emitUpdate(data, elapsedSec);
        if (data.status === 'complete' || data.status === 'failed') {
          return data;
        }
        await sleepWithAbort(pollIntervalMs, callbacks.signal);
        continue;
      }
    } catch (err) {
      if (
        err instanceof Error &&
        (err.message === 'CANCELLED' || (err.name === 'AbortError' && callbacks.signal?.aborted))
      ) {
        throw new Error('CANCELLED');
      }
      // Fall through to Supabase job poll
    }

    // 2. Fallback: poll Supabase `approach2_jobs` directly via existing queue helper
    try {
      const singlePoll: QueuedJob = await pollJobUntilDone(jobId, {
        timeoutMs: pollIntervalMs + 1000,
        intervalMs: pollIntervalMs,
        onUpdate: (j) => {
          emitUpdate(
            {
              job_id: j.id,
              job_type: j.jobType,
              status: j.status,
              stage: j.stage,
              render_uri: j.renderUri,
              result: j.result,
              error: j.error,
            },
            elapsedSec,
          );
        },
      });
      if (singlePoll.status === 'complete' || singlePoll.status === 'failed') {
        const terminal: EngineJobStatus = {
          job_id: singlePoll.id,
          job_type: singlePoll.jobType,
          status: singlePoll.status,
          stage: singlePoll.stage,
          render_uri: singlePoll.renderUri,
          result: singlePoll.result,
          error: singlePoll.error,
        };
        emitUpdate(terminal, elapsedSec);
        return terminal;
      }
    } catch (err) {
      if (err instanceof Error && err.message === 'CANCELLED') throw err;
      // Ignore single-poll timeout; outer loop enforces full timeoutMs
    }

    await sleepWithAbort(pollIntervalMs, callbacks.signal);
  }

  throw new NonRetryableStageError('TIMEOUT');
}

/**
 * Fetch a single job snapshot (`GET /v2/jobs/{jobId}`). Returns `null` on error.
 * Used by Closet cards to clear the `enhancing` chip once background enrich finishes.
 */
export async function fetchJobStatus(
  jobId: string,
  signal?: AbortSignal,
): Promise<EngineJobStatus | null> {
  const cleanId = jobId.trim();
  if (!cleanId) return null;
  try {
    const res = await fetch(`${ENGINE_BASE_URL}/v2/jobs/${encodeURIComponent(cleanId)}`, {
      signal: withPostTimeout(signal),
    });
    if (!res.ok) return null;
    return (await res.json()) as EngineJobStatus;
  } catch {
    return null;
  }
}

/**
 * Onboarding preboot (J 2026-12-03): fire-and-forget prewarm so the ~4-6min
 * RunPod bootstrap hides behind the user's photo-taking time. The autoscaler
 * throttles duplicate requests and the 180s idle countdown terminates unused
 * pods, so this is safe to call on every onboarding entry. Never throws.
 */
export function prewarmOnboardingPod(): void {
  void fetch(`${ENGINE_BASE_URL}/v2/prewarm`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}',
  }).catch(() => {
    // Prewarm is best-effort only; job-time fallback autoscaling still exists.
  });
}

/**
 * Pod keep-alive (J 2026-12-05 always-warm directive; 2026-12-27 dual-engine fix):
 * fire-and-forget POST /v2/prewarm to BOTH paired Fly engines on app launch,
 * hairstyle deck / staged flow foreground, and every <60s while active.
 * Engine contract: refreshes the 120s keep-alive grant (and persists it to
 * shared Postgres state); no live worker pod -> spawn one (CAS-leased so at
 * most one engine spawns); >=1 already live -> no-op spawnwise. Never throws.
 */
export function sendPodKeepAlive(subjectId?: string): void {
  const body = subjectId?.trim() ? JSON.stringify({ subject_id: subjectId.trim() }) : '{}';
  for (const baseUrl of KEEP_ALIVE_ENGINE_URLS) {
    void fetch(`${baseUrl}/v2/prewarm`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
      signal: withPostTimeout(),
    }).catch(() => {
      // Keep-alive is best-effort only; job-time fallback autoscaling still exists.
    });
  }
}

/**
 * Release always-warm protection (Spec §2; 2026-12-27 dual-engine fix):
 * fire-and-forget POST /v2/prewarm/release to BOTH paired Fly engines on
 * AppState -> background. Engine marks heartbeat stale immediately (locally
 * and in shared Postgres state). Never spawns anything; never throws.
 */
export function releasePodKeepAlive(subjectId?: string): void {
  const body = subjectId?.trim() ? JSON.stringify({ subject_id: subjectId.trim() }) : '{}';
  for (const baseUrl of KEEP_ALIVE_ENGINE_URLS) {
    void fetch(`${baseUrl}/v2/prewarm/release`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
      keepalive: true,
    }).catch(() => {
      // Release is best-effort; stale heartbeat timeout (120s) provides server fallback.
    });
  }
}

/**
 * Fetch cached per-garment full-frame RGBA layer assets for an avatar once per
 * Mirror session (`GET /v2/avatar/{avatar_id}/layers`). Returns `[]` on any error
 * so Mirror degrades gracefully to cutout-preview fallback without blocking UX.
 */
export async function fetchAvatarLayerAssets(
  avatarId: string,
  signal?: AbortSignal,
  poseId?: PoseId | string,
): Promise<AvatarLayerAsset[]> {
  const cleanId = avatarId.trim();
  if (!cleanId) return [];
  const cleanPose = (poseId ?? '').trim().toLowerCase();
  const poseQuery =
    cleanPose && cleanPose !== NEUTRAL_POSE_ID
      ? `?pose_id=${encodeURIComponent(cleanPose)}`
      : '';
  try {
    const res = await fetch(
      `${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(cleanId)}/layers${poseQuery}`,
      { signal: withPostTimeout(signal) },
    );
    if (!res.ok) {
      console.warn(
        `[staged] GET /v2/avatar/${cleanId}/layers${poseQuery} failed (${res.status})`,
      );
      return [];
    }
    const data = (await res.json()) as unknown;
    return parseAvatarLayersPayload(data);
  } catch (err) {
    if (err instanceof Error && (err.name === 'AbortError' || err.message === 'CANCELLED')) {
      return [];
    }
    console.warn('[staged] fetchAvatarLayerAssets failed:', err);
    return [];
  }
}

/**
 * Fetch available/cached avatar poses (`GET /v2/avatar/{avatar_id}/poses`).
 * Returns `[]` gracefully on error so Mirror always stays unblocked on Neutral.
 */
export async function fetchAvatarPoses(
  avatarId: string,
  signal?: AbortSignal,
): Promise<AvatarPoseSummary[]> {
  const cleanId = avatarId.trim();
  if (!cleanId) return [];
  try {
    const res = await fetch(
      `${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(cleanId)}/poses`,
      { signal: withPostTimeout(signal) },
    );
    if (!res.ok) return [];
    const data = (await res.json()) as { poses?: unknown };
    if (!Array.isArray(data?.poses)) return [];
    return data.poses
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
      .map((row) => ({
        avatarId: String(row.avatar_id ?? cleanId),
        poseId: String(row.pose_id ?? NEUTRAL_POSE_ID),
        label: String(row.label ?? row.pose_id ?? ''),
        status: String(row.status ?? 'not_generated'),
        imageUri: typeof row.image_uri === 'string' ? row.image_uri : null,
        jobId: typeof row.job_id === 'string' ? row.job_id : null,
        error: typeof row.error === 'string' ? row.error : null,
      }));
  } catch {
    return [];
  }
}

/**
 * On-demand pose generation: `POST /v2/avatar/{avatar_id}/poses/{pose_id}`.
 * The engine's `ensure_avatar_pose` is idempotent — cache hit returns `complete`
 * with `image_uri`, an active job dedups, otherwise an `avatar_pose` job is enqueued.
 * Returns the parsed response, or `null` gracefully on error so Mirror never blocks.
 */
export async function requestAvatarPose(
  avatarId: string,
  poseId: PoseId | string,
  signal?: AbortSignal,
): Promise<{
  status: string;
  cacheHit: boolean;
  imageUri: string | null;
  jobId: string | null;
} | null> {
  const cleanId = avatarId.trim();
  const cleanPose = String(poseId ?? '').trim();
  if (!cleanId || !cleanPose) return null;
  try {
    const res = await fetch(
      `${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(cleanId)}/poses/${encodeURIComponent(cleanPose)}`,
      { method: 'POST', signal: withPostTimeout(signal) },
    );
    if (!res.ok) return null;
    const data = (await res.json()) as Record<string, unknown>;
    return {
      status: String(data.status ?? 'pending'),
      cacheHit: Boolean(data.cache_hit),
      imageUri: typeof data.image_uri === 'string' ? data.image_uri : null,
      jobId: typeof data.job_id === 'string' ? data.job_id : null,
    };
  } catch {
    if (signal?.aborted) return null;
    console.warn('[staged] requestAvatarPose failed:', cleanPose);
    return null;
  }
}

function normalizeQueueStatus(raw: unknown): QueueJobStatus {
  const val = String(raw ?? '').trim().toLowerCase();
  if (val === 'running' || val === 'complete' || val === 'failed') return val;
  return 'pending';
}

/**
 * Fetch recent background & interactive jobs for a subject (`GET /v2/jobs?subject_id=...`).
 * Powers the Addendum A Garment Queue screen.
 */
export async function fetchSubjectJobs(
  subjectId: string,
  signal?: AbortSignal,
): Promise<QueueJobItem[]> {
  const cleanId = subjectId.trim();
  if (!cleanId) return [];
  try {
    const res = await fetch(
      `${ENGINE_BASE_URL}/v2/jobs?subject_id=${encodeURIComponent(cleanId)}`,
      { signal: withPostTimeout(signal) },
    );
    if (!res.ok) {
      console.warn(`[staged] GET /v2/jobs?subject_id=${cleanId} failed (${res.status})`);
      return [];
    }
    const data = (await res.json()) as { jobs?: unknown };
    const rawList = Array.isArray(data?.jobs) ? data.jobs : Array.isArray(data) ? data : [];
    const parsed: QueueJobItem[] = [];
    for (const item of rawList) {
      if (!item || typeof item !== 'object') continue;
      const row = item as Record<string, unknown>;
      const id = String(row.id ?? row.job_id ?? '').trim();
      if (!id) continue;
      parsed.push({
        id,
        jobType: String(row.job_type ?? row.jobType ?? 'outfit_render'),
        title: String(row.title ?? row.job_type ?? 'Background job'),
        status: normalizeQueueStatus(row.status),
        stage: String(row.stage ?? row.status ?? 'queued'),
        poseId:
          typeof row.pose_id === 'string'
            ? row.pose_id
            : typeof row.poseId === 'string'
              ? row.poseId
              : null,
        garmentId:
          typeof row.garment_id === 'string'
            ? row.garment_id
            : typeof row.garmentId === 'string'
              ? row.garmentId
              : null,
        engine: typeof row.engine === 'string' ? row.engine : null,
        renderUri:
          typeof row.render_uri === 'string'
            ? row.render_uri
            : typeof row.renderUri === 'string'
              ? row.renderUri
              : null,
        createdAt:
          typeof row.created_at === 'string'
            ? row.created_at
            : typeof row.createdAt === 'string'
              ? row.createdAt
              : null,
        updatedAt:
          typeof row.updated_at === 'string'
            ? row.updated_at
            : typeof row.updatedAt === 'string'
              ? row.updatedAt
              : null,
        error: typeof row.error === 'string' ? row.error : null,
      });
    }
    return parsed;
  } catch (err) {
    if (err instanceof Error && (err.name === 'AbortError' || err.message === 'CANCELLED')) {
      return [];
    }
    console.warn('[staged] fetchSubjectJobs failed:', err);
    return [];
  }
}

/**
 * Max 1 automatic retry for transient upload/engine request errors only.
 * Job TIMEOUT and terminal job failures surface immediately to the stage-owned retake UI.
 */
async function runWithSilentRetry<T>(
  fn: () => Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= MAX_TRANSIENT_RETRIES; attempt++) {
    throwIfAborted(signal);
    try {
      return await fn();
    } catch (err) {
      if (
        err instanceof NonRetryableStageError ||
        (err instanceof Error && (err.message === 'CANCELLED' || err.message === 'TIMEOUT'))
      ) {
        throw err;
      }
      lastErr = err;
      if (attempt < MAX_TRANSIENT_RETRIES) {
        await sleepWithAbort(1500, signal);
      }
    }
  }
  if (
    lastErr instanceof Error ||
    (typeof DOMException !== 'undefined' && lastErr instanceof DOMException)
  ) {
    throw lastErr;
  }
  throw new Error('STAGE_FAILED');
}

/**
 * Stage 1 -> Stage 2:
 * Uploads front capture to storage `captures/<subjectId>/` and enqueues `avatar` job (mode3a).
 */
export async function runAvatarBuildStage(
  subjectId: string,
  localFrontUri: string,
  callbacks: StageJobCallbacks = {},
): Promise<AvatarProfile> {
  return runWithSilentRetry(async () => {
    throwIfAborted(callbacks.signal);
    callbacks.onProgress?.('upload_ack', 0);
    callbacks.onJobUpdate?.({
      jobId: '',
      status: 'pending',
      stage: 'upload_ack',
      elapsedSec: 0,
      hasPolled: false,
    });

    // Upload to Supabase Storage `approach2-artifacts/captures/<subjectId>/<ts>_front.jpg`
    let frontImageUrl: string;
    try {
      frontImageUrl = await uploadCaptureImage(subjectId, 'front', localFrontUri);
    } catch (upErr) {
      void traceEvent(subjectId, 's2_upload_fail', {
        msg: String((upErr as Error)?.message ?? upErr).slice(0, 160),
      });
      throw upErr;
    }
    void traceEvent(subjectId, 's2_upload_ok', { url: frontImageUrl.slice(-48) });
    throwIfAborted(callbacks.signal);

    let avatarId = `av_${subjectId}_mode3a`;
    let jobId: string | null = null;
    let measurementsCm: Record<string, number> = {};
    let pxPerCm = 4.8;
    let estimatedSec: number | undefined;
    let stageEstimates: Record<string, number> | undefined;

    // Submit to Fly Engine POST /v2/avatar (mode3a)
    void traceEvent(subjectId, 's2_engine_post_start', {});
    try {
      const res = await fetch(`${ENGINE_BASE_URL}/v2/avatar`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          subject_id: subjectId,
          front_image_url: frontImageUrl,
          mode: 'mode3a',
        }),
        signal: withPostTimeout(callbacks.signal),
      });
      void traceEvent(subjectId, 's2_engine_post_result', { status: res.status });
      if (res.ok) {
        const data = (await res.json()) as Record<string, unknown>;
        if (typeof data.avatar_id === 'string') avatarId = data.avatar_id;
        void traceEvent(subjectId, 's2_engine_admitted', { jobId: String(data.job_id ?? '').slice(0, 8) });
        if (typeof data.job_id === 'string') jobId = data.job_id;
        if (data.measurements_cm && typeof data.measurements_cm === 'object') {
          measurementsCm = data.measurements_cm as Record<string, number>;
        }
        if (typeof data.px_per_cm === 'number' && data.px_per_cm > 0) {
          pxPerCm = data.px_per_cm;
        }
        if (typeof data.estimated_sec === 'number' && data.estimated_sec >= 0) {
          estimatedSec = data.estimated_sec;
        }
        stageEstimates = parseStageEstimates(data.stage_estimates);
      }
    } catch (err) {
      void traceEvent(subjectId, 's2_engine_post_error', {
        name: err instanceof Error ? err.name : typeof err,
        msg: String((err as Error)?.message ?? err).slice(0, 120),
      });
      // Hermes has no DOMException global — never reference it bare in a catch
      // (a ReferenceError here killed the Supabase fallback enqueue silently).
      const isEnginePostTimeout =
        err instanceof Error && err.message === 'Engine POST timeout';
      const isDomTimeoutErr =
        typeof DOMException !== 'undefined' &&
        err instanceof DOMException &&
        err.name === 'TimeoutError';
      if (isEnginePostTimeout || isDomTimeoutErr) {
        console.warn('[staged] engine POST timed out after', ENGINE_POST_TIMEOUT_MS, 'ms — falling back to direct Supabase enqueue');
      } else if (
        err instanceof Error &&
        (err.message === 'CANCELLED' || (err.name === 'AbortError' && callbacks.signal?.aborted))
      ) {
        throw new Error('CANCELLED');
      }
      // Non-timeout errors still fall through to the direct enqueue fallback (logged for surfacing)
    }

    // Fallback: enqueue directly into Supabase `approach2_jobs`
    if (!jobId) {
      try {
        jobId = await enqueueJob('avatar', {
          avatar_id: avatarId,
          subject_id: subjectId,
          front_image_url: frontImageUrl,
          mode: 'mode3a',
        });
        void traceEvent(subjectId, 's2_enqueue_ok', { jobId: jobId.slice(0, 8) });
      } catch (enqErr) {
        void traceEvent(subjectId, 's2_enqueue_fail', {
          msg: String((enqErr as Error)?.message ?? enqErr).slice(0, 160),
        });
        throw enqErr;
      }
    }

    callbacks.onJobUpdate?.({
      jobId,
      status: 'pending',
      stage: 'queued',
      elapsedSec: 0,
      estimatedSec,
      stageEstimates,
      hasPolled: false,
    });

    const done = await pollEngineOrSupabaseJob(jobId, STAGE_JOB_TIMEOUT_MS.avatar, callbacks, {
      pollIntervalMs: LIVE_STAGE_POLL_INTERVAL_MS,
      estimatedSec,
      stageEstimates,
    });
    void traceEvent(subjectId, 's2_poll_done', {
      status: done.status,
      err: String(done.error ?? '').slice(0, 100),
    });
    if (done.status === 'failed') {
      throw new NonRetryableStageError(done.error || 'AVATAR_BUILD_FAILED');
    }

    const resObj = (done.result || {}) as Record<string, unknown>;
    const rawAvatarUri =
      (typeof done.render_uri === 'string' && done.render_uri) ||
      (typeof resObj.preview_uri === 'string' && resObj.preview_uri) ||
      frontImageUrl;
    const avatarUri = isCanonicalR2Uri(rawAvatarUri)
      ? await resolveApproach2StorageUri(rawAvatarUri)
      : rawAvatarUri;
    const displayFrontImageUrl = isCanonicalR2Uri(frontImageUrl)
      ? await resolveApproach2StorageUri(frontImageUrl)
      : frontImageUrl;
    const bodyHeightPx =
      typeof resObj.body_height_px === 'number' ? resObj.body_height_px : undefined;

    return {
      avatarId,
      subjectId,
      frontImageUrl: displayFrontImageUrl,
      localFrontUri,
      avatarUri,
      pxPerCm,
      bodyHeightPx,
      measurementsCm,
      createdAt: new Date().toISOString(),
    };
  }, callbacks.signal);
}

/**
 * Stage 3 -> Stage 4 (B2 Async Admission + 2s Live Polling):
 * Uploads garment snap to `captures/<subjectId>/`, calls async `POST /v2/garments/digitize`
 * admission (returns immediately with `job_id`, `garment_id`, `estimated_sec`, `stage_estimates`),
 * then polls `GET /v2/jobs/{job_id}` every ~2s driving live UI stages + progressive cutout reveal.
 */
export async function runGarmentDigitizeStage(
  subjectId: string,
  draft: {
    localUri: string;
    slot: UiGarmentSlot;
    size: string;
    source: GarmentPhotoSource;
    category?: string;
  },
  callbacks: StageJobCallbacks = {},
): Promise<DigitizedGarment> {
  return runWithSilentRetry(async () => {
    throwIfAborted(callbacks.signal);
    callbacks.onProgress?.('upload_ack', 0);
    callbacks.onJobUpdate?.({
      jobId: '',
      status: 'pending',
      stage: 'upload_ack',
      elapsedSec: 0,
      hasPolled: false,
    });

    let garmentId = `g_${draft.slot}_${Date.now().toString(36)}`;
    const garmentImageUri = await uploadCaptureImage(
      subjectId,
      `garment_${draft.slot}`,
      draft.localUri,
    );
    throwIfAborted(callbacks.signal);

    const defaultSizeForSlot: Record<UiGarmentSlot, string> = {
      inner_top: 'M',
      bottom: '32x30',
      outerwear: 'M',
      shoes: '9.5',
      legwear: 'M/L',
      base_layer: 'S',
    };
    const sizeLabel = draft.size.trim() || defaultSizeForSlot[draft.slot] || 'M';
    const displayName = `${SLOT_DISPLAY_LABEL[draft.slot]} (${sizeLabel})`;
    const normalizeFlatlay = draft.slot === 'shoes';
    const garmentPhotoTypeInput: GarmentPhotoSource = sanitizeGarmentPhotoSource(
      draft.source,
      'flat-lay',
    );
    const normalizedCategory = draft.category?.trim().toLowerCase() || undefined;

    let jobId: string | null = null;
    let specsCm: Record<string, number> | undefined;
    let resolvedCategory: string | undefined = normalizedCategory;
    let estimatedSec: number | undefined;
    let stageEstimates: Record<string, number> | undefined;

    // Submit async admission to Fly Engine POST /v2/garments/digitize
    try {
      const res = await fetch(`${ENGINE_BASE_URL}/v2/garments/digitize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          garment_id: garmentId,
          subject_id: subjectId,
          name: displayName,
          image_url: garmentImageUri,
          garment_image_uri: garmentImageUri,
          slot: draft.slot,
          size_label: sizeLabel,
          size: sizeLabel,
          source: garmentPhotoTypeInput,
          garment_photo_type: garmentPhotoTypeInput,
          normalize_flatlay: normalizeFlatlay,
          ...(normalizedCategory ? { category: normalizedCategory } : {}),
        }),
        signal: withPostTimeout(callbacks.signal),
      });
      if (res.ok) {
        const data = (await res.json()) as Record<string, unknown>;
        if (typeof data.job_id === 'string' && data.job_id.trim()) jobId = data.job_id.trim();
        if (typeof data.garment_id === 'string' && data.garment_id.trim()) {
          garmentId = data.garment_id.trim();
        }
        if (typeof data.category === 'string' && data.category.trim()) {
          resolvedCategory = data.category.trim().toLowerCase();
        }
        if (typeof data.estimated_sec === 'number' && data.estimated_sec >= 0) {
          estimatedSec = data.estimated_sec;
        }
        stageEstimates = parseStageEstimates(data.stage_estimates);
        if (data.specs_cm && typeof data.specs_cm === 'object') {
          specsCm = data.specs_cm as Record<string, number>;
        }
      } else if (res.status >= 400 && res.status < 500) {
        throw new NonRetryableStageError(`DIGITIZE_ADMISSION_FAILED_${res.status}`);
      }
    } catch (err) {
      if (err instanceof NonRetryableStageError) throw err;
      if (
        err instanceof Error &&
        (err.message === 'CANCELLED' || (err.name === 'AbortError' && callbacks.signal?.aborted))
      ) {
        throw new Error('CANCELLED');
      }
      // Transient 5xx/network failure falls through to Supabase direct enqueue fallback
    }

    // Fallback: enqueue directly into Supabase `approach2_jobs`
    if (!jobId) {
      jobId = await enqueueJob('garment_digitize', {
        garment_id: garmentId,
        subject_id: subjectId,
        name: displayName,
        image_url: garmentImageUri,
        garment_image_uri: garmentImageUri,
        slot: draft.slot,
        size: sizeLabel,
        source: garmentPhotoTypeInput,
        garment_photo_type: garmentPhotoTypeInput,
        normalize_flatlay: normalizeFlatlay,
        ...(normalizedCategory ? { category: normalizedCategory } : {}),
      });
    }

    callbacks.onJobUpdate?.({
      jobId,
      status: 'pending',
      stage: 'queued',
      elapsedSec: 0,
      estimatedSec,
      stageEstimates,
      hasPolled: false,
    });

    const done = await pollEngineOrSupabaseJob(jobId, STAGE_JOB_TIMEOUT_MS.digitize, callbacks, {
      pollIntervalMs: DIGITIZE_POLL_INTERVAL_MS,
      estimatedSec,
      stageEstimates,
    });
    if (done.status === 'failed') {
      throw new NonRetryableStageError(done.error || 'GARMENT_DIGITIZE_FAILED');
    }

    const resObj = (done.result || {}) as Record<string, unknown>;
    const rawCutoutUri =
      (typeof done.render_uri === 'string' && done.render_uri) ||
      (typeof done.cutout_uri === 'string' && done.cutout_uri) ||
      (typeof resObj.cutout_uri === 'string' && resObj.cutout_uri) ||
      garmentImageUri;
    const cutoutUri = isCanonicalR2Uri(rawCutoutUri)
      ? await resolveApproach2StorageUri(rawCutoutUri)
      : rawCutoutUri;
    const garmentPhotoType = sanitizeGarmentPhotoSource(
      resObj.garment_photo_type,
      garmentPhotoTypeInput,
    );
    const rawOriginalImageUri =
      (typeof resObj.original_image_uri === 'string' && resObj.original_image_uri.trim()) ||
      garmentImageUri;
    const originalImageUri = isCanonicalR2Uri(rawOriginalImageUri)
      ? await resolveApproach2StorageUri(rawOriginalImageUri)
      : rawOriginalImageUri;
    const finalCategory =
      (typeof resObj.category === 'string' && resObj.category.trim().toLowerCase()) ||
      resolvedCategory;

    return {
      garmentId,
      name: displayName,
      slot: draft.slot,
      size: sizeLabel,
      ...(finalCategory ? { category: finalCategory } : {}),
      source: garmentPhotoType,
      garmentPhotoType,
      originalImageUri,
      cutoutUri,
      specsCm,
      enhancing: false,
      digitizeJobId: jobId,
      createdAt: new Date().toISOString(),
    };
  }, callbacks.signal);
}

/**
 * Stage 5 (The Reveal) & Stage 6 (Cached Closet Compose):
 * Submits `outfit_render` with cached `avatar_uri`, sorted `layers[]`, and styling defaults.
 * Checks Fly Engine render cache first (1-pass instant hit if already rendered);
 * routes single outerwear to Track 2 FASHN v1.5 and multi-layer / inner outfits to Track 1 INT8 (v34b).
 */
export async function runOutfitRenderStage(
  avatar: AvatarProfile,
  garments: DigitizedGarment[],
  callbacks: StageJobCallbacks = {},
): Promise<{
  outfitId: string;
  renderUri: string;
  engineUsed: string;
  cacheHit: boolean;
  layerAssets?: AvatarLayerAsset[];
}> {
  return runWithSilentRetry(async () => {
    throwIfAborted(callbacks.signal);
    const sorted = [...garments].sort(
      (a, b) => (SLOT_Z_INDEX[a.slot] ?? 20) - (SLOT_Z_INDEX[b.slot] ?? 20),
    );
    const outfitId = `out_${avatar.subjectId}_${sorted.map((g) => g.garmentId).join('_')}`.slice(0, 64);

    // J directive 2026-12-03 (updated after jeans-mosaic retest): ALL outfit
    // renders route through the FASHN v1.5 api model (track2_vton — FASHN-only,
    // never escalates to Track-1 Qwen). Qwen NF4 produces the "capsulated
    // mosaic" fabric corruption on multi-garment outfits (jobs 8bef053f,
    // 7e65714d); the Track-2 DAG renders multi-garment stacks sequentially
    // (one FASHN pass per garment, QA-gated), so Track-1 is now unreachable.
    const engine = 'track2_vton' as const;

    const styling = {
      tuck_mode: 'untucked' as const,
      outerwear_closure: 'open' as const,
      sleeve_style: 'full' as const,
    };

    const layersPayload = sorted.map((g) => {
      const photoType = sanitizeGarmentPhotoSource(g.garmentPhotoType ?? g.source, 'flat-lay');
      return {
        garment_id: g.garmentId,
        slot: g.slot,
        z_index: SLOT_Z_INDEX[g.slot] ?? 20,
        size: g.size,
        ...(g.category ? { category: g.category } : {}),
        image_uri: g.cutoutUri,
        garment_photo_type: photoType,
        garment_source_image_uri: g.originalImageUri || g.cutoutUri,
      };
    });

    const accessoriesPayload = (callbacks.accessories ?? [])
      .filter((a) => Boolean(a?.garmentId))
      .map((a) => ({
        garment_id: a.garmentId,
        slot: 'accessories' as const,
        z_index: SLOT_Z_INDEX.accessories,
        size: 'OS',
        ...(a.name ? { name: a.name } : {}),
        ...(a.category ? { category: a.category } : {}),
        ...(a.imageUri ? { image_uri: a.imageUri } : {}),
      }));

    // 1. Try Fly Engine /v2/outfits + /render for instant cache hit
    let jobId: string | null = null;
    try {
      const createRes = await fetch(`${ENGINE_BASE_URL}/v2/outfits`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          outfit_id: outfitId,
          avatar_id: avatar.avatarId,
          styling,
          layers: layersPayload,
          ...(accessoriesPayload.length > 0 ? { accessories: accessoriesPayload } : {}),
          body_measurements_cm: avatar.measurementsCm ?? {},
        }),
        signal: callbacks.signal,
      });

      if (createRes.ok) {
        const created = (await createRes.json()) as Record<string, unknown>;
        const persistedId = String(created.outfit_id ?? outfitId);
        const renderRes = await fetch(
          `${ENGINE_BASE_URL}/v2/outfits/${encodeURIComponent(persistedId)}/render`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              engine: 'track2_vton',
              seed: 43,
            }),
            signal: callbacks.signal,
          },
        );
        if (renderRes.ok) {
          const rp = (await renderRes.json()) as Record<string, unknown>;
          if (rp.cache_hit && typeof rp.render_uri === 'string') {
            return {
              outfitId: persistedId,
              renderUri: rp.render_uri,
              engineUsed: String(rp.engine ?? engine),
              cacheHit: true,
            };
          }
          if (typeof rp.job_id === 'string' && rp.job_id) {
            jobId = rp.job_id;
          }
        }
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw new Error('CANCELLED');
    }

    // 2. Fallback / direct Supabase `approach2_jobs` enqueue carrying verified v34b payload flags
    if (!jobId) {
      const workerPayload: Record<string, unknown> = {
        engine: 'track2_vton',
        vton_provider: 'fashn',
        aspect_fix: true,
        fit_mode: 'keyed',
        avatar_uri: avatar.avatarUri,
        avatar_id: avatar.avatarId,
        styling,
        px_per_cm: avatar.pxPerCm || 4.8,
        seed: 43,
        layers: layersPayload,
        ...(accessoriesPayload.length > 0 ? { accessories: accessoriesPayload } : {}),
      };

      jobId = await enqueueJob('outfit_render', workerPayload, outfitId);
    }

    const done = await pollEngineOrSupabaseJob(jobId, STAGE_JOB_TIMEOUT_MS.render, callbacks);
    if (done.status === 'failed' || !done.render_uri) {
      throw new NonRetryableStageError(done.error || 'OUTFIT_RENDER_FAILED');
    }

    const resObj = (done.result || {}) as Record<string, unknown>;
    const rawLayerAssets = resObj.layer_assets ?? resObj.layer_assets_written;
    const layerAssets = Array.isArray(rawLayerAssets)
      ? parseAvatarLayersPayload(rawLayerAssets)
      : undefined;

    return {
      outfitId,
      renderUri: done.render_uri,
      engineUsed: String(done.engine ?? engine),
      cacheHit: false,
      ...(layerAssets && layerAssets.length > 0 ? { layerAssets } : {}),
    };
  }, callbacks.signal);
}
