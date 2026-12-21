/**
 * Client for the self-hosted engine's avatar + garment digitization jobs.
 *
 * All AI processing runs on the engine (Fly) + worker (RunPod) — nothing on-device.
 *
 * - POST /v2/avatar (mode3a "real-matte"): BiRefNet person matte + clean studio
 *   background → person-only body twin ("studio twin"). Result URL is a public
 *   Supabase storage URL for `avatar_twin.png`.
 * - POST /v2/garments/digitize: garment cutout (RGBA, background removed) +
 *   measurement/normalization. Result exposes `cutout_uri`.
 *
 * Both jobs emit per-stage progress (stage_history + stage_estimates), which the
 * caller pipes into <StageProgressChecklist> so the user sees every completed
 * stage — not just the one currently running.
 */

import { ENGINE_BASE_URL } from '../rendering/FashnService';

/** Canonical engine pipeline stage order (from worker DEFAULT_*_STAGE_ESTIMATES). */
export const ENGINE_STAGES = [
  'upload_ack',
  'pod_boot',
  'cutout',
  'measure',
  'normalize',
  'enrich',
] as const;

export type EngineStage = (typeof ENGINE_STAGES)[number];

/** App garment type → engine GarmentSlot literal. */
export const GARMENT_SLOT_MAP = {
  top: 'inner_top',
  bottom: 'bottom',
  dress: 'one_piece',
  outerwear: 'outerwear',
  shoes: 'shoes',
  accessory: 'accessories',
} as const;

export interface EngineStageRow {
  stage: string;
  state: 'done' | 'active' | 'pending' | 'skipped';
  seconds?: number;
}

export interface EngineJobStageUpdate {
  stage: string;
  stageHistory: Array<{ stage: string; seconds?: number }>;
  stageEstimates: Record<string, number>;
  status: string;
}

export interface AvatarJobSubmission {
  job_id: string;
  stage_estimates: Record<string, number>;
}

export interface AvatarJobResult {
  preview_uri: string;
  body_height_px?: number;
  method?: string;
}

export interface DigitizeJobResult {
  cutout_uri: string;
  cutout_method?: string;
  edges_clean?: boolean;
}

/**
 * Build deterministic checklist rows for display:
 * 1. Stages in canonical order (union of estimates/history), then any unknown stages.
 * 2. Stages present in history -> done (with seconds).
 * 3. Current stage -> active.
 * 4. Stages with 0 estimate and not in history -> skipped.
 * 5. Remaining -> pending.
 */
export function deriveStageRows(
  stageEstimates: Record<string, number>,
  stageHistory: Array<{ stage: string; seconds?: number }>,
  currentStage?: string
): EngineStageRow[] {
  const historySeconds = new Map<string, number | undefined>();
  for (const entry of stageHistory) {
    if (!historySeconds.has(entry.stage)) {
      historySeconds.set(entry.stage, entry.seconds);
    }
  }
  if (currentStage && !historySeconds.has(currentStage)) {
    historySeconds.set(currentStage, undefined);
  }

  const known = new Set<string>(ENGINE_STAGES);
  const ordered: string[] = [];
  for (const stage of ENGINE_STAGES) {
    if (stage in stageEstimates || historySeconds.has(stage)) ordered.push(stage);
  }
  for (const stage of historySeconds.keys()) {
    if (!known.has(stage)) ordered.push(stage);
  }

  return ordered.map((stage) => {
    const inHistory = !(stage === currentStage && !stageHistory.some((h) => h.stage === stage));
    if (inHistory && (stageHistory.some((h) => h.stage === stage) || stage === currentStage)) {
      if (stageHistory.some((h) => h.stage === stage)) {
        return { stage, state: 'done' as const, seconds: historySeconds.get(stage) };
      }
    }
    if (stage === currentStage) {
      return { stage, state: 'active' as const };
    }
    if ((stageEstimates[stage] ?? 1) === 0) {
      return { stage, state: 'skipped' as const };
    }
    return { stage, state: 'pending' as const };
  });
}

function normalizeStageUpdate(job: Record<string, unknown>): EngineJobStageUpdate {
  const result = (job.result ?? {}) as Record<string, unknown>;
  const history = Array.isArray(job.stage_history)
    ? (job.stage_history as Array<{ stage: string; seconds?: number }>)
    : Array.isArray(result.stage_history)
      ? (result.stage_history as Array<{ stage: string; seconds?: number }>)
      : [];
  const estimates =
    (job.stage_estimates as Record<string, number>) ??
    (result.stage_estimates as Record<string, number>) ??
    {};
  const stage = typeof job.stage === 'string' ? job.stage : '';
  return {
    stage,
    stageHistory: history.filter((h) => h && typeof h.stage === 'string'),
    stageEstimates: estimates && typeof estimates === 'object' ? estimates : {},
    status: typeof job.status === 'string' ? job.status : '',
  };
}

async function engineFetch(path: string, init?: RequestInit): Promise<Record<string, unknown>> {
  const response = await fetch(`${ENGINE_BASE_URL}${path}`, init);
  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw new Error(`Engine request failed (${response.status}): ${body.slice(0, 300)}`);
  }
  return (await response.json()) as Record<string, unknown>;
}

/**
 * Submit + poll an engine job with per-stage progress callbacks.
 * Resolves with the final job payload once status === 'complete'.
 */
export async function runEngineJob(
  submitPath: string,
  body: Record<string, unknown>,
  onStage?: (update: EngineJobStageUpdate) => void,
  opts: { pollIntervalMs?: number; maxAttempts?: number; baseUrl?: string } = {}
): Promise<Record<string, unknown>> {
  const pollIntervalMs = opts.pollIntervalMs ?? 2000;
  const maxAttempts = opts.maxAttempts ?? 225;

  const admitted = await engineFetch(submitPath, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const jobId = typeof admitted.job_id === 'string' ? admitted.job_id.trim() : '';
  if (!jobId) throw new Error('Engine job submit failed: no job_id returned');

  if (admitted.stage_estimates && typeof admitted.stage_estimates === 'object') {
    onStage?.({
      stage: 'queued',
      stageHistory: [],
      stageEstimates: admitted.stage_estimates as Record<string, number>,
      status: 'queued',
    });
  }

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const job = await engineFetch(`/v2/jobs/${encodeURIComponent(jobId)}`);
    const update = normalizeStageUpdate(job);
    if (update.stage) onStage?.(update);

    if (update.status === 'complete') return job;
    if (update.status === 'failed') {
      throw new Error(`Engine job failed: ${String(job.error ?? 'unknown error').slice(0, 300)}`);
    }
    if (attempt < maxAttempts) {
      await new Promise((resolve) => setTimeout(resolve, pollIntervalMs));
    }
  }
  throw new Error('Engine job timed out');
}

/** Person-only studio twin from a raw full-body photo URL. */
export async function processAvatarTwin(
  subjectId: string,
  frontImageUrl: string,
  onStage?: (update: EngineJobStageUpdate) => void
): Promise<AvatarJobResult> {
  const job = (await runEngineJob(
    '/v2/avatar',
    { subject_id: subjectId, front_image_url: frontImageUrl, mode: 'mode3a' },
    onStage
  )) as { result?: AvatarJobResult; render_uri?: string | null };
  const result: Partial<AvatarJobResult> = job.result ?? {};
  const previewUri = (result.preview_uri ?? job.render_uri ?? '').trim();
  if (!previewUri) throw new Error('Avatar job completed without preview_uri');
  return { ...result, preview_uri: previewUri };
}

/** Background-removed garment cutout + measurements. */
export async function digitizeGarment(
  params: {
    garmentId: string;
    subjectId: string;
    name: string;
    imageUrl: string;
    slot: keyof typeof GARMENT_SLOT_MAP;
    color?: string | null;
  },
  onStage?: (update: EngineJobStageUpdate) => void
): Promise<DigitizeJobResult> {
  const job = (await runEngineJob(
    '/v2/garments/digitize',
    {
      garment_id: params.garmentId,
      subject_id: params.subjectId,
      name: params.name,
      image_url: params.imageUrl,
      slot: GARMENT_SLOT_MAP[params.slot],
      size_label: 'M',
      source: 'flat-lay',
    },
    onStage
  )) as { result?: DigitizeJobResult; cutout_uri?: string | null };
  const result: Partial<DigitizeJobResult> = job.result ?? {};
  const cutoutUri = (result.cutout_uri ?? job.cutout_uri ?? '').trim();
  if (!cutoutUri) throw new Error('Digitize job completed without cutout_uri');
  return { ...result, cutout_uri: cutoutUri };
}
