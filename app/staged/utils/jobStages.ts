import type { StageHistoryEntry } from '../types';

export const DIGITIZE_STAGE_ORDER = [
  'upload_ack',
  'pod_boot',
  'cutout',
  'measure',
  'normalize',
  'enrich',
  'complete',
] as const;

export const AVATAR_STAGE_ORDER = [
  'upload_ack',
  'pod_boot',
  'cutout',
  'measure',
  'normalize',
  'enrich',
  'complete',
] as const;

export const DEFAULT_DIGITIZE_STAGE_ESTIMATES: Record<string, number> = {
  upload_ack: 0,
  pod_boot: 0,
  cutout: 20,
  measure: 15,
  normalize: 0,
  enrich: 3,
};

export const DEFAULT_AVATAR_STAGE_ESTIMATES: Record<string, number> = {
  upload_ack: 0,
  pod_boot: 0,
  cutout: 18,
  measure: 12,
  normalize: 0,
  enrich: 3,
};

const QUEUE_STAGE_LABELS: Record<string, string> = {
  upload_ack: 'Upload received',
  uploading: 'Uploading photo…',
  queued: 'Queued',
  requeued_after_restart: 'Queued',
  waiting_slot: 'Waiting for slot',
  pod_boot: 'Booting GPU…',
  claimed_by_colab_l4: 'Booting GPU…',
  cutout: 'Removing background…',
  measure: 'Measure & normalize…',
  normalize: 'Measure & normalize…',
  measure_and_normalize: 'Measure & normalize…',
  usable: 'Enhancing…',
  enrich: 'Enhancing…',
  complete: 'Complete',
  failed: 'Failed',
  failed_qa: 'Failed',
};

export interface RetryStageInfo {
  retrying: boolean;
  retryStage: string | null;
  normalizedStage: string;
}

export function parseRetryStage(rawStage: string): RetryStageInfo {
  const clean = String(rawStage || '').trim().toLowerCase();
  if (clean.startsWith('retrying_')) {
    const inner = clean.slice('retrying_'.length) || 'cutout';
    return { retrying: true, retryStage: inner, normalizedStage: inner };
  }
  if (clean.startsWith('retry_')) {
    const inner = clean.slice('retry_'.length) || 'cutout';
    return { retrying: true, retryStage: inner, normalizedStage: inner };
  }
  return { retrying: false, retryStage: null, normalizedStage: clean };
}

/**
 * Map raw backend/worker job stages into concise human-friendly labels for
 * Garment Queue rows and live processing screens (Spec §4).
 */
export function formatQueueStageLabel(stage: string): string {
  const raw = String(stage || '').trim();
  if (!raw) return 'Queued';
  const { retrying, retryStage, normalizedStage } = parseRetryStage(raw);
  if (retrying && retryStage) {
    return `Retrying ${retryStage.replace(/_/g, ' ')}…`;
  }
  if (QUEUE_STAGE_LABELS[normalizedStage]) {
    return QUEUE_STAGE_LABELS[normalizedStage];
  }
  return raw.replace(/_/g, ' ');
}

export function digitizeStageToTickerIndex(stage: string): number {
  const { normalizedStage } = parseRetryStage(stage);
  if (normalizedStage === 'measure') return 1;
  if (normalizedStage === 'normalize' || normalizedStage === 'measure_and_normalize') return 2;
  if (normalizedStage === 'usable' || normalizedStage === 'enrich' || normalizedStage === 'complete') {
    return 3;
  }
  return 0;
}

export function avatarStageToTickerIndex(stage: string): number {
  const { normalizedStage } = parseRetryStage(stage);
  if (normalizedStage === 'measure' || normalizedStage === 'normalize') return 1;
  if (normalizedStage === 'usable' || normalizedStage === 'enrich' || normalizedStage === 'complete') {
    return 2;
  }
  return 0;
}

function mapStageToCanonicalOrderKey(stage: string): string {
  const clean = String(stage || '').trim().toLowerCase();
  if (clean === 'uploading' || clean === 'upload_ack') return 'upload_ack';
  if (clean === 'queued' || clean === 'requeued_after_restart' || clean === 'claimed_by_colab_l4' || clean === 'pod_boot') {
    return 'pod_boot';
  }
  if (clean === 'measure_and_normalize') return 'measure';
  if (clean === 'usable') return 'enrich';
  return clean;
}

export function formatRemainingEta(remainingSec: number): string {
  const rounded = Math.max(0, Math.round(remainingSec));
  if (rounded <= 1) return 'Almost done';
  if (rounded < 60) return `≈${rounded}s left`;
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return secs > 0 ? `≈${mins}m ${secs}s left` : `≈${mins}m left`;
}

export interface WeightedJobProgressInput {
  stage: string;
  stageOrder: readonly string[];
  stageEstimates?: Record<string, number>;
  stageHistory?: StageHistoryEntry[];
  elapsedSec: number;
  hasPolled: boolean;
  previousPct?: number;
  retrying?: boolean;
  retryStage?: string | null;
}

export interface WeightedJobProgressResult {
  pct: number;
  remainingSec: number | null;
  indeterminate: boolean;
  retrying: boolean;
  retryText: string | null;
  etaText: string;
  stageLabel: string;
}

/**
 * Compute honest weighted job progress from server-supplied stage estimates + live stage.
 *
 * Guarantees (Spec §4):
 * - Shimmer (`indeterminate: true`) ONLY pre-first-poll or during `pod_boot`.
 * - Monotonic percentage: NEVER goes backwards (`Math.max(previousPct, computedPct)`).
 * - Retry state holds current bar percentage and emits explicit retry text (`Retrying cutout…`).
 * - Self-correcting `≈Ns left` adjusts remaining estimates using observed `stageHistory` ratio.
 */
export function computeWeightedJobProgress(
  input: WeightedJobProgressInput,
): WeightedJobProgressResult {
  const parsed = parseRetryStage(input.stage);
  const isRetrying = Boolean(input.retrying || parsed.retrying);
  const retryStageName = input.retryStage || parsed.retryStage;
  const canonicalStage = mapStageToCanonicalOrderKey(parsed.normalizedStage);
  const stageLabel = formatQueueStageLabel(input.stage);
  const prevPct = Math.max(0, Math.min(100, Math.round(input.previousPct ?? 0)));

  if (canonicalStage === 'complete') {
    return {
      pct: 100,
      remainingSec: 0,
      indeterminate: false,
      retrying: false,
      retryText: null,
      etaText: 'Done',
      stageLabel: 'Complete',
    };
  }

  const retryText = isRetrying
    ? `Retrying ${(retryStageName || parsed.normalizedStage || 'step').replace(/_/g, ' ')}…`
    : null;

  // Indeterminate shimmer ONLY before first poll tick or while pod is booting
  const indeterminate = !input.hasPolled || parsed.normalizedStage === 'pod_boot';

  const estimates = input.stageEstimates ?? DEFAULT_DIGITIZE_STAGE_ESTIMATES;
  const activeStages = input.stageOrder.filter((s) => s !== 'complete');

  // Build weights (excluding zero-second stages except keeping minimal floor if total === 0)
  const weights: Record<string, number> = {};
  let totalWeight = 0;
  for (const st of activeStages) {
    const raw = typeof estimates[st] === 'number' && estimates[st] >= 0 ? estimates[st] : 0;
    weights[st] = raw;
    totalWeight += raw;
  }
  if (totalWeight <= 0) {
    for (const st of activeStages) {
      if (st !== 'upload_ack' && st !== 'pod_boot') {
        weights[st] = 10;
        totalWeight += 10;
      }
    }
  }

  const history = Array.isArray(input.stageHistory) ? input.stageHistory : [];
  const historyMap = new Map<string, StageHistoryEntry>();
  let completedActualSec = 0;
  let completedEstimatedSec = 0;
  for (const entry of history) {
    if (!entry || typeof entry.stage !== 'string') continue;
    historyMap.set(entry.stage, entry);
    if (!entry.skipped && typeof entry.seconds === 'number' && entry.seconds >= 0) {
      completedActualSec += entry.seconds;
      completedEstimatedSec += weights[entry.stage] ?? 0;
    }
  }

  const stageIdx = activeStages.indexOf(canonicalStage);
  let completedWeight = 0;
  let currentStageWeight = 0;
  let remainingWeight = 0;

  activeStages.forEach((st, idx) => {
    const w = weights[st] ?? 0;
    if (historyMap.has(st) || (stageIdx >= 0 && idx < stageIdx)) {
      completedWeight += w;
    } else if (idx === stageIdx) {
      currentStageWeight = w;
    } else {
      remainingWeight += w;
    }
  });

  // In-stage time elapsed beyond already completed stage history
  const inStageElapsedSec = Math.max(0, input.elapsedSec - completedActualSec);
  const inStageFrac =
    currentStageWeight > 0
      ? Math.min(0.85, inStageElapsedSec / Math.max(currentStageWeight, 1))
      : 0;

  let rawPct =
    totalWeight > 0
      ? Math.round(((completedWeight + currentStageWeight * inStageFrac) / totalWeight) * 100)
      : 0;

  // Give slight honest floor once a real non-boot stage has started
  if (!indeterminate && rawPct < 5 && stageIdx >= 0) {
    rawPct = 5;
  }
  rawPct = Math.max(0, Math.min(99, rawPct));

  // Monotonic guarantee: percentage NEVER goes backwards (including on retry)
  const pct = isRetrying ? Math.max(prevPct, rawPct) : Math.max(prevPct, rawPct);

  // Self-correcting remaining ETA using observed stage pace ratio
  const paceRatio =
    completedEstimatedSec >= 5 && completedActualSec > 0
      ? Math.max(0.5, Math.min(2.5, completedActualSec / completedEstimatedSec))
      : 1.0;

  const currentLeftSec = Math.max(1, currentStageWeight * paceRatio - inStageElapsedSec);
  const futureLeftSec = remainingWeight * paceRatio;
  const remainingSec = Math.max(1, Math.round(currentLeftSec + futureLeftSec));

  const etaText = indeterminate
    ? parsed.normalizedStage === 'pod_boot'
      ? 'Booting GPU…'
      : 'Connecting…'
    : formatRemainingEta(remainingSec);

  return {
    pct,
    remainingSec: indeterminate ? null : remainingSec,
    indeterminate,
    retrying: isRetrying,
    retryText,
    etaText,
    stageLabel,
  };
}
