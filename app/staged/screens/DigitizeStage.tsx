import React, { useEffect, useRef, useState } from 'react';
import { ProcessingStage } from '../components/ProcessingStage';
import { runGarmentDigitizeStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import {
  SLOT_DISPLAY_LABEL,
  type DigitizedGarment,
  type LiveJobProgress,
} from '../types';
import {
  DEFAULT_DIGITIZE_STAGE_ESTIMATES,
  DIGITIZE_STAGE_ORDER,
  digitizeStageToTickerIndex,
} from '../utils/jobStages';
import {
  DIGITIZE_COACH_TITLE,
  resolveStageErrorPresentation,
  type StageErrorPresentation,
} from '../utils/stageErrors';

interface DigitizeStageProps {
  isActive: boolean;
  onDigitized: () => void;
  onCancelToSnap: () => void;
  /** Optional progressive-reveal exit to Closet once `cutout_uri` has landed. */
  onLeaveToCloset?: () => void;
}

const DIGITIZE_TICKER = [
  'Cleaning background',
  'Measuring against your body',
  'Sizing fit calibration',
  'Added to your closet',
];

/**
 * S4 — Adding to closet (B2 Async Admission + Live Staged Progress + Progressive Reveal):
 * - Immediately renders optimistic local thumbnail with "Removing background…" overlay (<1s).
 * - Admits async `POST /v2/garments/digitize`, then polls `GET /v2/jobs/{job_id}` every ~2s.
 * - Drives weighted honest `JobProgressBar` + ticker from real live stages.
 * - Reveals the real cutout the moment `cutout_uri` lands ("Enhancing details… ok to leave this screen").
 */
export function DigitizeStage({
  isActive,
  onDigitized,
  onCancelToSnap,
  onLeaveToCloset,
}: DigitizeStageProps) {
  const {
    subjectId,
    garmentDraft,
    addDigitizedGarment,
    setGarmentDraft,
    graduated,
    returnToCloset,
  } = useWardrobe();
  const [elapsedSec, setElapsedSec] = useState(0);
  const [stageError, setStageError] = useState<StageErrorPresentation | null>(null);
  const [retrySeed, setRetrySeed] = useState(0);
  const [jobProgress, setJobProgress] = useState<LiveJobProgress>({
    jobId: '',
    status: 'pending',
    stage: 'upload_ack',
    elapsedSec: 0,
    stageEstimates: DEFAULT_DIGITIZE_STAGE_ESTIMATES,
    stageHistory: [],
    cutoutUri: null,
    retrying: false,
    retryStage: null,
    hasPolled: false,
  });
  const startedKeyRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const leftEarlyRef = useRef(false);

  useEffect(() => {
    if (!isActive || !garmentDraft?.localUri) return;
    const draftKey = `${garmentDraft.localUri}|${garmentDraft.slot}|${garmentDraft.size}|${garmentDraft.category ?? ''}|${retrySeed}`;
    if (startedKeyRef.current === draftKey) return;

    startedKeyRef.current = draftKey;
    leftEarlyRef.current = false;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStageError(null);
    setElapsedSec(0);
    setJobProgress({
      jobId: '',
      status: 'pending',
      stage: 'upload_ack',
      elapsedSec: 0,
      stageEstimates: DEFAULT_DIGITIZE_STAGE_ESTIMATES,
      stageHistory: [],
      cutoutUri: null,
      retrying: false,
      retryStage: null,
      hasPolled: false,
    });

    const clock = setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);

    runGarmentDigitizeStage(subjectId, garmentDraft, {
      signal: ctrl.signal,
      onProgress: (_stage, sec) => {
        if (!ctrl.signal.aborted) setElapsedSec(sec);
      },
      onJobUpdate: (update) => {
        if (ctrl.signal.aborted) return;
        setJobProgress((prev) => ({
          ...prev,
          ...update,
          stageEstimates: update.stageEstimates ?? prev.stageEstimates,
          stageHistory: update.stageHistory ?? prev.stageHistory,
          cutoutUri: update.cutoutUri ?? prev.cutoutUri,
        }));
      },
    })
      .then((digitized) => {
        if (ctrl.signal.aborted || leftEarlyRef.current) return;
        addDigitizedGarment(digitized);
        setGarmentDraft(null);
        startedKeyRef.current = null;
        onDigitized();
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted || leftEarlyRef.current) {
          return;
        }
        const resolved = resolveStageErrorPresentation('digitize', err);
        if (!resolved) {
          return;
        }
        startedKeyRef.current = null;
        setStageError(resolved);
      })
      .finally(() => {
        clearInterval(clock);
      });

    return () => {
      clearInterval(clock);
      ctrl.abort();
    };
  }, [isActive, garmentDraft, subjectId, addDigitizedGarment, setGarmentDraft, onDigitized, retrySeed]);

  const handleCancelOrRetake = () => {
    abortRef.current?.abort();
    startedKeyRef.current = null;
    setStageError(null);
    setGarmentDraft(null);
    onCancelToSnap();
  };

  const handleRetry = () => {
    abortRef.current?.abort();
    startedKeyRef.current = null;
    setStageError(null);
    setRetrySeed((n) => n + 1);
  };

  const hasProgressiveReveal = Boolean(
    !stageError &&
      jobProgress.cutoutUri &&
      (jobProgress.stage === 'usable' ||
        jobProgress.stage === 'enrich' ||
        jobProgress.stage === 'measure' ||
        jobProgress.stage === 'normalize' ||
        jobProgress.stage === 'complete'),
  );

  const handleLeaveToCloset = () => {
    if (!garmentDraft || !jobProgress.cutoutUri) return;
    leftEarlyRef.current = true;
    abortRef.current?.abort();
    const sizeLabel = garmentDraft.size.trim() || 'M';
    const garmentId = `g_${garmentDraft.slot}_${Date.now().toString(36)}`;
    const earlyGarment: DigitizedGarment = {
      garmentId,
      name: `${SLOT_DISPLAY_LABEL[garmentDraft.slot]} (${sizeLabel})`,
      slot: garmentDraft.slot,
      size: sizeLabel,
      ...(garmentDraft.category ? { category: garmentDraft.category } : {}),
      source: garmentDraft.source,
      garmentPhotoType: garmentDraft.source,
      originalImageUri: garmentDraft.localUri,
      cutoutUri: jobProgress.cutoutUri,
      enhancing: jobProgress.status !== 'complete',
      digitizeJobId: jobProgress.jobId || null,
      createdAt: new Date().toISOString(),
    };
    addDigitizedGarment(earlyGarment);
    setGarmentDraft(null);
    startedKeyRef.current = null;
    if (onLeaveToCloset) {
      onLeaveToCloset();
    } else {
      returnToCloset();
    }
  };

  const previewUri = hasProgressiveReveal
    ? jobProgress.cutoutUri
    : garmentDraft?.localUri ?? null;

  return (
    <ProcessingStage
      stepChip={graduated ? 'Adding to closet' : 'Step 4 of 5 · Adding to closet'}
      title={hasProgressiveReveal ? 'Enhancing your garment' : 'Adding to your closet'}
      errorTitle={stageError?.title ?? DIGITIZE_COACH_TITLE}
      etaLabel="Usually under 2 minutes"
      tickerSteps={DIGITIZE_TICKER}
      visualKind="garment"
      elapsedSec={elapsedSec}
      liveStage={jobProgress.stage}
      stageOrder={DIGITIZE_STAGE_ORDER}
      stageEstimates={jobProgress.stageEstimates}
      stageHistory={jobProgress.stageHistory}
      hasPolled={jobProgress.hasPolled}
      retrying={jobProgress.retrying}
      retryStage={jobProgress.retryStage}
      activeStepIndex={digitizeStageToTickerIndex(jobProgress.stage)}
      jobId={jobProgress.jobId || null}
      previewImageUri={previewUri}
      previewOverlayLabel={previewUri && !hasProgressiveReveal ? 'Removing background…' : null}
      previewRevealed={hasProgressiveReveal}
      progressiveNotice={
        hasProgressiveReveal ? 'Enhancing details… ok to leave this screen' : null
      }
      secondaryActionLabel={hasProgressiveReveal ? 'Go to Closet' : undefined}
      secondaryActionTestID={hasProgressiveReveal ? 'digitize-leave-to-closet-btn' : undefined}
      onSecondaryAction={hasProgressiveReveal ? handleLeaveToCloset : undefined}
      errorMessage={stageError?.body ?? null}
      preferRetry={stageError?.preferRetry ?? false}
      retryLabel="Try again"
      retakeLabel="Retake garment photo"
      isOnboarding={!graduated}
      onCancel={handleCancelOrRetake}
      onRetake={handleCancelOrRetake}
      onRetry={handleRetry}
    />
  );
}
