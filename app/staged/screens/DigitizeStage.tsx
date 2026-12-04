import React, { useEffect, useRef, useState } from 'react';
import { ProcessingStage } from '../components/ProcessingStage';
import { runGarmentDigitizeStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';

interface DigitizeStageProps {
  isActive: boolean;
  onDigitized: () => void;
  onCancelToSnap: () => void;
}

const DIGITIZE_TICKER = [
  'Cleaning background',
  'Measuring against your body',
  'Sizing fit calibration',
  'Added to your closet',
];

/**
 * S4 — Adding to closet (Plan v1):
 * Consumes Stage 3 garment capture, runs `garment_digitize` job via the shared
 * ProcessingStage spinner + fact ticker (est. 60–90s), stores the cutout +
 * fit calibration, and auto-advances to S5 (The Reveal).
 */
export function DigitizeStage({
  isActive,
  onDigitized,
  onCancelToSnap,
}: DigitizeStageProps) {
  const { subjectId, garmentDraft, addDigitizedGarment, setGarmentDraft, graduated } =
    useWardrobe();
  const [elapsedSec, setElapsedSec] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const startedKeyRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!isActive || !garmentDraft?.localUri) return;
    const draftKey = `${garmentDraft.localUri}|${garmentDraft.slot}|${garmentDraft.size}`;
    if (startedKeyRef.current === draftKey) return;

    startedKeyRef.current = draftKey;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setErrorMsg(null);
    setElapsedSec(0);

    const clock = setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);

    runGarmentDigitizeStage(subjectId, garmentDraft, {
      signal: ctrl.signal,
      onProgress: (_stage, sec) => setElapsedSec(sec),
    })
      .then((digitized) => {
        if (ctrl.signal.aborted) return;
        addDigitizedGarment(digitized);
        setGarmentDraft(null);
        startedKeyRef.current = null;
        onDigitized();
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted || (err instanceof Error && err.message === 'CANCELLED')) {
          return;
        }
        startedKeyRef.current = null;
        setErrorMsg(
          "Let's try that again — lay the garment flat on a plain surface with even light.",
        );
      })
      .finally(() => {
        clearInterval(clock);
      });

    return () => {
      clearInterval(clock);
      ctrl.abort();
    };
  }, [isActive, garmentDraft, subjectId, addDigitizedGarment, setGarmentDraft, onDigitized]);

  const handleCancelOrRetake = () => {
    abortRef.current?.abort();
    startedKeyRef.current = null;
    setGarmentDraft(null);
    onCancelToSnap();
  };

  return (
    <ProcessingStage
      stepChip={graduated ? 'Adding to closet' : 'Step 4 of 5 · Adding to closet'}
      title="Adding to your closet"
      errorTitle="Could not isolate garment"
      etaLabel="Usually under 2 minutes"
      tickerSteps={DIGITIZE_TICKER}
      visualKind="garment"
      elapsedSec={elapsedSec}
      errorMessage={errorMsg}
      retakeLabel="Retake garment photo"
      isOnboarding={!graduated}
      onCancel={handleCancelOrRetake}
      onRetake={handleCancelOrRetake}
    />
  );
}
