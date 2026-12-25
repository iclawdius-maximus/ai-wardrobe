/**
 * useStyleOnboardingModal — controller hook for the two-stage style
 * onboarding overlay (Onboard v2).
 *
 * - Returns `visible` when BOTH trigger conditions hold
 *   (styleOnboardingTrigger.hasBodyAndFirstGarment) and neither the persisted
 *   onboard_completed flag (user record via styleOnboarding) nor the
 *   in-session latch says the user already finished/skipped.
 * - Stage sequencing lives in StyleOnboardingModal; this hook owns gating +
 *   persistence. `finalize` persists both arrays on the user record
 *   (user_style_preferences row upsert via saveStyleOnboarding) and sets the
 *   completed flag so it never re-shows.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  loadStyleOnboarding,
  saveStyleOnboarding,
} from './styleOnboarding';
import {
  hasBodyAndFirstGarment,
  type OnboardingTriggerInputs,
} from './styleOnboardingTrigger';

export interface StyleOnboardingController {
  /** Overlay should render when true. */
  visible: boolean;
  /** Pre-selection for stage 1, seeded from the device-scope Style Prefs v1 pills. */
  initialSelfIds: string[];
  /** Stage 1 confirm → advance to stage 2 (carrying stage 1's selection). */
  confirmSelf: (selfIds: string[]) => void;
  /** Stage 2 confirm → persist both arrays on the user record + latch done. */
  finalize: (selfIds: string[], partnerIds: string[]) => Promise<void>;
  /** Explicit skip at either stage → latch done WITHOUT persisting arrays. */
  skip: () => Promise<void>;
}

/// Seed-once semantics: when the modal first opens, seed stage 1 with the
/// user's existing device-scope Style Prefs v1 selection (Settings pills) so
/// a user who already tuned pills doesn't start from empty. One-way seed:
/// onboarding writes to the USER record; it never mutates device prefs.
export function useStyleOnboardingModal(
  trigger: OnboardingTriggerInputs,
  deviceSeedIds: string[],
  subjectId: string | null | undefined,
): StyleOnboardingController {
  const [visible, setVisible] = useState(false);
  const [initialSelfIds, setInitialSelfIds] = useState<string[]>([]);
  const latchRef = useRef(false);
  const seededRef = useRef(false);

  useEffect(() => {
    let mounted = true;
    (async () => {
      // Persisted flag check (never re-show to a finished/skipped user).
      try {
        const record = await loadStyleOnboarding(subjectId);
        if (!mounted) return;
        if (record.onboardCompleted) {
          latchRef.current = true;
          setVisible(false);
          return;
        }
      } catch {
        // fall through — modal may show; server write at finalize is idempotent
      }
      if (latchRef.current || !mounted) return;
      if (hasBodyAndFirstGarment(trigger)) {
        if (!seededRef.current && deviceSeedIds.length > 0) {
          setInitialSelfIds([...deviceSeedIds]);
        }
        seededRef.current = true;
        setVisible(true);
      }
    })();
    return () => {
      mounted = false;
    };
    // Intentionally gated on the trigger facts only; subjectId is stable post-hydration.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [Boolean(trigger.avatar), trigger.garments.length, subjectId]);

  const confirmSelf = useCallback((selfIds: string[]) => {
    setInitialSelfIds(selfIds);
  }, []);

  const finalize = useCallback(
    async (selfIds: string[], partnerIds: string[]) => {
      latchRef.current = true;
      setVisible(false);
      await saveStyleOnboarding(subjectId, selfIds, partnerIds, true);
    },
    [subjectId],
  );

  const skip = useCallback(async () => {
    latchRef.current = true;
    setVisible(false);
    // Skipping marks done so the modal never re-shows (no array write —
    // selections are discarded; the mirror record is not touched).
    await saveStyleOnboarding(subjectId, [], [], true);
  }, [subjectId]);

  return { visible, initialSelfIds, confirmSelf, finalize, skip };
}
