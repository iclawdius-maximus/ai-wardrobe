import React, { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, Text, View } from 'react-native';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import type { StageHistoryEntry } from '../types';
import { computeWeightedJobProgress } from '../utils/jobStages';

export interface JobProgressBarProps {
  /** Current live job stage string from server poll (e.g. 'pod_boot', 'cutout', 'measure'). */
  stage: string;
  /** Ordered stage keys used to compute weighted progress. */
  stageOrder: readonly string[];
  /** Server-supplied median stage durations (seconds). */
  stageEstimates?: Record<string, number>;
  /** Observed per-stage durations returned by worker so ETA self-corrects. */
  stageHistory?: StageHistoryEntry[];
  /** Elapsed seconds since job started. */
  elapsedSec: number;
  /** True after the first server poll response has arrived (controls shimmer). */
  hasPolled: boolean;
  /** Optional explicit retry flag. */
  retrying?: boolean;
  /** Optional explicit retry stage name (e.g. 'cutout'). */
  retryStage?: string | null;
  /** Optional status label override shown on left side. */
  statusLabelOverride?: string | null;
  /** Identifier of the active job; resets monotonic high-water mark when changed. */
  jobId?: string | null;
  /** Test identifier prefix. */
  testID?: string;
}

/**
 * Shared honest weighted job progress bar (Monolith Studio tokens only).
 *
 * - Determinate Safety Lime bar driven by server-supplied `stage_estimates` weights.
 * - Indeterminate shimmer ONLY pre-first-poll or during `pod_boot`.
 * - Monotonic percentage (never regresses); retries hold progress and show retry copy.
 * - Self-correcting `≈Ns left` telemetry readout in SF Mono tabular numerals.
 */
export function JobProgressBar({
  stage,
  stageOrder,
  stageEstimates,
  stageHistory,
  elapsedSec,
  hasPolled,
  retrying = false,
  retryStage = null,
  statusLabelOverride = null,
  jobId = null,
  testID = 'job-progress-bar',
}: JobProgressBarProps) {
  const lastJobIdRef = useRef<string | null>(jobId);
  const highWaterPctRef = useRef<number>(0);

  if (lastJobIdRef.current !== jobId) {
    lastJobIdRef.current = jobId;
    highWaterPctRef.current = 0;
  }

  const progress = computeWeightedJobProgress({
    stage,
    stageOrder,
    stageEstimates,
    stageHistory,
    elapsedSec,
    hasPolled,
    previousPct: highWaterPctRef.current,
    retrying,
    retryStage,
  });

  if (progress.pct > highWaterPctRef.current) {
    highWaterPctRef.current = progress.pct;
  }

  const shimmerAnim = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    if (!progress.indeterminate) {
      shimmerAnim.setValue(0);
      return;
    }
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(shimmerAnim, {
          toValue: 1,
          duration: 1100,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
        Animated.timing(shimmerAnim, {
          toValue: 0,
          duration: 1100,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
      ]),
    );
    loop.start();
    return () => loop.stop();
  }, [progress.indeterminate, shimmerAnim]);

  const leftText = progress.retryText || statusLabelOverride || progress.stageLabel;
  const rightText = progress.indeterminate
    ? progress.etaText
    : `${progress.pct}% · ${progress.etaText}`;

  const shimmerTranslate = shimmerAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [-72, 220],
  });

  return (
    <View
      testID={testID}
      style={styles.root}
      accessibilityRole="progressbar"
      accessibilityLabel={`${leftText}. ${rightText}`}
      accessibilityValue={{ min: 0, max: 100, now: progress.pct }}
    >
      <View style={styles.headerRow}>
        <Text
          testID={progress.retrying ? `${testID}-retry-label` : `${testID}-stage-label`}
          style={[styles.stageLabel, progress.retrying && styles.stageLabelRetry]}
          numberOfLines={1}
        >
          {leftText}
        </Text>
        <Text testID={`${testID}-eta-label`} style={styles.etaLabel} numberOfLines={1}>
          {rightText}
        </Text>
      </View>

      <View testID={`${testID}-track`} style={styles.track}>
        {progress.indeterminate ? (
          <Animated.View
            testID={`${testID}-shimmer`}
            style={[
              styles.shimmerBar,
              { transform: [{ translateX: shimmerTranslate }] },
            ]}
          />
        ) : (
          <View
            testID={`${testID}-fill`}
            style={[
              styles.fillBar,
              progress.retrying && styles.fillBarRetry,
              { width: `${Math.max(4, Math.min(100, progress.pct))}%` },
            ]}
          />
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    width: '100%',
    maxWidth: 348,
    gap: SPACING.xs,
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: SPACING.sm,
  },
  stageLabel: {
    flex: 1,
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  stageLabelRetry: {
    color: STUDIO.warn,
  },
  etaLabel: {
    ...MONO_TEXT,
    fontSize: 11.5,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  track: {
    width: '100%',
    height: 8,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surfaceSubtle,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
  },
  fillBar: {
    height: '100%',
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderRightWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  fillBarRetry: {
    backgroundColor: STUDIO.warnBg,
    borderColor: STUDIO.warn,
  },
  shimmerBar: {
    width: 96,
    height: '100%',
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    opacity: 0.72,
  },
});
