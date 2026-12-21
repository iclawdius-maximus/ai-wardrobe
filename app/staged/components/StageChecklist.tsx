import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { ActivityIndicator } from 'react-native';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import type { StageHistoryEntry } from '../types';

/**
 * Honest per-stage checklist (J directive, 2026-12-21): show the user ALL
 * pipeline stages — every completed stage stays solid ✓ with its measured
 * duration, the current stage spins, pending stages stay dim, and stages the
 * engine skips (0 estimate, never ran) show a dash. Driven by the server's
 * real `stage_history` / `stage_estimates`, not elapsed-time guesses.
 */

const STAGE_LABELS: Record<string, string> = {
  upload_ack: 'Upload received',
  pod_boot: 'Render pod ready',
  cutout: 'Background removed',
  measure: 'Measured against your body',
  normalize: 'Fit calibrated',
  enrich: 'Enhanced details',
  complete: 'Added to closet',
};

export function stageLabel(stage: string): string {
  return STAGE_LABELS[stage] ?? stage.replace(/_/g, ' ');
}

type RowState = 'done' | 'active' | 'pending' | 'skipped';

export interface StageChecklistProps {
  stageOrder: readonly string[];
  stageEstimates?: Record<string, number> | null;
  stageHistory?: StageHistoryEntry[] | null;
  /** Current live stage string from the server poll. */
  liveStage: string;
  /* Test id prefix. */
  testID?: string;
}

function deriveRows(
  stageOrder: readonly string[],
  stageEstimates: Record<string, number> | null,
  stageHistory: StageHistoryEntry[] | null,
  liveStage: string
): Array<{ stage: string; state: RowState; seconds?: number }> {
  const doneAt = new Map<string, number | undefined>();
  for (const entry of stageHistory ?? []) {
    const key = String(entry?.stage ?? '').trim().toLowerCase();
    if (key && !doneAt.has(key)) doneAt.set(key, entry.seconds);
  }
  const live = String(liveStage || '')
    .trim()
    .toLowerCase();
  const liveNormalized = live.startsWith('retrying_') || live.startsWith('retry_')
    ? live.slice(live.indexOf('_') + 1)
    : live;

  // Known stages in canonical order, then any extra stages observed server-side.
  const known = new Set(stageOrder);
  const ordered: string[] = [...stageOrder];
  for (const key of doneAt.keys()) {
    if (!known.has(key) && key !== 'complete') ordered.push(key);
  }

  return ordered.map((stage) => {
    if (doneAt.has(stage)) {
      return { stage, state: 'done' as const, seconds: doneAt.get(stage) };
    }
    if (stage === liveNormalized) return { stage, state: 'active' as const };
    if ((stageEstimates?.[stage] ?? 1) === 0) return { stage, state: 'skipped' as const };
    return { stage, state: 'pending' as const };
  });
}

export function StageChecklist({
  stageOrder,
  stageEstimates,
  stageHistory,
  liveStage,
  testID = 'stage-checklist',
}: StageChecklistProps) {
  const rows = deriveRows(stageOrder, stageEstimates ?? null, stageHistory ?? null, liveStage);
  if (rows.length === 0) return null;

  return (
    <View testID={testID} style={styles.card}>
      {rows.map((row) => (
        <View key={row.stage} style={styles.row}>
          <View
            style={[
              styles.indicator,
              row.state === 'done' && styles.indicatorDone,
              row.state === 'active' && styles.indicatorActive,
            ]}
          >
            {row.state === 'done' ? (
              <Text style={styles.check}>✓</Text>
            ) : row.state === 'active' ? (
              <ActivityIndicator size="small" color={STUDIO.accentLime} />
            ) : null}
          </View>
          <Text
            style={[
              styles.label,
              row.state === 'pending' && styles.labelPending,
              row.state === 'skipped' && styles.labelSkipped,
              row.state === 'done' && styles.labelDone,
              row.state === 'active' && styles.labelActive,
            ]}
            numberOfLines={1}
          >
            {stageLabel(row.stage)}
          </Text>
          {row.state === 'done' && typeof row.seconds === 'number' && row.seconds > 0 ? (
            <Text style={styles.duration}>{row.seconds < 1 ? '<1s' : `${Math.round(row.seconds)}s`}</Text>
          ) : null}
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    alignSelf: 'stretch',
    maxWidth: 348,
    borderRadius: RADIUS.md,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.backdropPlasterLight,
    paddingHorizontal: SPACING.md,
    paddingVertical: SPACING.sm,
    gap: 2,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 4,
  },
  indicator: {
    width: 18,
    height: 18,
    borderRadius: 9,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: SPACING.sm,
  },
  indicatorDone: {
    backgroundColor: STUDIO.ink,
    borderColor: STUDIO.ink,
  },
  indicatorActive: {
    borderColor: STUDIO.accentLime,
  },
  check: {
    color: STUDIO.backdropPlasterLight,
    fontSize: 11,
    fontWeight: '700',
  },
  label: {
    flex: 1,
    fontSize: 13,
    color: STUDIO.ink,
  },
  labelDone: {
    color: STUDIO.ink,
  },
  labelActive: {
    fontWeight: '600',
  },
  labelPending: {
    color: STUDIO.inkMuted,
  },
  labelSkipped: {
    color: STUDIO.borderHairline,
    fontStyle: 'italic',
  },
  duration: {
    fontSize: 11,
    color: STUDIO.inkMuted,
    marginLeft: SPACING.xs,
  },
});
