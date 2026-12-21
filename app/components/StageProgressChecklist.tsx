import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { ActivityIndicator } from 'react-native';
import { deriveStageRows, EngineStageRow } from '../../lib/avatar/AvatarService';

const STAGE_LABELS: Record<string, string> = {
  upload_ack: 'Upload received',
  pod_boot: 'Render pod ready',
  cutout: 'Background removed',
  measure: 'Measurements taken',
  normalize: 'Normalized',
  enrich: 'Enriched',
  queued: 'Queued',
  complete: 'Finished',
};

const STATE_ICONS: Record<EngineStageRow['state'], string> = {
  done: '✅',
  active: '⏳',
  pending: '·',
  skipped: '—',
};

function labelFor(stage: string): string {
  return STAGE_LABELS[stage] ?? stage.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Full pipeline checklist: every engine stage the job knows about, in order.
 * Completed stages stay ✅ forever (with duration), current stage shows a
 * spinner, pending stages are dimmed, skipped stages show a dash — so the user
 * always sees the entire progress story, not just the live stage.
 */
export default function StageProgressChecklist({
  stageEstimates,
  stageHistory,
  currentStage,
  failed,
}: {
  stageEstimates: Record<string, number>;
  stageHistory: Array<{ stage: string; seconds?: number }>;
  currentStage?: string | null;
  failed?: boolean;
}) {
  const rows = deriveStageRows(stageEstimates, stageHistory, currentStage ?? undefined);
  if (rows.length === 0) return null;

  return (
    <View style={styles.container} testID="stage-progress-checklist">
      {rows.map((row) => {
        const isFailedActive = failed && row.stage === currentStage;
        return (
          <View key={row.stage} style={styles.row}>
            <Text style={[styles.icon, row.state === 'pending' && styles.pendingText]}>
              {isFailedActive ? '❌' : STATE_ICONS[row.state]}
            </Text>
            <Text
              style={[
                styles.label,
                row.state === 'pending' && styles.pendingText,
                row.state === 'skipped' && styles.skippedText,
                isFailedActive && styles.failedText,
                row.state === 'done' && styles.doneText,
              ]}
            >
              {isFailedActive ? 'Processing failed' : labelFor(row.stage)}
            </Text>
            {row.state === 'done' && typeof row.seconds === 'number' && row.seconds > 0 && (
              <Text style={styles.duration}>{row.seconds.toFixed(1)}s</Text>
            )}
            {row.state === 'active' && !isFailedActive && (
              <ActivityIndicator size="small" color="#007AFF" style={styles.spinner} />
            )}
          </View>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    marginVertical: 12,
    backgroundColor: 'white',
    borderRadius: 10,
    padding: 14,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 5,
  },
  icon: {
    fontSize: 14,
    marginRight: 10,
    width: 22,
    textAlign: 'center',
  },
  label: {
    fontSize: 14,
    color: '#1c1c1e',
    flex: 1,
  },
  doneText: {
    color: '#1c1c1e',
  },
  pendingText: {
    color: '#b0b0b5',
  },
  skippedText: {
    color: '#c7c7cc',
    fontStyle: 'italic',
  },
  failedText: {
    color: '#FF3B30',
    fontWeight: '600',
  },
  duration: {
    fontSize: 12,
    color: '#8e8e93',
    marginLeft: 6,
  },
  spinner: {
    marginLeft: 6,
  },
});
