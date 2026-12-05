import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  FlatList,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import {
  ICON_CHEVRON_LEFT_INK,
  ICON_QUEUE_INK,
} from '../components/StudioIcons';
import { TelemetryChip } from '../components/TelemetryChip';
import { fetchSubjectJobs } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import type { QueueJobItem, QueueJobStatus } from '../types';

export const QUEUE_POLL_INTERVAL_MS = 5_000;

export interface GarmentQueueScreenProps {
  onBack: () => void;
}

const JOB_TYPE_LABEL: Record<string, string> = {
  avatar: 'AVATAR',
  garment_digitize: 'DIGITIZE',
  avatar_pose: 'POSE',
  garment_pose_render: 'POSE RENDER',
  outfit_render: 'RENDER',
  measure: 'MEASURE',
  vlm_audit: 'AUDIT',
};

const STATUS_LABEL: Record<QueueJobStatus, string> = {
  pending: 'Pending',
  running: 'Running',
  complete: 'Complete',
  failed: 'Failed',
};

export function formatRelativeTime(iso?: string | null, nowMs: number = Date.now()): string {
  if (!iso) return 'Just now';
  const ts = new Date(iso).getTime();
  if (Number.isNaN(ts)) return 'Just now';
  const diffSec = Math.max(0, Math.floor((nowMs - ts) / 1000));
  if (diffSec < 10) return 'Just now';
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  return `${diffDay}d ago`;
}

function formatStageLabel(stage: string): string {
  if (!stage) return 'queued';
  if (stage === 'waiting_slot') return 'waiting for slot';
  return stage.replace(/_/g, ' ');
}

/**
 * Garment Queue screen (Addendum A):
 * Reads the user's recent jobs from `GET /v2/jobs?subject_id=...`, displays all
 * job types (avatar, garment_digitize, avatar_pose, garment_pose_render, outfit_render),
 * auto-refreshes every ~5s while visible, and expands failed rows to reveal error detail.
 */
export function GarmentQueueScreen({ onBack }: GarmentQueueScreenProps) {
  const { subjectId } = useWardrobe();
  const [jobs, setJobs] = useState<QueueJobItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const mountedRef = useRef(true);

  const loadJobs = useCallback(
    async (signal?: AbortSignal) => {
      if (!subjectId) {
        if (mountedRef.current) {
          setJobs([]);
          setLoading(false);
        }
        return;
      }
      try {
        const fetched = await fetchSubjectJobs(subjectId, signal);
        if (!mountedRef.current || signal?.aborted) return;
        setJobs(Array.isArray(fetched) ? fetched : []);
      } catch {
        // Keep last known rows on transient polling failures
      } finally {
        if (mountedRef.current && !signal?.aborted) {
          setLoading(false);
        }
      }
    },
    [subjectId],
  );

  useEffect(() => {
    mountedRef.current = true;
    const ctrl = new AbortController();
    void loadJobs(ctrl.signal);

    const interval = setInterval(() => {
      void loadJobs(ctrl.signal);
    }, QUEUE_POLL_INTERVAL_MS);

    return () => {
      mountedRef.current = false;
      clearInterval(interval);
      ctrl.abort();
    };
  }, [loadJobs]);

  const toggleExpand = useCallback((jobId: string) => {
    setExpandedIds((prev) => ({ ...prev, [jobId]: !prev[jobId] }));
  }, []);

  const renderJobRow = ({ item }: { item: QueueJobItem }) => {
    const isFailed = item.status === 'failed';
    const isExpanded = Boolean(expandedIds[item.id]);
    const typeTag =
      JOB_TYPE_LABEL[item.jobType] || item.jobType.replace(/_/g, ' ').toUpperCase();

    const chipStyle =
      item.status === 'complete'
        ? styles.chipComplete
        : item.status === 'running'
          ? styles.chipRunning
          : item.status === 'failed'
            ? styles.chipFailed
            : styles.chipPending;

    const chipTextStyle =
      item.status === 'complete'
        ? styles.chipTextComplete
        : item.status === 'running'
          ? styles.chipTextRunning
          : item.status === 'failed'
            ? styles.chipTextFailed
            : styles.chipTextPending;

    const content = (
      <View style={[styles.jobCard, isFailed && styles.jobCardFailed]}>
        <View style={styles.jobTopRow}>
          <View style={styles.jobTitleWrap}>
            <Text style={styles.jobTitle} numberOfLines={1}>
              {item.title}
            </Text>
            <View style={styles.metaRow}>
              <View style={styles.typeTag}>
                <Text style={styles.typeTagText}>{typeTag}</Text>
              </View>
              <Text style={styles.stageText} numberOfLines={1}>
                {formatStageLabel(item.stage)}
              </Text>
              <Text style={styles.timeText}>
                · {formatRelativeTime(item.updatedAt ?? item.createdAt)}
              </Text>
            </View>
          </View>

          <View
            testID={`queue-job-status-${item.id}`}
            style={[styles.statusChip, chipStyle]}
          >
            <Text style={[styles.statusChipText, chipTextStyle]}>
              {STATUS_LABEL[item.status]}
            </Text>
          </View>
        </View>

        {isFailed && (
          <View style={styles.failedFooter}>
            <Text style={styles.expandHint}>
              {isExpanded ? 'Hide error detail ▲' : 'Tap to view error detail ▼'}
            </Text>
            {isExpanded && (
              <View
                testID={`queue-job-error-${item.id}`}
                style={styles.errorDetailBox}
              >
                <Text style={styles.errorDetailText}>
                  {item.error || 'Job failed without an error message.'}
                </Text>
              </View>
            )}
          </View>
        )}
      </View>
    );

    if (isFailed) {
      return (
        <TouchableOpacity
          testID={`queue-job-row-${item.id}`}
          onPress={() => toggleExpand(item.id)}
          activeOpacity={0.82}
          accessibilityRole="button"
          accessibilityState={{ expanded: isExpanded }}
        >
          {content}
        </TouchableOpacity>
      );
    }

    return <View testID={`queue-job-row-${item.id}`}>{content}</View>;
  };

  return (
    <View style={styles.root} testID="garment-queue-screen">
      {/* Header */}
      <View style={styles.header}>
        <TouchableOpacity
          testID="queue-back-btn"
          style={styles.backBtn}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Back to Settings"
          hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
        >
          <Image
            source={{ uri: ICON_CHEVRON_LEFT_INK }}
            style={styles.backIcon}
            contentFit="contain"
          />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Garment Queue</Text>
        <TelemetryChip label="LIVE · 5S" tone="mono" mono showDot />
      </View>

      {loading && jobs.length === 0 ? (
        <View style={styles.centerBox} testID="queue-loading">
          <ActivityIndicator size="small" color={STUDIO.ink} />
          <Text style={styles.loadingText}>Loading jobs…</Text>
        </View>
      ) : jobs.length === 0 ? (
        <View style={styles.centerBox} testID="queue-empty-state">
          <View style={styles.emptyIconTile}>
            <Image
              source={{ uri: ICON_QUEUE_INK }}
              style={styles.emptyIcon}
              contentFit="contain"
            />
          </View>
          <Text style={styles.emptyTitle}>
            No jobs yet — add a garment to get started
          </Text>
          <Text style={styles.emptySub}>
            Digitization, alternate pose renders, and try-on jobs will appear here automatically.
          </Text>
        </View>
      ) : (
        <FlatList
          testID="queue-jobs-list"
          data={jobs}
          keyExtractor={(item) => item.id}
          extraData={expandedIds}
          renderItem={renderJobRow}
          contentContainerStyle={styles.listContent}
          showsVerticalScrollIndicator={false}
        />
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 58,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.md,
  },
  backBtn: {
    width: 38,
    height: 38,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  backIcon: {
    width: 18,
    height: 18,
  },
  headerTitle: {
    fontSize: 20,
    fontWeight: '700',
    letterSpacing: -0.5,
    color: STUDIO.ink,
  },
  centerBox: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: SPACING.xl,
    gap: SPACING.sm,
  },
  loadingText: {
    fontSize: 13.5,
    color: STUDIO.inkSecondary,
  },
  emptyIconTile: {
    width: 52,
    height: 52,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: SPACING.xxs,
  },
  emptyIcon: {
    width: 24,
    height: 24,
  },
  emptyTitle: {
    fontSize: 16,
    fontWeight: '700',
    color: STUDIO.ink,
    textAlign: 'center',
  },
  emptySub: {
    fontSize: 13.5,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    lineHeight: 19,
  },
  listContent: {
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xl,
    gap: SPACING.sm,
  },
  jobCard: {
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.card,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    paddingHorizontal: SPACING.md,
    paddingVertical: 13,
    gap: SPACING.xs,
  },
  jobCardFailed: {
    borderColor: STUDIO.dangerBorder,
  },
  jobTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: SPACING.sm,
  },
  jobTitleWrap: {
    flex: 1,
    gap: 5,
  },
  jobTitle: {
    fontSize: 15,
    fontWeight: '600',
    letterSpacing: -0.2,
    color: STUDIO.ink,
  },
  metaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    flexWrap: 'wrap',
  },
  typeTag: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: RADIUS.xs,
    backgroundColor: STUDIO.backdropPlasterLight,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  typeTagText: {
    ...MONO_TEXT,
    fontSize: 9.5,
    fontWeight: '700',
    letterSpacing: 0.4,
    color: STUDIO.inkSecondary,
  },
  stageText: {
    ...MONO_TEXT,
    fontSize: 11,
    color: STUDIO.inkSecondary,
  },
  timeText: {
    ...MONO_TEXT,
    fontSize: 11,
    color: STUDIO.inkMuted,
  },
  statusChip: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
  },
  chipPending: {
    backgroundColor: STUDIO.surfaceSubtle,
    borderColor: STUDIO.borderHairline,
  },
  chipRunning: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentBorder,
  },
  chipComplete: {
    backgroundColor: STUDIO.successBg,
    borderColor: STUDIO.successBorder,
  },
  chipFailed: {
    backgroundColor: STUDIO.dangerBg,
    borderColor: STUDIO.dangerBorder,
  },
  statusChipText: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.3,
  },
  chipTextPending: {
    color: STUDIO.inkSecondary,
  },
  chipTextRunning: {
    color: STUDIO.ink,
  },
  chipTextComplete: {
    color: STUDIO.success,
  },
  chipTextFailed: {
    color: STUDIO.danger,
  },
  failedFooter: {
    gap: SPACING.xs,
    paddingTop: 2,
  },
  expandHint: {
    ...MONO_TEXT,
    fontSize: 10.5,
    fontWeight: '600',
    color: STUDIO.danger,
  },
  errorDetailBox: {
    backgroundColor: STUDIO.dangerBg,
    borderWidth: 1,
    borderColor: STUDIO.dangerBorder,
    borderRadius: RADIUS.sm,
    paddingHorizontal: SPACING.sm,
    paddingVertical: SPACING.xs,
  },
  errorDetailText: {
    ...MONO_TEXT,
    fontSize: 11.5,
    lineHeight: 16,
    color: STUDIO.danger,
  },
});
