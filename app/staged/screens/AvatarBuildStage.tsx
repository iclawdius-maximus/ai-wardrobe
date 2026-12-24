import React, { useEffect, useRef, useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { Image } from 'expo-image';
import { DRAFTING_GRID_SVG_URI } from '../components/CameraOverlaySvg';
import { ProcessingStage } from '../components/ProcessingStage';
import { TelemetryChip } from '../components/TelemetryChip';
import { runAvatarBuildStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';
import type { LiveJobProgress } from '../types';
import {
  AVATAR_STAGE_ORDER,
  DEFAULT_AVATAR_STAGE_ESTIMATES,
  avatarStageToTickerIndex,
} from '../utils/jobStages';
import {
  AVATAR_COACH_TITLE,
  resolveStageErrorPresentation,
  type StageErrorPresentation,
} from '../utils/stageErrors';
import { isValidBodyPhotoUrl } from '../utils/bodyPhoto';
import { traceEvent } from '../../../lib/approach2/trace';

interface AvatarBuildStageProps {
  isActive: boolean;
  onApproved: () => void;
  onCancelToCapture: () => void;
  onKeepExistingPhoto?: () => void;
}

const AVATAR_TICKER = [
  'Measuring shoulders',
  'Calibrating proportions',
  'Building your studio twin',
];

/**
 * S2 — Building your body profile (Monolith Studio):
 * Consumes Stage 1 front capture, runs `avatar` (mode3a) job with shared
 * ProcessingStage spinner + fact ticker, then presents the studio twin matte
 * cutout on a drafting-grid plaster card with "This is you — Continue?".
 */
export function AvatarBuildStage({
  isActive,
  onApproved,
  onCancelToCapture,
  onKeepExistingPhoto,
}: AvatarBuildStageProps) {
  const {
    subjectId,
    bodyDraft,
    avatar,
    graduated,
    setAvatar,
    setBodyDraft,
    returnToCloset,
    setStageIndex,
    keepExistingBodyPhoto,
  } = useWardrobe();
  const [elapsedSec, setElapsedSec] = useState(0);
  const [stageError, setStageError] = useState<StageErrorPresentation | null>(null);
  const [running, setRunning] = useState(false);
  const [retrySeed, setRetrySeed] = useState(0);
  const [jobProgress, setJobProgress] = useState<LiveJobProgress>({
    jobId: '',
    status: 'pending',
    stage: 'upload_ack',
    elapsedSec: 0,
    stageEstimates: DEFAULT_AVATAR_STAGE_ESTIMATES,
    stageHistory: [],
    retrying: false,
    retryStage: null,
    hasPolled: false,
  });
  const startedUriRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  // Refs mirroring isActive/bodyDraft so the effect CLEANUP can distinguish
  // "stage really left" (abort the run) from "a background state change
  // re-fired this effect" (KEEP the in-flight run alive — aborting it here
  // killed uploads silently after mid-run re-renders; J incident 2026-12-24:
  // capture landed, engine POST never sent, zero error surfaced).
  const stageAliveRef = useRef<boolean>(false);
  const isActiveRef = useRef<boolean>(isActive);
  isActiveRef.current = isActive;
  const draftUriRef = useRef<string | null | undefined>(bodyDraft?.localUri);
  draftUriRef.current = bodyDraft?.localUri;

  useEffect(() => {
    if (!isActive || !bodyDraft?.localUri) return;
    void traceEvent(subjectId, 's2_effect_start', { localUri: String(bodyDraft.localUri).slice(-24) });
    // Skip re-running if we already built an avatar for this exact capture
    if (avatar && avatar.localFrontUri === bodyDraft.localUri) {
      void traceEvent(subjectId, 's2_effect_skip_avatar_ready', {});
      return;
    }
    const runKey = `${bodyDraft.localUri}|${retrySeed}`;
    if (startedUriRef.current === runKey) {
      // A background state change re-fired the effect while the run is already
      // in flight for this exact capture. Do NOT restart, and keep a cleanup
      // that only aborts when the stage REALLY leaves (refs, not closures —
      // this effect instance has no live clock/controller of its own).
      void traceEvent(subjectId, 's2_effect_skip_already_running', {});
      return () => {
        if (!isActiveRef.current || !draftUriRef.current) {
          void traceEvent(subjectId, 's2_effect_cleanup_skip_path_abort', {});
          startedUriRef.current = null;
          abortRef.current?.abort();
        }
      };
    }

    startedUriRef.current = runKey;
    stageAliveRef.current = true;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setRunning(true);
    setStageError(null);
    setElapsedSec(0);
    setJobProgress({
      jobId: '',
      status: 'pending',
      stage: 'upload_ack',
      elapsedSec: 0,
      stageEstimates: DEFAULT_AVATAR_STAGE_ESTIMATES,
      stageHistory: [],
      retrying: false,
      retryStage: null,
      hasPolled: false,
    });

    const clock = setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);

    runAvatarBuildStage(subjectId, bodyDraft.localUri, {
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
        }));
      },
    })
      .then((profile) => {
        if (ctrl.signal.aborted) return;
        setAvatar(profile);
        setRunning(false);
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) {
          return;
        }
        const resolved = resolveStageErrorPresentation('avatar', err);
        if (!resolved) {
          return;
        }
        startedUriRef.current = null;
        setRunning(false);
        setStageError(resolved);
      })
      .finally(() => {
        clearInterval(clock);
      });

    return () => {
      clearInterval(clock);
      // Only abort when the stage REALLY left (isActive false / draft cleared).
      // A mere state-change re-fire (avatar hydration completing mid-run) must
      // keep the in-flight run alive — this abort was the silent upload killer.
      const stageReallyLeft = !isActiveRef.current || !draftUriRef.current;
      void traceEvent(subjectId, 's2_effect_cleanup', {
        stageReallyLeft,
        wasStarted: startedUriRef.current === runKey,
      });
      if (stageReallyLeft) {
        stageAliveRef.current = false;
        startedUriRef.current = null;
        ctrl.abort();
      } else {
        stageAliveRef.current = false;
      }
    };
  }, [isActive, bodyDraft?.localUri, avatar, subjectId, setAvatar, retrySeed]);

  const handleCancel = () => {
    abortRef.current?.abort();
    startedUriRef.current = null;
    setRunning(false);
    setStageError(null);
    setBodyDraft(null);
    onCancelToCapture();
  };

  const handleRetry = () => {
    abortRef.current?.abort();
    startedUriRef.current = null;
    setStageError(null);
    setRetrySeed((n) => n + 1);
  };

  const hasExistingBodyPhoto = Boolean(
    avatar &&
      (!bodyDraft || avatar.localFrontUri !== bodyDraft.localUri) &&
      (isValidBodyPhotoUrl(avatar.avatarUri) || isValidBodyPhotoUrl(avatar.frontImageUrl)),
  );

  const handleKeepExisting = () => {
    abortRef.current?.abort();
    startedUriRef.current = null;
    setRunning(false);
    setStageError(null);
    setBodyDraft(null);
    if (onKeepExistingPhoto) {
      onKeepExistingPhoto();
    } else if (keepExistingBodyPhoto) {
      keepExistingBodyPhoto();
    } else if (graduated) {
      returnToCloset();
    } else {
      setStageIndex(2);
    }
  };

  // Success gate shown to user (Plan v1 contract table row 1):
  // Preview of studio twin matte cutout on #EEF0F3 with "This is you — Continue?"
  const readyProfile =
    avatar && (!bodyDraft || avatar.localFrontUri === bodyDraft.localUri) ? avatar : null;

  if (!running && !stageError && readyProfile) {
    return (
      <View style={[styles.confirmRoot, graduated && styles.confirmRootPostGrad]}>
        <View style={styles.headerCenter}>
          <TelemetryChip
            label={graduated ? 'Studio twin ready' : 'Step 2 of 5 · Studio twin ready'}
            tone="step"
            showDot
            uppercase
          />
        </View>

        <View style={styles.previewCard}>
          <Image
            source={{ uri: DRAFTING_GRID_SVG_URI }}
            style={StyleSheet.absoluteFill}
            contentFit="cover"
          />

          <View style={styles.previewBadges} pointerEvents="none">
            <TelemetryChip label="Proportional lock" tone="success" leadingIcon="check" />
            <TelemetryChip label="CALIBRATED" tone="mono" mono />
          </View>

          <View style={styles.contactShadow} pointerEvents="none" />

          <Image
            source={{ uri: readyProfile.avatarUri }}
            style={styles.twinImage}
            contentFit="contain"
          />
        </View>

        <View style={styles.footer}>
          <Text style={styles.confirmPrompt}>This is you — Continue?</Text>
          <Text style={styles.confirmSub}>
            Your studio twin stays locked for every garment try-on.
          </Text>
          <TouchableOpacity
            style={styles.primaryCta}
            onPress={onApproved}
            accessibilityRole="button"
          >
            <Text style={styles.primaryCtaText}>Continue</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.retakeLink} onPress={handleCancel}>
            <Text style={styles.retakeLinkText}>Retake photo</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  return (
    <ProcessingStage
      stepChip={graduated ? 'Updating body profile' : 'Step 2 of 5 · Body profile'}
      title="Building your body profile"
      errorTitle={stageError?.title ?? AVATAR_COACH_TITLE}
      etaLabel="Usually under 2 minutes"
      etaSubLabel={!avatar ? 'First run may take up to 7 minutes' : undefined}
      tickerSteps={AVATAR_TICKER}
      visualKind="avatar"
      elapsedSec={elapsedSec}
      liveStage={jobProgress.stage}
      stageOrder={AVATAR_STAGE_ORDER}
      stageEstimates={jobProgress.stageEstimates}
      stageHistory={jobProgress.stageHistory}
      hasPolled={jobProgress.hasPolled}
      retrying={jobProgress.retrying}
      retryStage={jobProgress.retryStage}
      activeStepIndex={avatarStageToTickerIndex(jobProgress.stage)}
      jobId={jobProgress.jobId || null}
      previewImageUri={bodyDraft?.localUri ?? null}
      previewOverlayLabel={bodyDraft?.localUri ? 'Building studio twin…' : null}
      errorMessage={stageError?.body ?? null}
      preferRetry={stageError?.preferRetry ?? false}
      retryLabel="Try again"
      retakeLabel="Retake photo"
      escapeActionLabel={hasExistingBodyPhoto ? 'Keep existing photo' : undefined}
      onEscapeAction={hasExistingBodyPhoto ? handleKeepExisting : undefined}
      escapeActionTestID="avatar-build-keep-existing"
      isOnboarding={!graduated}
      onCancel={handleCancel}
      onRetake={handleCancel}
      onRetry={handleRetry}
    />
  );
}

const styles = StyleSheet.create({
  confirmRoot: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 94,
    paddingBottom: SPACING.xl,
    paddingHorizontal: SPACING.page,
    justifyContent: 'space-between',
  },
  confirmRootPostGrad: {
    paddingTop: 58,
  },
  headerCenter: {
    alignItems: 'center',
  },
  previewCard: {
    flex: 1,
    marginVertical: SPACING.md,
    borderRadius: RADIUS.xl,
    backgroundColor: STUDIO.backdropPlasterLight,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
    paddingTop: 48,
    paddingBottom: 20,
    paddingHorizontal: 14,
  },
  previewBadges: {
    position: 'absolute',
    top: 12,
    left: 12,
    right: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    zIndex: 2,
  },
  contactShadow: {
    position: 'absolute',
    bottom: 20,
    width: 156,
    height: 16,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.contactShadow,
  },
  twinImage: {
    width: '100%',
    height: '100%',
  },
  footer: {
    alignItems: 'center',
    gap: 10,
  },
  confirmPrompt: {
    fontSize: 21,
    fontWeight: '700',
    letterSpacing: -0.45,
    color: STUDIO.ink,
    textAlign: 'center',
  },
  confirmSub: {
    fontSize: 14,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    marginBottom: 4,
  },
  primaryCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  retakeLink: {
    paddingVertical: 6,
    paddingHorizontal: 12,
  },
  retakeLinkText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
});
