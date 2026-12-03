import React, { useEffect, useRef, useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { Image } from 'expo-image';
import { ProcessingStage } from '../components/ProcessingStage';
import { runAvatarBuildStage } from '../services/stagedPipeline';
import { useWardrobe } from '../state/wardrobeStore';
import { RADIUS, SPACING, STUDIO } from '../theme';

interface AvatarBuildStageProps {
  isActive: boolean;
  onApproved: () => void;
  onCancelToCapture: () => void;
}

const AVATAR_TICKER = [
  'Measuring shoulders',
  'Calibrating proportions',
  'Building your studio twin',
];

/**
 * S2 — Building your body profile (Plan v1):
 * Consumes Stage 1 front capture, runs `avatar` (mode3a) job with shared
 * ProcessingStage spinner + fact ticker (est. 60–90s), then presents the
 * studio twin matte cutout on #EEF0F3 with "This is you — Continue?".
 */
export function AvatarBuildStage({
  isActive,
  onApproved,
  onCancelToCapture,
}: AvatarBuildStageProps) {
  const { subjectId, bodyDraft, avatar, setAvatar, setBodyDraft } = useWardrobe();
  const [elapsedSec, setElapsedSec] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const startedUriRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!isActive || !bodyDraft?.localUri) return;
    // Skip re-running if we already built an avatar for this exact capture
    if (avatar && avatar.localFrontUri === bodyDraft.localUri) return;
    if (startedUriRef.current === bodyDraft.localUri) return;

    startedUriRef.current = bodyDraft.localUri;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setRunning(true);
    setErrorMsg(null);
    setElapsedSec(0);

    const clock = setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);

    runAvatarBuildStage(subjectId, bodyDraft.localUri, {
      signal: ctrl.signal,
      onProgress: (_stage, sec) => setElapsedSec(sec),
    })
      .then((profile) => {
        if (ctrl.signal.aborted) return;
        setAvatar(profile);
        setRunning(false);
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted || (err instanceof Error && err.message === 'CANCELLED')) {
          return;
        }
        startedUriRef.current = null;
        setRunning(false);
        setErrorMsg(
          "Let's try that again — we weren't able to see your full body clearly. Step back so head and shoes fit in frame.",
        );
      })
      .finally(() => {
        clearInterval(clock);
      });

    return () => {
      clearInterval(clock);
      ctrl.abort();
    };
  }, [isActive, bodyDraft?.localUri, avatar, subjectId, setAvatar]);

  const handleCancel = () => {
    abortRef.current?.abort();
    startedUriRef.current = null;
    setRunning(false);
    setBodyDraft(null);
    onCancelToCapture();
  };

  // Success gate shown to user (Plan v1 contract table row 1):
  // Preview of studio twin matte cutout on #EEF0F3 with "This is you — Continue?"
  const readyProfile =
    avatar && (!bodyDraft || avatar.localFrontUri === bodyDraft.localUri) ? avatar : null;

  if (!running && !errorMsg && readyProfile) {
    return (
      <View style={styles.confirmRoot}>
        <View style={styles.chipWrap}>
          <Text style={styles.chipText}>Step 2 of 5 · Your studio twin</Text>
        </View>

        <View style={styles.previewWrap}>
          <Image
            source={{ uri: readyProfile.avatarUri }}
            style={styles.twinImage}
            contentFit="contain"
          />
        </View>

        <View style={styles.footer}>
          <Text style={styles.confirmPrompt}>This is you — Continue?</Text>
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
      stepChip="Step 2 of 5 · Body profile"
      title="Building your body profile"
      etaLabel="Usually under 2 minutes"
      etaSubLabel={!avatar ? 'First run may take up to 7 minutes' : undefined}
      tickerSteps={AVATAR_TICKER}
      visualKind="avatar"
      elapsedSec={elapsedSec}
      errorMessage={errorMsg}
      retakeLabel="Retake photo"
      onCancel={handleCancel}
      onRetake={handleCancel}
    />
  );
}

const styles = StyleSheet.create({
  confirmRoot: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 64,
    paddingBottom: SPACING.xl,
    paddingHorizontal: SPACING.lg,
    justifyContent: 'space-between',
  },
  chipWrap: {
    alignSelf: 'center',
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.border,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 6,
  },
  chipText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  previewWrap: {
    flex: 1,
    marginVertical: SPACING.md,
    alignItems: 'center',
    justifyContent: 'center',
  },
  twinImage: {
    width: '100%',
    height: '100%',
    borderRadius: RADIUS.lg,
  },
  footer: {
    alignItems: 'center',
    gap: 10,
  },
  confirmPrompt: {
    fontSize: 18,
    fontWeight: '700',
    color: STUDIO.ink,
    marginBottom: 4,
  },
  primaryCta: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryCtaText: {
    color: STUDIO.ctaText,
    fontSize: 16,
    fontWeight: '700',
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
