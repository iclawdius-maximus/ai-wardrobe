import React, { useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Animated,
  Easing,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';
import type { StageHistoryEntry } from '../types';
import {
  AVATAR_MATTE_SVG_URI,
  DRAFTING_GRID_SVG_URI,
  GARMENT_MATTE_SVG_URI,
} from './CameraOverlaySvg';
import { JobProgressBar } from './JobProgressBar';
import { StageChecklist } from './StageChecklist';
import { ICON_ALERT_DANGER, ICON_RETAKE_ON_LIME } from './StudioIcons';
import { TelemetryChip } from './TelemetryChip';

export interface ProcessingStageProps {
  /** Top context chip, e.g. "Step 2 of 5 · Body profile". */
  stepChip: string;
  /** Headline shown above the fact ticker. */
  title: string;
  /** Optional error headline shown when errorMessage is present. */
  errorTitle?: string;
  /** Short time estimate shown to user, e.g. "Usually under 2 minutes". */
  etaLabel: string;
  /** Optional secondary cold-start note (e.g. "First run may take up to 7 minutes"). */
  etaSubLabel?: string;
  /** Ordered ticker lines that progressively checkmark as processing runs. */
  tickerSteps: string[];
  /** Visual placeholder silhouette kind. */
  visualKind: 'avatar' | 'garment' | 'outfit';
  /** Elapsed seconds from job poll loop. */
  elapsedSec: number;
  /** Optional live job stage driving honest weighted JobProgressBar + ticker (B2 / Spec §4). */
  liveStage?: string | null;
  /** Ordered stages for weighted progress bar. */
  stageOrder?: readonly string[];
  /** Server-supplied stage duration estimates (seconds). */
  stageEstimates?: Record<string, number>;
  /** Observed per-stage durations for self-correcting ETA. */
  stageHistory?: StageHistoryEntry[];
  /** True after first poll response has arrived (controls shimmer). */
  hasPolled?: boolean;
  /** True when the current stage is retrying. */
  retrying?: boolean;
  /** Name of the stage currently retrying (e.g. 'cutout'). */
  retryStage?: string | null;
  /** Optional override for live progress bar status label. */
  liveStatusLabel?: string | null;
  /** Explicit active ticker index driven by live job stage (replaces elapsed-seconds clock). */
  activeStepIndex?: number;
  /** Active job ID for resetting monotonic high-water mark between jobs. */
  jobId?: string | null;
  /** Local optimistic photo or progressively revealed real cutout URI. */
  previewImageUri?: string | null;
  /** Overlay badge shown over optimistic thumbnail before cutout lands (e.g. 'Removing background…'). */
  previewOverlayLabel?: string | null;
  /** True once real cutout_uri has landed (crisp progressive reveal). */
  previewRevealed?: boolean;
  /** Optional status banner below progress (e.g. 'Enhancing details… ok to leave this screen'). */
  progressiveNotice?: string | null;
  /** Optional secondary CTA while enhancing in background (e.g. 'Go to Closet'). */
  secondaryActionLabel?: string;
  /** Handler for optional secondary CTA while enhancing in background. */
  onSecondaryAction?: () => void;
  /** TestID for optional secondary CTA. */
  secondaryActionTestID?: string;
  /** Blame-free failure copy if the stage hit a hard failure. */
  errorMessage?: string | null;
  /** Button label on hard failure (e.g. "Retake photo"). */
  retakeLabel?: string;
  /** Optional top-left back pill label (post-graduation Reveal loading/error). */
  backLabel?: string;
  /** Optional top-left back pill handler. */
  onBack?: () => void;
  /** Reserves top clearance for onboarding StageDots dock when true. */
  isOnboarding?: boolean;
  /** Cancel action (the ONLY button while processing). */
  onCancel: () => void;
  /** One-tap retake action when failed. */
  onRetake?: () => void;
  /** In-place retry action when failed (re-runs same stage without discarding captured draft). */
  onRetry?: () => void;
  /** Label for in-place retry CTA (defaults to "Try again"). */
  retryLabel?: string;
  /** TestID for in-place retry CTA (defaults to "processing-retry-btn"). */
  retryTestID?: string;
  /** When true and onRetry is supplied, promotes "Try again" to the primary CTA. */
  preferRetry?: boolean;
  /** Optional escape hatch CTA shown in error state (e.g. "Keep existing photo"). */
  escapeActionLabel?: string;
  /** Handler for optional error-state escape hatch CTA. */
  onEscapeAction?: () => void;
  /** TestID for optional error-state escape hatch CTA. */
  escapeActionTestID?: string;
}

function formatElapsed(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const mins = Math.floor(safe / 60);
  const rem = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

/**
 * Shared async processing template used identically across S2 (Avatar build),
 * S4 (Garment digitize), and S5 / Compose loading (The Reveal).
 *
 * Monolith Studio styling: drafting-grid silhouette card, Safety Lime scan accent,
 * SF Mono tabular elapsed timer, structured check/active/pending ticker card,
 * and blame-free crimson error state with Safety Lime primary retry CTA.
 */
export function ProcessingStage({
  stepChip,
  title,
  errorTitle,
  etaLabel,
  etaSubLabel,
  tickerSteps,
  visualKind,
  elapsedSec,
  liveStage,
  stageOrder,
  stageEstimates,
  stageHistory,
  hasPolled = false,
  retrying = false,
  retryStage = null,
  liveStatusLabel = null,
  activeStepIndex,
  jobId = null,
  previewImageUri = null,
  previewOverlayLabel = null,
  previewRevealed = false,
  progressiveNotice = null,
  secondaryActionLabel,
  onSecondaryAction,
  secondaryActionTestID,
  errorMessage,
  retakeLabel = 'Retake photo',
  backLabel,
  onBack,
  isOnboarding = true,
  onCancel,
  onRetake,
  onRetry,
  retryLabel = 'Try again',
  retryTestID = 'processing-retry-btn',
  preferRetry = false,
  escapeActionLabel,
  onEscapeAction,
  escapeActionTestID = 'processing-escape-btn',
}: ProcessingStageProps) {
  const pulse = useRef(new Animated.Value(0.45)).current;
  const [tickIndex, setTickIndex] = useState(0);

  useEffect(() => {
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, {
          toValue: 1,
          duration: 1100,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
        Animated.timing(pulse, {
          toValue: 0.45,
          duration: 1100,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
      ]),
    );
    loop.start();
    return () => loop.stop();
  }, [pulse]);

  // Step through fact ticker lines from real live stage when supplied; fall back to elapsed clock only for legacy callers
  useEffect(() => {
    if (typeof activeStepIndex === 'number') {
      const clamped = Math.max(0, Math.min(tickerSteps.length - 1, activeStepIndex));
      setTickIndex(clamped);
      return;
    }
    if (tickerSteps.length <= 1) return;
    const stepWindowSec = visualKind === 'outfit' ? 45 : 18;
    const nextIdx = Math.min(tickerSteps.length - 1, Math.floor(elapsedSec / stepWindowSec));
    setTickIndex(nextIdx);
  }, [activeStepIndex, elapsedSec, tickerSteps.length, visualKind]);

  const silhouetteUri =
    visualKind === 'garment' ? GARMENT_MATTE_SVG_URI : AVATAR_MATTE_SVG_URI;
  const showTimeoutReassurance = !errorMessage && !liveStage && elapsedSec >= 60;
  const isGarment = visualKind === 'garment';
  const showLiveProgressBar = Boolean(!errorMessage && liveStage && stageOrder && stageOrder.length > 0);

  return (
    <View style={[styles.root, !isOnboarding && styles.rootPostGrad]}>
      <View style={styles.topRow}>
        {backLabel && onBack ? (
          <TouchableOpacity
            style={styles.backPill}
            onPress={onBack}
            accessibilityRole="button"
          >
            <Text style={styles.backPillText}>{backLabel}</Text>
          </TouchableOpacity>
        ) : (
          <View style={styles.topSpacer} />
        )}

        <TelemetryChip label={stepChip} tone="step" showDot uppercase />

        <View style={styles.topSpacer} />
      </View>

      <View style={styles.center}>
        <View style={[styles.silhouetteFrame, isGarment && styles.silhouetteFrameGarment]}>
          <Image
            source={{ uri: DRAFTING_GRID_SVG_URI }}
            style={StyleSheet.absoluteFill}
            contentFit="cover"
          />

          {previewImageUri ? (
            <Image
              testID={previewRevealed ? 'processing-revealed-image' : 'processing-optimistic-thumb'}
              source={{ uri: previewImageUri }}
              style={[
                styles.previewImage,
                !previewRevealed && !errorMessage && styles.previewImagePending,
                Boolean(errorMessage) && styles.previewImageError,
              ]}
              contentFit="contain"
            />
          ) : (
            <Animated.View
              style={[
                styles.silhouettePulseWrap,
                { opacity: errorMessage ? 0.35 : pulse },
              ]}
            >
              <Image
                source={{ uri: silhouetteUri }}
                style={isGarment ? styles.garmentSvg : styles.bodySvg}
                contentFit="contain"
              />
            </Animated.View>
          )}

          {!errorMessage ? (
            <>
              {!previewRevealed && (
                <>
                  <View style={styles.scanGlow} pointerEvents="none" />
                  <View style={styles.scanLine} pointerEvents="none" />
                </>
              )}
              {previewImageUri && !previewRevealed && previewOverlayLabel ? (
                <View testID="processing-optimistic-overlay" style={styles.optimisticOverlay}>
                  <ActivityIndicator size="small" color={STUDIO.accentLime} />
                  <Text style={styles.optimisticOverlayText}>{previewOverlayLabel}</Text>
                </View>
              ) : !previewRevealed ? (
                <View style={styles.ringOverlay}>
                  <ActivityIndicator size="large" color={STUDIO.accentBorder} />
                </View>
              ) : (
                <View testID="processing-revealed-badge" style={styles.revealedBadgeWrap}>
                  <TelemetryChip label="Cutout ready" tone="success" leadingIcon="check" />
                </View>
              )}
              <View style={styles.timerChipWrap}>
                <TelemetryChip label={formatElapsed(elapsedSec)} tone="mono" mono />
              </View>
            </>
          ) : (
            <View style={styles.errorRingOverlay}>
              <Image
                source={{ uri: ICON_ALERT_DANGER }}
                style={styles.errorRingIcon}
                contentFit="contain"
              />
            </View>
          )}
        </View>

        <Text
          testID={errorMessage ? 'processing-error-title' : undefined}
          style={styles.title}
        >
          {errorMessage && errorTitle ? errorTitle : title}
        </Text>

        {!errorMessage ? (
          <>
            {showLiveProgressBar && liveStage && stageOrder ? (
              <JobProgressBar
                stage={liveStage}
                stageOrder={stageOrder}
                stageEstimates={stageEstimates}
                stageHistory={stageHistory}
                elapsedSec={elapsedSec}
                hasPolled={hasPolled}
                retrying={retrying}
                retryStage={retryStage}
                statusLabelOverride={liveStatusLabel}
                jobId={jobId}
              />
            ) : (
              <View style={styles.etaWrap}>
                <Text style={styles.eta}>{etaLabel}</Text>
                {etaSubLabel ? (
                  <Text style={styles.etaSub}>{etaSubLabel}</Text>
                ) : showTimeoutReassurance ? (
                  <Text style={styles.etaSub}>Still working — this takes about a minute.</Text>
                ) : null}
              </View>
            )}

            {progressiveNotice ? (
              <View testID="processing-progressive-notice" style={styles.progressiveNoticeBox}>
                <Text style={styles.progressiveNoticeText}>{progressiveNotice}</Text>
              </View>
            ) : null}

            {liveStage && stageOrder && hasPolled ? (
              <StageChecklist
                stageOrder={stageOrder}
                stageEstimates={stageEstimates}
                stageHistory={stageHistory}
                liveStage={liveStage}
              />
            ) : (
              <View style={styles.tickerBox}>
              {tickerSteps.map((step, i) => {
                const done = i < tickIndex;
                const active = i === tickIndex;
                return (
                  <View key={step} style={styles.tickerRow}>
                    <View
                      style={[
                        styles.tickerIndicator,
                        done && styles.tickerIndicatorDone,
                        active && styles.tickerIndicatorActive,
                      ]}
                    >
                      {done ? (
                        <Text style={styles.tickerCheck}>✓</Text>
                      ) : active ? (
                        <View style={styles.tickerActiveDot} />
                      ) : null}
                    </View>
                    <Text
                      style={[
                        styles.tickerText,
                        done && styles.tickerDone,
                        active && styles.tickerActive,
                      ]}
                    >
                      {step}
                    </Text>
                  </View>
                );
              })}
              </View>
            )}

            {showTimeoutReassurance && etaSubLabel ? (
              <Text style={styles.reassurance}>
                Still working — this takes about a minute.
              </Text>
            ) : null}
          </>
        ) : (
          <View style={styles.errorCard}>
            <Image
              source={{ uri: ICON_ALERT_DANGER }}
              style={styles.errorCardIcon}
              contentFit="contain"
            />
            <Text testID="processing-error-message" style={styles.errorText}>
              {errorMessage}
            </Text>
          </View>
        )}
      </View>

      <View style={styles.footer}>
        {errorMessage && (onRetry || onRetake) ? (
          preferRetry && onRetry ? (
            <>
              <TouchableOpacity
                testID={retryTestID}
                style={styles.primaryBtn}
                onPress={onRetry}
                accessibilityRole="button"
                accessibilityLabel={retryLabel}
              >
                <Image
                  source={{ uri: ICON_RETAKE_ON_LIME }}
                  style={styles.ctaIcon}
                  contentFit="contain"
                />
                <Text style={styles.primaryBtnText}>{retryLabel}</Text>
              </TouchableOpacity>
              {escapeActionLabel && onEscapeAction ? (
                <TouchableOpacity
                  testID={escapeActionTestID}
                  style={styles.secondaryRetryBtn}
                  onPress={onEscapeAction}
                  accessibilityRole="button"
                  accessibilityLabel={escapeActionLabel}
                >
                  <Text style={styles.secondaryRetryBtnText}>{escapeActionLabel}</Text>
                </TouchableOpacity>
              ) : null}
              {onRetake && onRetake !== onRetry ? (
                <TouchableOpacity
                  style={styles.tertiaryLink}
                  onPress={onRetake}
                  accessibilityRole="button"
                >
                  <Text style={styles.tertiaryLinkText}>{retakeLabel}</Text>
                </TouchableOpacity>
              ) : (
                <TouchableOpacity
                  style={styles.tertiaryLink}
                  onPress={onCancel}
                  accessibilityRole="button"
                >
                  <Text style={styles.tertiaryLinkText}>Cancel</Text>
                </TouchableOpacity>
              )}
            </>
          ) : (
            <>
              {onRetake ? (
                <TouchableOpacity
                  style={styles.primaryBtn}
                  onPress={onRetake}
                  accessibilityRole="button"
                >
                  <Image
                    source={{ uri: ICON_RETAKE_ON_LIME }}
                    style={styles.ctaIcon}
                    contentFit="contain"
                  />
                  <Text style={styles.primaryBtnText}>{retakeLabel}</Text>
                </TouchableOpacity>
              ) : null}
              {onRetry ? (
                <TouchableOpacity
                  testID={retryTestID}
                  style={onRetake ? styles.secondaryRetryBtn : styles.primaryBtn}
                  onPress={onRetry}
                  accessibilityRole="button"
                  accessibilityLabel={retryLabel}
                >
                  <Text style={onRetake ? styles.secondaryRetryBtnText : styles.primaryBtnText}>
                    {retryLabel}
                  </Text>
                </TouchableOpacity>
              ) : null}
              {escapeActionLabel && onEscapeAction ? (
                <TouchableOpacity
                  testID={escapeActionTestID}
                  style={styles.secondaryRetryBtn}
                  onPress={onEscapeAction}
                  accessibilityRole="button"
                  accessibilityLabel={escapeActionLabel}
                >
                  <Text style={styles.secondaryRetryBtnText}>{escapeActionLabel}</Text>
                </TouchableOpacity>
              ) : null}
              <TouchableOpacity
                style={styles.tertiaryLink}
                onPress={onCancel}
                accessibilityRole="button"
              >
                <Text style={styles.tertiaryLinkText}>Cancel</Text>
              </TouchableOpacity>
            </>
          )
        ) : (
          <>
            {secondaryActionLabel && onSecondaryAction ? (
              <TouchableOpacity
                testID={secondaryActionTestID}
                style={styles.primaryBtn}
                onPress={onSecondaryAction}
                accessibilityRole="button"
                accessibilityLabel={secondaryActionLabel}
              >
                <Text style={styles.primaryBtnText}>{secondaryActionLabel}</Text>
              </TouchableOpacity>
            ) : null}
            <TouchableOpacity
              style={styles.cancelBtn}
              onPress={onCancel}
              accessibilityRole="button"
            >
              <Text style={styles.cancelBtnText}>Cancel</Text>
            </TouchableOpacity>
          </>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingHorizontal: SPACING.stage,
    paddingTop: 94,
    paddingBottom: SPACING.xl,
    justifyContent: 'space-between',
  },
  rootPostGrad: {
    paddingTop: 58,
  },
  topRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  topSpacer: {
    minWidth: 74,
  },
  backPill: {
    minWidth: 74,
    height: 36,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    paddingHorizontal: 13,
    alignItems: 'center',
    justifyContent: 'center',
  },
  backPillText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  center: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: SPACING.md,
  },
  silhouetteFrame: {
    width: 214,
    height: 256,
    borderRadius: RADIUS.xl,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 6 },
    shadowOpacity: 0.05,
    shadowRadius: 16,
    elevation: 2,
  },
  silhouetteFrameGarment: {
    height: 222,
  },
  silhouettePulseWrap: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  previewImage: {
    width: '86%',
    height: '86%',
  },
  previewImagePending: {
    opacity: 0.72,
  },
  previewImageError: {
    opacity: 0.35,
  },
  optimisticOverlay: {
    position: 'absolute',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: STUDIO.chipBg,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 14,
    paddingVertical: 8,
  },
  optimisticOverlayText: {
    fontSize: 12.5,
    fontWeight: '600',
    color: STUDIO.chipText,
  },
  revealedBadgeWrap: {
    position: 'absolute',
    top: 10,
    left: 10,
  },
  progressiveNoticeBox: {
    width: '100%',
    maxWidth: 348,
    backgroundColor: STUDIO.accentSoft,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
    borderRadius: RADIUS.md,
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  progressiveNoticeText: {
    fontSize: 13,
    fontWeight: '600',
    color: STUDIO.ink,
    textAlign: 'center',
  },
  bodySvg: {
    width: 152,
    height: 214,
  },
  garmentSvg: {
    width: 152,
    height: 176,
  },
  scanGlow: {
    position: 'absolute',
    left: 0,
    right: 0,
    height: 18,
    backgroundColor: STUDIO.accentSoft,
  },
  scanLine: {
    position: 'absolute',
    left: 0,
    right: 0,
    height: 2,
    backgroundColor: STUDIO.accentLime,
  },
  ringOverlay: {
    position: 'absolute',
    width: 58,
    height: 58,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.sheetBg,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  errorRingOverlay: {
    position: 'absolute',
    width: 58,
    height: 58,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.dangerBg,
    borderWidth: 1,
    borderColor: STUDIO.dangerBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  errorRingIcon: {
    width: 24,
    height: 24,
  },
  timerChipWrap: {
    position: 'absolute',
    bottom: 10,
    right: 10,
  },
  title: {
    fontSize: 24,
    fontWeight: '700',
    letterSpacing: -0.6,
    color: STUDIO.ink,
    textAlign: 'center',
  },
  etaWrap: {
    alignItems: 'center',
    gap: 4,
  },
  eta: {
    fontSize: 15,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    textAlign: 'center',
  },
  etaSub: {
    fontSize: 13,
    color: STUDIO.inkMuted,
    textAlign: 'center',
  },
  tickerBox: {
    width: '100%',
    maxWidth: 348,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.card,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    paddingVertical: 15,
    paddingHorizontal: 16,
    gap: 12,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.04,
    shadowRadius: 12,
    elevation: 1,
  },
  tickerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  tickerIndicator: {
    width: 22,
    height: 22,
    borderRadius: RADIUS.pill,
    borderWidth: 1.5,
    borderColor: STUDIO.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  tickerIndicatorDone: {
    borderWidth: 0,
    backgroundColor: STUDIO.successBg,
  },
  tickerIndicatorActive: {
    borderWidth: 3,
    borderColor: STUDIO.accentSoft,
    backgroundColor: STUDIO.accentLime,
  },
  tickerCheck: {
    fontSize: 12,
    fontWeight: '700',
    color: STUDIO.success,
  },
  tickerActiveDot: {
    width: 7,
    height: 7,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentContrastOnLime,
  },
  tickerText: {
    fontSize: 14,
    color: STUDIO.inkMuted,
    fontWeight: '500',
    flex: 1,
  },
  tickerDone: {
    color: STUDIO.inkSecondary,
    fontWeight: '500',
  },
  tickerActive: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
  reassurance: {
    ...MONO_TEXT,
    fontSize: 12,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    marginTop: 2,
  },
  errorCard: {
    width: '100%',
    maxWidth: 356,
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 10,
    backgroundColor: STUDIO.dangerBg,
    borderColor: STUDIO.dangerBorder,
    borderWidth: 1,
    borderRadius: RADIUS.md,
    paddingVertical: 14,
    paddingHorizontal: 15,
  },
  errorCardIcon: {
    width: 18,
    height: 18,
    marginTop: 1,
  },
  errorText: {
    flex: 1,
    fontSize: 14,
    lineHeight: 20,
    color: STUDIO.danger,
    fontWeight: '500',
  },
  footer: {
    alignItems: 'center',
    width: '100%',
    gap: 10,
  },
  cancelBtn: {
    paddingVertical: 13,
    paddingHorizontal: 32,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    backgroundColor: STUDIO.surface,
  },
  cancelBtnText: {
    fontSize: 15,
    fontWeight: '600',
    color: STUDIO.ink,
  },
  primaryBtn: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  ctaIcon: {
    width: 18,
    height: 18,
  },
  primaryBtnText: {
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
    color: STUDIO.ctaText,
  },
  secondaryRetryBtn: {
    width: '100%',
    height: 48,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  secondaryRetryBtnText: {
    fontSize: 15,
    fontWeight: '700',
    letterSpacing: -0.2,
    color: STUDIO.ink,
  },
  tertiaryLink: {
    paddingVertical: 6,
    paddingHorizontal: 14,
  },
  tertiaryLinkText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
});
