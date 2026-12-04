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
import {
  AVATAR_MATTE_SVG_URI,
  DRAFTING_GRID_SVG_URI,
  GARMENT_MATTE_SVG_URI,
} from './CameraOverlaySvg';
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
  errorMessage,
  retakeLabel = 'Retake photo',
  backLabel,
  onBack,
  isOnboarding = true,
  onCancel,
  onRetake,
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

  // Step through fact ticker lines smoothly based on elapsed time
  useEffect(() => {
    if (tickerSteps.length <= 1) return;
    const stepWindowSec = visualKind === 'outfit' ? 45 : 18;
    const nextIdx = Math.min(tickerSteps.length - 1, Math.floor(elapsedSec / stepWindowSec));
    setTickIndex(nextIdx);
  }, [elapsedSec, tickerSteps.length, visualKind]);

  const silhouetteUri =
    visualKind === 'garment' ? GARMENT_MATTE_SVG_URI : AVATAR_MATTE_SVG_URI;
  const showTimeoutReassurance = !errorMessage && elapsedSec >= 60;
  const isGarment = visualKind === 'garment';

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

          {!errorMessage ? (
            <>
              <View style={styles.scanGlow} pointerEvents="none" />
              <View style={styles.scanLine} pointerEvents="none" />
              <View style={styles.ringOverlay}>
                <ActivityIndicator size="large" color={STUDIO.accentBorder} />
              </View>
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

        <Text style={styles.title}>{errorMessage && errorTitle ? errorTitle : title}</Text>

        {!errorMessage ? (
          <>
            <View style={styles.etaWrap}>
              <Text style={styles.eta}>{etaLabel}</Text>
              {etaSubLabel ? (
                <Text style={styles.etaSub}>{etaSubLabel}</Text>
              ) : showTimeoutReassurance ? (
                <Text style={styles.etaSub}>Still working — this takes about a minute.</Text>
              ) : null}
            </View>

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
            <Text style={styles.errorText}>{errorMessage}</Text>
          </View>
        )}
      </View>

      <View style={styles.footer}>
        {errorMessage && onRetake ? (
          <>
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
            <TouchableOpacity
              style={styles.tertiaryLink}
              onPress={onCancel}
              accessibilityRole="button"
            >
              <Text style={styles.tertiaryLinkText}>Cancel</Text>
            </TouchableOpacity>
          </>
        ) : (
          <TouchableOpacity
            style={styles.cancelBtn}
            onPress={onCancel}
            accessibilityRole="button"
          >
            <Text style={styles.cancelBtnText}>Cancel</Text>
          </TouchableOpacity>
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
