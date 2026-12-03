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
import { RADIUS, SPACING, STUDIO } from '../theme';
import { AVATAR_MATTE_SVG_URI, GARMENT_MATTE_SVG_URI } from './CameraOverlaySvg';

export interface ProcessingStageProps {
  /** Top context chip, e.g. "Step 2 of 5 · Body profile". */
  stepChip: string;
  /** Headline shown above the fact ticker. */
  title: string;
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
  /** Cancel action (the ONLY button while processing). */
  onCancel: () => void;
  /** One-tap retake action when failed. */
  onRetake?: () => void;
}

/**
 * Shared async processing template used identically across S2 (Avatar build),
 * S4 (Garment digitize), and S5 loading (The Reveal) per Plan v1 Note #3.
 *
 * Never exposes jobs, queues, pods, or costs — only spinner, silhouette pulse,
 * fact ticker, and ETA estimate.
 */
export function ProcessingStage({
  stepChip,
  title,
  etaLabel,
  etaSubLabel,
  tickerSteps,
  visualKind,
  elapsedSec,
  errorMessage,
  retakeLabel = 'Retake photo',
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

  return (
    <View style={styles.root}>
      <View style={styles.chipWrap}>
        <Text style={styles.chipText}>{stepChip}</Text>
      </View>

      <View style={styles.center}>
        <Animated.View style={[styles.silhouetteFrame, { opacity: errorMessage ? 0.4 : pulse }]}>
          <Image
            source={{ uri: silhouetteUri }}
            style={visualKind === 'garment' ? styles.garmentSvg : styles.bodySvg}
            contentFit="contain"
          />
          {!errorMessage && (
            <View style={styles.ringOverlay}>
              <ActivityIndicator size="large" color={STUDIO.ink} />
            </View>
          )}
        </Animated.View>

        <Text style={styles.title}>{title}</Text>

        {!errorMessage ? (
          <>
            <View style={styles.etaWrap}>
              <Text style={styles.eta}>{etaLabel}</Text>
              {etaSubLabel ? <Text style={styles.etaSub}>{etaSubLabel}</Text> : null}
            </View>

            <View style={styles.tickerBox}>
              {tickerSteps.map((step, i) => {
                const done = i < tickIndex;
                const active = i === tickIndex;
                return (
                  <View key={step} style={styles.tickerRow}>
                    <Text
                      style={[
                        styles.tickerGlyph,
                        done && styles.tickerDone,
                        active && styles.tickerActive,
                      ]}
                    >
                      {done ? '✓' : active ? '●' : '○'}
                    </Text>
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

            {showTimeoutReassurance && (
              <Text style={styles.reassurance}>
                Still working — this takes about a minute.
              </Text>
            )}
          </>
        ) : (
          <View style={styles.errorCard}>
            <Text style={styles.errorText}>{errorMessage}</Text>
          </View>
        )}
      </View>

      <View style={styles.footer}>
        {errorMessage && onRetake ? (
          <TouchableOpacity
            style={styles.primaryBtn}
            onPress={onRetake}
            accessibilityRole="button"
          >
            <Text style={styles.primaryBtnText}>{retakeLabel}</Text>
          </TouchableOpacity>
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
    paddingHorizontal: SPACING.lg,
    paddingTop: 64,
    paddingBottom: SPACING.xl,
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
    letterSpacing: 0.2,
  },
  center: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: SPACING.md,
  },
  silhouetteFrame: {
    width: 196,
    height: 240,
    borderRadius: RADIUS.lg,
    backgroundColor: STUDIO.surfaceSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  bodySvg: {
    width: 150,
    height: 210,
  },
  garmentSvg: {
    width: 150,
    height: 175,
  },
  ringOverlay: {
    position: 'absolute',
    width: 56,
    height: 56,
    borderRadius: 999,
    backgroundColor: 'rgba(238, 240, 243, 0.88)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  title: {
    fontSize: 22,
    fontWeight: '700',
    color: STUDIO.ink,
    textAlign: 'center',
  },
  etaWrap: {
    alignItems: 'center',
    gap: 3,
  },
  eta: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    textAlign: 'center',
  },
  etaSub: {
    fontSize: 12,
    color: STUDIO.inkMuted,
    textAlign: 'center',
  },
  tickerBox: {
    width: '100%',
    maxWidth: 320,
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.md,
    borderWidth: 1,
    borderColor: STUDIO.border,
    paddingVertical: 12,
    paddingHorizontal: 16,
    gap: 8,
  },
  tickerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  tickerGlyph: {
    width: 16,
    fontSize: 13,
    color: STUDIO.inkMuted,
    textAlign: 'center',
    fontWeight: '700',
  },
  tickerText: {
    fontSize: 14,
    color: STUDIO.inkMuted,
    flex: 1,
  },
  tickerDone: {
    color: STUDIO.success,
    fontWeight: '600',
  },
  tickerActive: {
    color: STUDIO.ink,
    fontWeight: '600',
  },
  reassurance: {
    fontSize: 13,
    color: STUDIO.inkSecondary,
    textAlign: 'center',
    marginTop: 4,
  },
  errorCard: {
    width: '100%',
    maxWidth: 330,
    backgroundColor: STUDIO.dangerBg,
    borderColor: STUDIO.dangerBorder,
    borderWidth: 1,
    borderRadius: RADIUS.md,
    padding: SPACING.md,
  },
  errorText: {
    fontSize: 14,
    lineHeight: 20,
    color: STUDIO.danger,
    textAlign: 'center',
  },
  footer: {
    alignItems: 'center',
    width: '100%',
  },
  cancelBtn: {
    paddingVertical: 12,
    paddingHorizontal: 28,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.border,
    backgroundColor: STUDIO.surface,
  },
  cancelBtnText: {
    fontSize: 15,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
  },
  primaryBtn: {
    width: '100%',
    height: 54,
    borderRadius: RADIUS.md,
    backgroundColor: STUDIO.ctaBg,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryBtnText: {
    fontSize: 16,
    fontWeight: '700',
    color: STUDIO.ctaText,
  },
});
