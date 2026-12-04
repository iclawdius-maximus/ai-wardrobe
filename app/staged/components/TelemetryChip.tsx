import React from 'react';
import { StyleSheet, Text, View, type StyleProp, type ViewStyle } from 'react-native';
import { Image } from 'expo-image';
import { MONO_TEXT, RADIUS, STUDIO } from '../theme';
import { ICON_ALERT_DANGER } from './StudioIcons';

export type TelemetryChipTone =
  | 'step'
  | 'glass'
  | 'success'
  | 'danger'
  | 'mono'
  | 'accent';

export interface TelemetryChipProps {
  label: string;
  tone?: TelemetryChipTone;
  /** Renders the signature Safety Lime indicator dot (used on STEP X OF 5 pills). */
  showDot?: boolean;
  leadingIcon?: 'check' | 'alert' | 'none';
  uppercase?: boolean;
  /** Applies SF Mono (iOS) / monospace (Android) with tabular-nums for telemetry. */
  mono?: boolean;
  style?: StyleProp<ViewStyle>;
  testID?: string;
}

/**
 * Pure-presentational Monolith Studio telemetry & status pill.
 * Used across step headers, coverage badges, elapsed timers, and layer counters.
 */
export function TelemetryChip({
  label,
  tone = 'step',
  showDot = false,
  leadingIcon = 'none',
  uppercase = false,
  mono = false,
  style,
  testID,
}: TelemetryChipProps) {
  const isMono = mono || tone === 'mono' || tone === 'step' || tone === 'accent';

  return (
    <View
      testID={testID}
      style={[
        styles.base,
        tone === 'step' && styles.toneStep,
        tone === 'glass' && styles.toneGlass,
        tone === 'success' && styles.toneSuccess,
        tone === 'danger' && styles.toneDanger,
        tone === 'mono' && styles.toneMono,
        tone === 'accent' && styles.toneAccent,
        style,
      ]}
    >
      {showDot && <View style={styles.limeDot} />}
      {leadingIcon === 'check' && <Text style={styles.checkGlyph}>✓</Text>}
      {leadingIcon === 'alert' && (
        <Image source={{ uri: ICON_ALERT_DANGER }} style={styles.alertIcon} contentFit="contain" />
      )}
      <Text
        numberOfLines={1}
        style={[
          styles.label,
          isMono && styles.monoText,
          uppercase && styles.uppercase,
          tone === 'step' && styles.labelStep,
          tone === 'glass' && styles.labelGlass,
          tone === 'success' && styles.labelSuccess,
          tone === 'danger' && styles.labelDanger,
          tone === 'mono' && styles.labelMono,
          tone === 'accent' && styles.labelAccent,
        ]}
      >
        {label}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  base: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    borderRadius: RADIUS.pill,
    paddingHorizontal: 13,
    paddingVertical: 6,
    borderWidth: 1,
  },
  toneStep: {
    backgroundColor: STUDIO.cameraGlassBg,
    borderColor: STUDIO.borderHairline,
  },
  toneGlass: {
    backgroundColor: STUDIO.glassBg,
    borderColor: STUDIO.borderHairline,
  },
  toneSuccess: {
    backgroundColor: STUDIO.successBg,
    borderColor: STUDIO.successBorder,
  },
  toneDanger: {
    backgroundColor: STUDIO.dangerBg,
    borderColor: STUDIO.dangerBorder,
  },
  toneMono: {
    backgroundColor: STUDIO.surface,
    borderColor: STUDIO.borderHairline,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  toneAccent: {
    backgroundColor: STUDIO.surface,
    borderColor: STUDIO.accentBorder,
    borderWidth: 1.5,
    paddingHorizontal: 11,
    paddingVertical: 5,
  },
  limeDot: {
    width: 7,
    height: 7,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.accentLime,
    borderWidth: 1,
    borderColor: STUDIO.accentBorder,
  },
  checkGlyph: {
    fontSize: 12,
    fontWeight: '700',
    color: STUDIO.success,
  },
  alertIcon: {
    width: 13,
    height: 13,
  },
  label: {
    fontSize: 12,
    fontWeight: '600',
    letterSpacing: 0.2,
  },
  monoText: {
    ...MONO_TEXT,
    fontSize: 11,
    letterSpacing: 0.55,
  },
  uppercase: {
    textTransform: 'uppercase',
  },
  labelStep: {
    color: STUDIO.ink,
    fontWeight: '600',
  },
  labelGlass: {
    color: STUDIO.inkSecondary,
  },
  labelSuccess: {
    color: STUDIO.success,
    fontWeight: '700',
  },
  labelDanger: {
    color: STUDIO.danger,
    fontWeight: '700',
  },
  labelMono: {
    color: STUDIO.ink,
    fontWeight: '600',
  },
  labelAccent: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
});
