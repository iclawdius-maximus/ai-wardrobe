import React from 'react';
import { StyleSheet, View, type StyleProp, type ViewStyle } from 'react-native';
import { Image } from 'expo-image';
import {
  BODY_OUTLINE_ERROR_SVG_URI,
  BODY_OUTLINE_SVG_URI,
  GARMENT_BOTTOM_OUTLINE_ERROR_SVG_URI,
  GARMENT_BOTTOM_OUTLINE_SVG_URI,
  GARMENT_OUTERWEAR_OUTLINE_ERROR_SVG_URI,
  GARMENT_OUTERWEAR_OUTLINE_SVG_URI,
  GARMENT_SHOES_OUTLINE_ERROR_SVG_URI,
  GARMENT_SHOES_OUTLINE_SVG_URI,
  GARMENT_TOP_OUTLINE_ERROR_SVG_URI,
  GARMENT_TOP_OUTLINE_SVG_URI,
} from './CameraOverlaySvg';

export type ReticleVariant = 'body' | 'top' | 'bottom' | 'outerwear' | 'shoes';

export interface ReticleOverlayProps {
  variant: ReticleVariant;
  isError?: boolean;
  style?: StyleProp<ViewStyle>;
  testID?: string;
}

const RETICLE_URIS: Record<ReticleVariant, { default: string; error: string }> = {
  body: {
    default: BODY_OUTLINE_SVG_URI,
    error: BODY_OUTLINE_ERROR_SVG_URI,
  },
  top: {
    default: GARMENT_TOP_OUTLINE_SVG_URI,
    error: GARMENT_TOP_OUTLINE_ERROR_SVG_URI,
  },
  bottom: {
    default: GARMENT_BOTTOM_OUTLINE_SVG_URI,
    error: GARMENT_BOTTOM_OUTLINE_ERROR_SVG_URI,
  },
  outerwear: {
    default: GARMENT_OUTERWEAR_OUTLINE_SVG_URI,
    error: GARMENT_OUTERWEAR_OUTLINE_ERROR_SVG_URI,
  },
  shoes: {
    default: GARMENT_SHOES_OUTLINE_SVG_URI,
    error: GARMENT_SHOES_OUTLINE_ERROR_SVG_URI,
  },
};

/**
 * Pure-presentational camera reticle overlay (Monolith Studio):
 * Corner L-brackets (Safety Lime default, crimson on framing error), HEAD/FEET datum lines
 * for full-body capture, and distinct silhouettes for Body, Top, Bottom, Outerwear, and Shoes.
 */
export function ReticleOverlay({
  variant,
  isError = false,
  style,
  testID,
}: ReticleOverlayProps) {
  const uri = isError ? RETICLE_URIS[variant].error : RETICLE_URIS[variant].default;

  return (
    <View style={[styles.wrap, style]} pointerEvents="none" testID={testID}>
      <Image
        testID={testID ? `${testID}-image` : undefined}
        source={{ uri }}
        style={styles.svg}
        contentFit="contain"
      />
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: {
    ...StyleSheet.absoluteFillObject,
    alignItems: 'center',
    justifyContent: 'center',
  },
  svg: {
    width: '100%',
    height: '100%',
  },
});
