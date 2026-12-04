import { Platform, type TextStyle } from 'react-native';

/**
 * Monolith Studio Design System (Redesign 2026-12) for the Staged UI.
 *
 * - Light ("Studio Plaster") preserves #EEF0F3 verbatim so alpha-keyed studio twins,
 *   garment cutouts, and try-on renders matte seamlessly into UI surfaces.
 * - Dark ("Studio Graphite") tokens are scaffolded here for future v2 dark mode
 *   without shipping a theme switch in v1.
 * - Single accent: Safety Lime (#C8FF2E) reserved for primary CTAs, active selection
 *   rings/checkmarks, camera corner brackets, and the active stage dot.
 */

export const FONT_FAMILIES = {
  display: Platform.select({ ios: 'System', android: 'sans-serif', default: 'System' }),
  body: Platform.select({ ios: 'System', android: 'sans-serif', default: 'System' }),
  mono: Platform.select({ ios: 'SF Mono', android: 'monospace', default: 'monospace' }),
} as const;

export const STUDIO_DARK = {
  bg: '#101216',
  backdropGraphiteTop: '#1D2129',
  backdropGraphiteMid: '#13161C',
  backdropGraphiteDeep: '#0C0E12',
  surface: '#181C22',
  surfaceSubtle: '#222731',
  glassBg: 'rgba(22, 26, 33, 0.88)',
  sheetBg: 'rgba(24, 28, 34, 0.96)',
  border: 'rgba(255, 255, 255, 0.09)',
  borderHairline: 'rgba(255, 255, 255, 0.09)',
  borderStrong: 'rgba(255, 255, 255, 0.20)',
  ink: '#F3F5F8',
  inkSecondary: '#9CA5B6',
  inkMuted: '#656F82',
  accentLime: '#C8FF2E',
  accentContrastOnLime: '#0D1009',
  accentBorder: '#C8FF2E',
  accentSoft: 'rgba(200, 255, 46, 0.13)',
  ctaBg: '#C8FF2E',
  ctaText: '#0D1009',
  ctaBorder: 'rgba(200, 255, 46, 0.28)',
  ctaDisabledBg: '#222731',
  ctaDisabledText: '#5A6475',
  success: '#34D399',
  successBg: 'rgba(52, 211, 153, 0.12)',
  successBorder: 'rgba(52, 211, 153, 0.26)',
  warn: '#FBBF24',
  warnBg: 'rgba(251, 191, 36, 0.12)',
  danger: '#F87171',
  dangerBg: 'rgba(248, 113, 113, 0.13)',
  dangerBorder: 'rgba(248, 113, 113, 0.30)',
  reticleDefault: '#C8FF2E',
  reticleError: '#F87171',
} as const;

export const STUDIO = {
  // Base Studio Plaster light surfaces (keep #EEF0F3 verbatim)
  bg: '#EEF0F3',
  backdropPlasterLight: '#F7F8FA',
  backdropPlaster: '#EEF0F3',
  backdropPlasterDeep: '#E2E6EC',
  surface: '#FFFFFF',
  surfaceSubtle: '#E4E8EE',
  glassBg: 'rgba(244, 246, 249, 0.88)',
  sheetBg: 'rgba(255, 255, 255, 0.94)',

  // Architectural hairline borders
  border: 'rgba(17, 20, 24, 0.10)',
  borderHairline: 'rgba(17, 20, 24, 0.10)',
  borderStrong: 'rgba(17, 20, 24, 0.22)',
  draftingGridLine: 'rgba(17, 20, 24, 0.05)',

  // Ink hierarchy
  ink: '#111418',
  inkOnLime: '#0F120A',
  inkSecondary: '#505969',
  inkMuted: '#828C9C',

  // Industrial accent — Safety Lime
  accentLime: '#C8FF2E',
  accentContrastOnLime: '#0F120A',
  accentBorder: '#86B300',
  accentSoft: 'rgba(188, 240, 38, 0.22)',
  accentStroke: 'rgba(15, 18, 10, 0.22)',

  // Primary & disabled CTA tokens
  ctaBg: '#C8FF2E',
  ctaText: '#0F120A',
  ctaBorder: 'rgba(15, 18, 10, 0.12)',
  ctaDisabledBg: '#D5DCE6',
  ctaDisabledText: '#7F8999',

  // Floating pills, badges & dark viewfinder chrome
  chipBg: 'rgba(17, 20, 24, 0.82)',
  chipText: '#FFFFFF',
  cameraBackdrop: '#181C22',
  cameraFallbackBg: '#222731',
  cameraInk: '#F3F5F8',
  cameraInkMuted: 'rgba(243, 245, 248, 0.78)',
  cameraGlassBg: 'rgba(244, 246, 249, 0.90)',
  cameraSheetBg: 'rgba(238, 240, 243, 0.96)',
  cameraBtnBg: 'rgba(255, 255, 255, 0.14)',
  cameraBtnBorder: 'rgba(255, 255, 255, 0.32)',
  cameraTextShadow: 'rgba(0, 0, 0, 0.55)',
  overlayTint: 'rgba(17, 20, 24, 0.34)',
  modalBackdrop: 'rgba(16, 18, 22, 0.52)',
  contactShadow: 'rgba(17, 20, 24, 0.12)',
  shadowColor: '#0F120A',

  // Camera reticle calibration tokens
  reticleDefault: '#C8FF2E',
  reticleOutline: 'rgba(255, 255, 255, 0.94)',
  reticleFill: 'rgba(255, 255, 255, 0.05)',
  reticleFrame: 'rgba(255, 255, 255, 0.24)',
  reticleDatum: 'rgba(255, 255, 255, 0.62)',
  reticleError: '#F87171',
  reticleErrorFrame: 'rgba(248, 113, 113, 0.35)',
  reticleErrorFill: 'rgba(248, 113, 113, 0.11)',
  matteSilhouette: '#C3CAD4',

  // Semantic status tokens
  success: '#147A4C',
  successBg: 'rgba(20, 122, 76, 0.11)',
  successBorder: 'rgba(20, 122, 76, 0.22)',
  warn: '#B45309',
  warnBg: 'rgba(180, 83, 9, 0.10)',
  danger: '#C42B22',
  dangerBg: '#FEF2F2',
  dangerBorder: '#F8C9C6',

  // Scaffolded dark palette reference ("Studio Graphite")
  graphiteDark: STUDIO_DARK,

  // Typography font families
  fontFamilies: FONT_FAMILIES,
} as const;

export const SPACING = {
  xxs: 4,
  xs: 6,
  sm: 10,
  grid: 12,
  md: 16,
  page: 20,
  stage: 22,
  lg: 24,
  xl: 32,
} as const;

export const RADIUS = {
  xs: 6,
  sm: 10,
  md: 14,
  card: 18,
  lg: 20,
  xl: 22,
  sheet: 28,
  pill: 999,
} as const;

export const MONO_TEXT: TextStyle = {
  fontFamily: FONT_FAMILIES.mono,
  fontVariant: ['tabular-nums'],
};
