/**
 * Studio-grey visual design system for the Staged First-Run UI (plan v1).
 * Background #EEF0F3 matches the avatar twin & outfit render backdrop verbatim
 * so transitions between UI chrome and rendered garments are seamless.
 */

export const STUDIO = {
  bg: '#EEF0F3',
  surface: '#FFFFFF',
  surfaceSubtle: '#E4E8EE',
  border: '#D5DCE5',
  ink: '#151920',
  inkSecondary: '#545E6E',
  inkMuted: '#8690A0',
  ctaBg: '#151920',
  ctaText: '#FFFFFF',
  ctaDisabledBg: '#B8C0CC',
  chipBg: 'rgba(21, 25, 32, 0.72)',
  chipText: '#FFFFFF',
  overlayTint: 'rgba(21, 25, 32, 0.34)',
  success: '#1D7A4D',
  warn: '#B45309',
  danger: '#B42318',
  dangerBg: '#FEF3F2',
  dangerBorder: '#FECDCA',
} as const;

export const SPACING = {
  xs: 6,
  sm: 10,
  md: 16,
  lg: 24,
  xl: 32,
} as const;

export const RADIUS = {
  sm: 10,
  md: 14,
  lg: 20,
  pill: 999,
} as const;
