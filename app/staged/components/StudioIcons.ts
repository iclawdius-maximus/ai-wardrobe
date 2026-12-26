import { STUDIO } from '../theme';

/**
 * Pure-presentational monochrome SVG icon data URIs for Monolith Studio.
 * All stroke/fill colors flow from STUDIO theme tokens with zero extra npm deps.
 */

function toSvgDataUri(svg: string): string {
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg.trim())}`;
}

export const ICON_CAMERA_ON_LIME = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.accentContrastOnLime}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M4 8.5A2.5 2.5 0 0 1 6.5 6h1.7l1.2-1.8A1.5 1.5 0 0 1 10.6 3.5h2.8a1.5 1.5 0 0 1 1.2.7L15.8 6h1.7A2.5 2.5 0 0 1 20 8.5v9A2.5 2.5 0 0 1 17.5 20h-11A2.5 2.5 0 0 1 4 17.5v-9Z"/>
  <circle cx="12" cy="13" r="3.5"/>
</svg>
`);

export const ICON_RETAKE_ON_LIME = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.accentContrastOnLime}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
  <path d="M4 12a8 8 0 1 0 2.3-5.6L4 8.5"/>
  <path d="M4 4v4.5h4.5"/>
</svg>
`);

export const ICON_ALERT_DANGER = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.danger}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="12" r="9"/>
  <line x1="12" y1="8" x2="12" y2="12.5"/>
  <circle cx="12" cy="16" r="0.8" fill="${STUDIO.danger}"/>
</svg>
`);

export const ICON_SHARE_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.ink}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 15V4"/>
  <path d="M8 8l4-4 4 4"/>
  <path d="M5 13v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5"/>
</svg>
`);

export const ICON_BODY_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.ink}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="5.5" r="2"/>
  <path d="M7.5 10h9"/>
  <path d="M12 10v5.5"/>
  <path d="M12 15.5l-2.5 5"/>
  <path d="M12 15.5l2.5 5"/>
</svg>
`);

export const ICON_CHEVRON_LEFT_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.ink}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M15 18l-6-6 6-6"/>
</svg>
`);

export const ICON_CHEVRON_RIGHT_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkSecondary}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
  <path d="M9 6l6 6-6 6"/>
</svg>
`);

export const ICON_CHEVRON_RIGHT_MUTED = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkMuted}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
  <path d="M9 6l6 6-6 6"/>
</svg>
`);

export const ICON_CHEVRON_DOWN_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkSecondary}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M6 9l6 6 6-6"/>
</svg>
`);

export const ICON_CHEVRON_UP_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkSecondary}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M18 15l-6-6-6 6"/>
</svg>
`);

export const ICON_SETTINGS_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.ink}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="12" r="3"/>
  <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/>
</svg>
`);

export const ICON_QUEUE_INK = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.ink}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
  <rect x="3.5" y="5" width="17" height="3.5" rx="1"/>
  <rect x="3.5" y="10.25" width="17" height="3.5" rx="1"/>
  <rect x="3.5" y="15.5" width="12" height="3.5" rx="1"/>
</svg>
`);

export const ICON_SLIDERS_MUTED = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkMuted}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
  <line x1="4" y1="6" x2="20" y2="6"/>
  <circle cx="9" cy="6" r="2" fill="${STUDIO.surface}"/>
  <line x1="4" y1="12" x2="20" y2="12"/>
  <circle cx="15" cy="12" r="2" fill="${STUDIO.surface}"/>
  <line x1="4" y1="18" x2="20" y2="18"/>
  <circle cx="11" cy="18" r="2" fill="${STUDIO.surface}"/>
</svg>
`);

export const ICON_APPEARANCE_MUTED = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkMuted}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="12" r="4"/>
  <line x1="12" y1="3" x2="12" y2="5.5"/>
  <line x1="12" y1="18.5" x2="12" y2="21"/>
  <line x1="3" y1="12" x2="5.5" y2="12"/>
  <line x1="18.5" y1="12" x2="21" y2="12"/>
</svg>
`);

export const ICON_MEASURE_MUTED = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${STUDIO.inkMuted}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
  <rect x="3" y="7" width="18" height="10" rx="2"/>
  <line x1="7" y1="7" x2="7" y2="11"/>
  <line x1="11" y1="7" x2="11" y2="12.5"/>
  <line x1="15" y1="7" x2="15" y2="11"/>
  <line x1="19" y1="7" x2="19" y2="10"/>
</svg>
`);

function makeHangerIcon(color: string): string {
  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
  <path d="M10.5 6.8a1.8 1.8 0 1 1 3 1.3c0 .9-1.5 1.3-1.5 2.4"/>
  <path d="M12 10.5 3.6 16.4A1.2 1.2 0 0 0 4.3 18.5h15.4a1.2 1.2 0 0 0 .7-2.1L12 10.5Z"/>
</svg>
`);
}

function makeBookmarkIcon(color: string): string {
  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
  <path d="M6.5 4.5h11a1 1 0 0 1 1 1v14.5l-6.5-4.2L5.5 20V5.5a1 1 0 0 1 1-1Z"/>
</svg>
`);
}

function makeMirrorIcon(color: string): string {
  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
  <rect x="6.5" y="3.5" width="11" height="17" rx="5.5"/>
  <line x1="9.5" y1="8.5" x2="12" y2="6.5"/>
  <line x1="9.5" y1="12" x2="13.5" y2="8.5"/>
</svg>
`);
}

export const ICON_HANGER_ACTIVE = makeHangerIcon(STUDIO.ink);
export const ICON_HANGER_MUTED = makeHangerIcon(STUDIO.inkSecondary);

export const ICON_BOOKMARK_ACTIVE = makeBookmarkIcon(STUDIO.ink);
export const ICON_BOOKMARK_MUTED = makeBookmarkIcon(STUDIO.inkSecondary);

export const ICON_MIRROR_ACTIVE = makeMirrorIcon(STUDIO.ink);
export const ICON_MIRROR_MUTED = makeMirrorIcon(STUDIO.inkSecondary);
export const ICON_MIRROR_ON_LIME = makeMirrorIcon(STUDIO.accentContrastOnLime);
