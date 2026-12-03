/**
 * Pre-baked SVG camera overlay masks & studio silhouette placeholders.
 * Rendered via `expo-image` (`contentFit="contain"`) so zero extra native SVG
 * libraries and zero on-device ML are needed (plan v1 Note #4).
 */

function toSvgDataUri(svg: string): string {
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg.trim())}`;
}

/** S1: Full-body head-to-feet translucent outline guide centered in camera viewfinder. */
export const BODY_OUTLINE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 640" fill="none">
  <rect x="26" y="24" width="308" height="592" rx="22" stroke="#FFFFFF" stroke-opacity="0.32" stroke-width="2" stroke-dasharray="10 10"/>
  <line x1="110" y1="54" x2="250" y2="54" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="4 6"/>
  <line x1="95" y1="586" x2="265" y2="586" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="4 6"/>
  <circle cx="180" cy="98" r="34" stroke="#FFFFFF" stroke-opacity="0.9" stroke-width="3" fill="#FFFFFF" fill-opacity="0.06"/>
  <path d="M164 134 C164 146 152 152 126 160 C102 167 90 182 86 212 L74 330 C72 346 88 352 98 340 L114 236 L116 356 L112 562 C112 578 134 582 142 566 L166 392 L180 392 L194 392 L218 566 C226 582 248 578 248 562 L244 356 L246 236 L262 340 C272 352 288 346 286 330 L274 212 C270 182 258 167 234 160 C208 152 196 146 196 134"
        stroke="#FFFFFF" stroke-opacity="0.9" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="#FFFFFF" fill-opacity="0.07"/>
</svg>
`);

/** S3: Torso + sleeves garment outline guide (Top & Outerwear). */
export const GARMENT_TOP_OUTLINE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 440" fill="none">
  <rect x="20" y="20" width="320" height="400" rx="22" stroke="#FFFFFF" stroke-opacity="0.30" stroke-width="2" stroke-dasharray="10 10"/>
  <path d="M138 66 C152 84 208 84 222 66 L268 84 L322 162 L278 196 L252 156 L252 384 L108 384 L108 156 L82 196 L38 162 L92 84 Z"
        stroke="#FFFFFF" stroke-opacity="0.92" stroke-width="3.2" stroke-linejoin="round" fill="#FFFFFF" fill-opacity="0.08"/>
</svg>
`);

/** S3: Waistband + legs garment outline guide (Bottom). */
export const GARMENT_BOTTOM_OUTLINE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 440" fill="none">
  <rect x="20" y="20" width="320" height="400" rx="22" stroke="#FFFFFF" stroke-opacity="0.30" stroke-width="2" stroke-dasharray="10 10"/>
  <path d="M104 54 L256 54 L268 158 L254 396 L196 396 L180 188 L164 396 L106 396 L92 158 Z"
        stroke="#FFFFFF" stroke-opacity="0.92" stroke-width="3.2" stroke-linejoin="round" fill="#FFFFFF" fill-opacity="0.08"/>
  <line x1="104" y1="84" x2="256" y2="84" stroke="#FFFFFF" stroke-opacity="0.6" stroke-width="2" stroke-dasharray="5 5"/>
</svg>
`);

/** S2: Studio-grey body matte placeholder silhouette for animated processing pulse. */
export const AVATAR_MATTE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 420" fill="none">
  <circle cx="120" cy="54" r="24" fill="#BCC4D0"/>
  <path d="M108 80 C108 88 98 94 80 100 C64 106 56 118 54 140 L46 226 C45 236 56 240 64 232 L76 156 L78 242 L74 388 C74 398 90 400 96 388 L112 266 L128 266 L144 388 C150 400 166 398 166 388 L162 242 L164 156 L176 232 C184 240 195 236 194 226 L186 140 C184 118 176 106 160 100 C142 94 132 88 132 80 Z"
        fill="#BCC4D0"/>
</svg>
`);

/** S4: Studio-grey garment matte placeholder silhouette for animated processing pulse. */
export const GARMENT_MATTE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 280" fill="none">
  <path d="M90 36 C100 50 140 50 150 36 L184 50 L220 106 L190 130 L172 102 L172 252 L68 252 L68 102 L50 130 L20 106 L56 50 Z"
        fill="#BCC4D0"/>
</svg>
`);
