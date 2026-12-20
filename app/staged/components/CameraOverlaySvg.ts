import { STUDIO } from '../theme';

/**
 * Pre-baked SVG camera reticle overlays, drafting grid, and studio silhouette
 * placeholders for Monolith Studio. Rendered via `expo-image` (`contentFit="contain"`)
 * so zero extra native SVG libraries and zero on-device ML are needed.
 */

function toSvgDataUri(svg: string): string {
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg.trim())}`;
}

function buildBodyReticleSvg(isError: boolean): string {
  const bracket = isError ? STUDIO.reticleError : STUDIO.reticleDefault;
  const outline = isError ? STUDIO.reticleError : STUDIO.reticleOutline;
  const frame = isError ? STUDIO.reticleErrorFrame : STUDIO.reticleFrame;
  const datum = isError ? STUDIO.reticleError : STUDIO.reticleDatum;
  const fill = isError ? STUDIO.reticleErrorFill : STUDIO.reticleFill;
  const tickColor = isError ? STUDIO.reticleError : STUDIO.reticleDefault;

  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 620" fill="none">
  <!-- Hairline calibration frame -->
  <rect x="20" y="20" width="320" height="580" rx="18" stroke="${frame}" stroke-width="1"/>

  <!-- Precision corner L-brackets -->
  <path d="M16 54 L16 28 Q16 16 28 16 L54 16" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 16 L332 16 Q344 16 344 28 L344 54" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M16 566 L16 592 Q16 604 28 604 L54 604" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 604 L332 604 Q344 604 344 592 L344 566" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>

  <!-- Center alignment vertical ticks -->
  <line x1="180" y1="22" x2="180" y2="38" stroke="${tickColor}" stroke-width="2" stroke-linecap="round" stroke-opacity="0.88"/>
  <line x1="180" y1="582" x2="180" y2="598" stroke="${tickColor}" stroke-width="2" stroke-linecap="round" stroke-opacity="0.88"/>

  <!-- HEAD datum line & label -->
  <line x1="66" y1="56" x2="282" y2="56" stroke="${datum}" stroke-width="1.25" stroke-dasharray="4 6"/>
  <text x="290" y="60" fill="${datum}" font-family="SF Mono, Menlo, monospace" font-size="11" font-weight="600" letter-spacing="1.1">HEAD</text>

  <!-- FEET datum line & label -->
  <line x1="66" y1="572" x2="282" y2="572" stroke="${datum}" stroke-width="1.25" stroke-dasharray="4 6"/>
  <text x="290" y="576" fill="${datum}" font-family="SF Mono, Menlo, monospace" font-size="11" font-weight="600" letter-spacing="1.1">FEET</text>

  <!-- Continuous full-body silhouette -->
  <circle cx="180" cy="100" r="32" stroke="${outline}" stroke-width="2.6" fill="${fill}"/>
  <path d="M165 134 C164 146 150 153 124 161 C100 168 88 184 84 214 L72 332 C70 348 86 353 96 341 L112 238 L115 358 L111 548 C111 566 133 570 141 552 L166 384 L180 384 L194 384 L219 552 C227 570 249 566 249 548 L245 358 L248 238 L264 341 C274 353 290 348 288 332 L276 214 C272 184 260 168 236 161 C210 153 196 146 195 134"
        stroke="${outline}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" fill="${fill}"/>
</svg>
`);
}

function buildGarmentTopReticleSvg(isError: boolean): string {
  const bracket = isError ? STUDIO.reticleError : STUDIO.reticleDefault;
  const outline = isError ? STUDIO.reticleError : STUDIO.reticleOutline;
  const frame = isError ? STUDIO.reticleErrorFrame : STUDIO.reticleFrame;
  const fill = isError ? STUDIO.reticleErrorFill : STUDIO.reticleFill;

  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 440" fill="none">
  <rect x="20" y="20" width="320" height="400" rx="18" stroke="${frame}" stroke-width="1"/>
  <path d="M16 54 L16 28 Q16 16 28 16 L54 16" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 16 L332 16 Q344 16 344 28 L344 54" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M16 386 L16 412 Q16 424 28 424 L54 424" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 424 L332 424 Q344 424 344 412 L344 386" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M138 66 C152 84 208 84 222 66 L268 84 L322 162 L278 196 L252 156 L252 384 L108 384 L108 156 L82 196 L38 162 L92 84 Z"
        stroke="${outline}" stroke-width="2.8" stroke-linejoin="round" fill="${fill}"/>
</svg>
`);
}

function buildGarmentBottomReticleSvg(isError: boolean): string {
  const bracket = isError ? STUDIO.reticleError : STUDIO.reticleDefault;
  const outline = isError ? STUDIO.reticleError : STUDIO.reticleOutline;
  const frame = isError ? STUDIO.reticleErrorFrame : STUDIO.reticleFrame;
  const datum = isError ? STUDIO.reticleError : STUDIO.reticleDatum;
  const fill = isError ? STUDIO.reticleErrorFill : STUDIO.reticleFill;

  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 440" fill="none">
  <rect x="20" y="20" width="320" height="400" rx="18" stroke="${frame}" stroke-width="1"/>
  <path d="M16 54 L16 28 Q16 16 28 16 L54 16" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 16 L332 16 Q344 16 344 28 L344 54" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M16 386 L16 412 Q16 424 28 424 L54 424" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 424 L332 424 Q344 424 344 412 L344 386" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M104 54 L256 54 L268 158 L254 396 L196 396 L180 188 L164 396 L106 396 L92 158 Z"
        stroke="${outline}" stroke-width="2.8" stroke-linejoin="round" fill="${fill}"/>
  <line x1="100" y1="84" x2="260" y2="84" stroke="${datum}" stroke-width="1.6" stroke-dasharray="5 5"/>
</svg>
`);
}

function buildGarmentOuterwearReticleSvg(isError: boolean): string {
  const bracket = isError ? STUDIO.reticleError : STUDIO.reticleDefault;
  const outline = isError ? STUDIO.reticleError : STUDIO.reticleOutline;
  const frame = isError ? STUDIO.reticleErrorFrame : STUDIO.reticleFrame;
  const datum = isError ? STUDIO.reticleError : STUDIO.reticleDatum;
  const fill = isError ? STUDIO.reticleErrorFill : STUDIO.reticleFill;

  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 440" fill="none">
  <rect x="20" y="20" width="320" height="400" rx="18" stroke="${frame}" stroke-width="1"/>
  <path d="M16 54 L16 28 Q16 16 28 16 L54 16" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 16 L332 16 Q344 16 344 28 L344 54" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M16 386 L16 412 Q16 424 28 424 L54 424" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 424 L332 424 Q344 424 344 412 L344 386" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <!-- Wider outerwear coat silhouette with long sleeves & open front guide -->
  <path d="M132 58 C148 80 212 80 228 58 L278 82 L328 182 L292 316 L258 304 L262 178 L262 392 L98 392 L98 178 L102 304 L68 316 L32 182 L82 82 Z"
        stroke="${outline}" stroke-width="2.8" stroke-linejoin="round" fill="${fill}"/>
  <line x1="180" y1="80" x2="180" y2="390" stroke="${datum}" stroke-width="1.5" stroke-dasharray="5 6"/>
</svg>
`);
}

function buildGarmentShoesReticleSvg(isError: boolean): string {
  const bracket = isError ? STUDIO.reticleError : STUDIO.reticleDefault;
  const outline = isError ? STUDIO.reticleError : STUDIO.reticleOutline;
  const frame = isError ? STUDIO.reticleErrorFrame : STUDIO.reticleFrame;
  const datum = isError ? STUDIO.reticleError : STUDIO.reticleDatum;
  const fill = isError ? STUDIO.reticleErrorFill : STUDIO.reticleFill;

  return toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 440" fill="none">
  <rect x="20" y="20" width="320" height="400" rx="18" stroke="${frame}" stroke-width="1"/>
  <path d="M16 54 L16 28 Q16 16 28 16 L54 16" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 16 L332 16 Q344 16 344 28 L344 54" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M16 386 L16 412 Q16 424 28 424 L54 424" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>
  <path d="M306 424 L332 424 Q344 424 344 412 L344 386" stroke="${bracket}" stroke-width="3" stroke-linecap="round"/>

  <!-- Top-down toes-up alignment datum -->
  <line x1="68" y1="68" x2="292" y2="68" stroke="${datum}" stroke-width="1.25" stroke-dasharray="4 6"/>
  <text x="180" y="56" text-anchor="middle" fill="${datum}" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="600" letter-spacing="1.2">TOES UP</text>

  <!-- Center gap separation guide (pair side by side, no overlap) -->
  <line x1="180" y1="106" x2="180" y2="342" stroke="${datum}" stroke-width="1.25" stroke-dasharray="4 6" stroke-opacity="0.72"/>

  <!-- Left shoe silhouette (top-down, rounded toe box pointing up, arch waist, rounded heel) -->
  <path data-shoe="left"
        d="M122 88 C148 88 164 114 162 152 C160 190 150 222 152 260 C154 298 158 326 146 344 C138 354 126 358 118 358 C104 358 92 350 86 334 C78 304 82 262 78 214 C74 168 74 134 86 108 C94 94 106 88 122 88 Z"
        stroke="${outline}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.86" fill="${fill}"/>
  <path d="M119 216 C134 216 143 236 141 274 C140 304 132 322 118 322 C104 322 97 304 97 274 C96 236 104 216 119 216 Z"
        stroke="${datum}" stroke-width="1.4" stroke-dasharray="4 4" stroke-opacity="0.78"/>

  <!-- Right shoe silhouette (mirrored across x=180, clear center gap) -->
  <path data-shoe="right"
        d="M238 88 C212 88 196 114 198 152 C200 190 210 222 208 260 C206 298 202 326 214 344 C222 354 234 358 242 358 C256 358 268 350 274 334 C282 304 278 262 282 214 C286 168 286 134 274 108 C266 94 254 88 238 88 Z"
        stroke="${outline}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.86" fill="${fill}"/>
  <path d="M241 216 C226 216 217 236 219 274 C220 304 228 322 242 322 C256 322 263 304 263 274 C264 236 256 216 241 216 Z"
        stroke="${datum}" stroke-width="1.4" stroke-dasharray="4 4" stroke-opacity="0.78"/>

  <!-- Heel alignment datum -->
  <line x1="68" y1="376" x2="292" y2="376" stroke="${datum}" stroke-width="1.25" stroke-dasharray="4 6"/>
  <text x="180" y="394" text-anchor="middle" fill="${datum}" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="600" letter-spacing="1.2">HEELS</text>
</svg>
`);
}

/** S1: Full-body head-to-feet precision L-bracket reticle + HEAD/FEET datum lines. */
export const BODY_OUTLINE_SVG_URI = buildBodyReticleSvg(false);
export const BODY_OUTLINE_ERROR_SVG_URI = buildBodyReticleSvg(true);

/** S3: Top garment L-bracket reticle. */
export const GARMENT_TOP_OUTLINE_SVG_URI = buildGarmentTopReticleSvg(false);
export const GARMENT_TOP_OUTLINE_ERROR_SVG_URI = buildGarmentTopReticleSvg(true);

/** S3: Bottom garment L-bracket reticle. */
export const GARMENT_BOTTOM_OUTLINE_SVG_URI = buildGarmentBottomReticleSvg(false);
export const GARMENT_BOTTOM_OUTLINE_ERROR_SVG_URI = buildGarmentBottomReticleSvg(true);

/** S3: Outerwear garment L-bracket reticle. */
export const GARMENT_OUTERWEAR_OUTLINE_SVG_URI = buildGarmentOuterwearReticleSvg(false);
export const GARMENT_OUTERWEAR_OUTLINE_ERROR_SVG_URI = buildGarmentOuterwearReticleSvg(true);

/** S3: Shoes pair (side by side, toes up) L-bracket reticle. */
export const GARMENT_SHOES_OUTLINE_SVG_URI = buildGarmentShoesReticleSvg(false);
export const GARMENT_SHOES_OUTLINE_ERROR_SVG_URI = buildGarmentShoesReticleSvg(true);

/** S2/S5: Studio-grey body matte placeholder silhouette for animated processing pulse. */
export const AVATAR_MATTE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 420" fill="none">
  <circle cx="120" cy="54" r="24" fill="${STUDIO.matteSilhouette}"/>
  <path d="M108 80 C108 88 98 94 80 100 C64 106 56 118 54 140 L46 226 C45 236 56 240 64 232 L76 156 L78 242 L74 388 C74 398 90 400 96 388 L112 266 L128 266 L144 388 C150 400 166 398 166 388 L162 242 L164 156 L176 232 C184 240 195 236 194 226 L186 140 C184 118 176 106 160 100 C142 94 132 88 132 80 Z"
        fill="${STUDIO.matteSilhouette}"/>
</svg>
`);

/** S4: Studio-grey garment matte placeholder silhouette for animated processing pulse. */
export const GARMENT_MATTE_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 280" fill="none">
  <path d="M90 36 C100 50 140 50 150 36 L184 50 L220 106 L190 130 L172 102 L172 252 L68 252 L68 102 L50 130 L20 106 L56 50 Z"
        fill="${STUDIO.matteSilhouette}"/>
</svg>
`);

/** Whisper-quiet architectural drafting grid overlay for calibration stages (S2, S4, S5). */
export const DRAFTING_GRID_SVG_URI = toSvgDataUri(`
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 264 330" fill="none">
  <defs>
    <pattern id="g" width="22" height="22" patternUnits="userSpaceOnUse">
      <path d="M 22 0 L 0 0 0 22" fill="none" stroke="${STUDIO.draftingGridLine}" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="264" height="330" fill="url(#g)"/>
</svg>
`);
