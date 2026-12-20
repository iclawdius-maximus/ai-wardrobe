/**
 * Lightweight on-device framing & silhouette coverage estimator.
 *
 * Plan v1 Note #4: "Camera overlays (S1 body outline, S3 garment outline) are
 * pre-baked SVG masks — no ML in the UI layer; coverage estimation uses simple
 * silhouette-pixel fill % on-device."
 *
 * Runs purely on image metadata + tiny downscaled JPEG entropy/size proxy via
 * expo-image-manipulator (zero ML, zero native modules beyond Expo SDK).
 */

import * as ImageManipulator from 'expo-image-manipulator';
import type { UiGarmentSlot } from '../types';

export interface BodyFrameCheck {
  ok: boolean;
  /** True when `tip` is a non-blocking soft advisory rather than a hard failure. */
  advisory?: boolean;
  coveragePct: number;
  aspectRatio?: number;
  tip?: string;
}

export interface BodyFrameCheckOptions {
  source?: 'camera' | 'gallery';
  bypassSoftWarnings?: boolean;
}

export interface GarmentFrameCheck {
  ok: boolean;
  /** True when `tip` is a non-blocking soft advisory rather than a hard failure. */
  advisory?: boolean;
  coveragePct: number;
  suggestedSlot: UiGarmentSlot;
  tip?: string;
}

export interface GarmentFrameCheckOptions {
  source?: 'camera' | 'gallery';
  bypassSoftWarnings?: boolean;
}

/**
 * Relaxed minimum base64 length for a 96px thumbnail at 0.55 JPEG quality.
 * Minimalist/plain-wall studio photos legitimately compress to ~800-1300 bytes;
 * only near-black/lens-covered frames fall below 600 chars.
 */
export const MIN_DARK_FRAME_B64_LEN = 600;

/**
 * Relaxed maximum width/height aspect ratio for portrait/full-body captures.
 * Computed strictly from post-EXIF-rotation thumbnail dimensions so upright photos
 * with rotated sensor metadata (e.g., 4032x3024 + EXIF Orientation 6) are never
 * falsely flagged as landscape.
 */
export const MAX_PORTRAIT_ASPECT_RATIO = 1.35;

/**
 * Validate an S1 full-body capture frame before uploading.
 *
 * Fail-open guarantees:
 * 1. Gallery-picked photos and explicit overrides skip client heuristics entirely.
 * 2. Aspect ratio uses post-EXIF-rotation `thumb.width`/`thumb.height` rather than
 *    raw pre-rotation sensor `width`/`height`.
 * 3. Darkness (`b64Len < 600`) and horizontal aspect (`aspect > 1.35`) checks are
 *    advisory soft warnings (`ok: true, advisory: true`), never hard rejections.
 */
export async function checkBodyCaptureFrame(
  uri: string,
  width?: number,
  height?: number,
  options?: BodyFrameCheckOptions,
): Promise<BodyFrameCheck> {
  if (!uri || !uri.trim()) {
    return {
      ok: false,
      advisory: false,
      coveragePct: 0,
      tip: 'No photo selected. Please choose or take a photo.',
    };
  }

  // Deliberate gallery selections and explicit user overrides never trigger heuristic warnings.
  if (options?.source === 'gallery' || options?.bypassSoftWarnings) {
    console.log(
      `[staged:s1] frameCheck: skipped (source=${options?.source ?? 'override'}) → fail-open`,
    );
    return { ok: true, advisory: false, coveragePct: 90 };
  }

  try {
    console.log(`[staged:s1] frameCheck: start uri=${uri.slice(0, 64)}… dims=${width ?? '?'}x${height ?? '?'}`);
    const thumb = await ImageManipulator.manipulateAsync(
      uri,
      [{ resize: { width: 96 } }],
      { compress: 0.55, format: ImageManipulator.SaveFormat.JPEG, base64: true },
    );

    // Prefer post-EXIF-rotation dimensions from the manipulator when valid;
    // fall back to caller dimensions only if manipulator did not report them.
    const w = thumb.width && thumb.width > 0 ? thumb.width : width || 96;
    const h = thumb.height && thumb.height > 0 ? thumb.height : height || 128;
    const aspect = w / Math.max(h, 1);

    // If the manipulator can't produce base64 for the URI, treat the check as
    // UNAVAILABLE (fail-open) — an empty result is not evidence of a dark frame.
    const b64 = thumb.base64 || '';
    const b64Len = b64.length;
    console.log(
      `[staged:s1] frameCheck: thumb dims=${thumb.width}x${thumb.height} srcDims=${width ?? '?'}x${height ?? '?'} aspect=${aspect.toFixed(2)} b64Len=${b64Len}`,
    );
    if (b64Len === 0) {
      console.log('[staged:s1] frameCheck: base64 unavailable → fail-open');
      return { ok: true, advisory: false, coveragePct: 88, aspectRatio: aspect };
    }
    if (b64Len < MIN_DARK_FRAME_B64_LEN) {
      console.log(`[staged:s1] frameCheck: soft advisory (dark b64Len=${b64Len})`);
      return {
        ok: true,
        advisory: true,
        coveragePct: 68,
        aspectRatio: aspect,
        tip: 'This photo looks very dark. Even lighting works best — or tap "Use photo anyway" to continue.',
      };
    }

    // Strongly horizontal shot (using post-EXIF dimensions) -> advisory soft warning only
    if (aspect > MAX_PORTRAIT_ASPECT_RATIO) {
      console.log(`[staged:s1] frameCheck: soft advisory (horizontal aspect=${aspect.toFixed(2)})`);
      return {
        ok: true,
        advisory: true,
        coveragePct: 72,
        aspectRatio: aspect,
        tip: 'This photo looks horizontal. Upright full-body photos work best — or tap "Use photo anyway" to continue.',
      };
    }

    // Estimate silhouette fill percentage from portrait ratio + detail density
    const ratioScore = aspect >= 0.45 && aspect <= 0.85 ? 92 : 84;
    const densityBonus = Math.min(6, Math.round(Math.max(0, b64Len - MIN_DARK_FRAME_B64_LEN) / 1200));
    const coveragePct = Math.min(98, Math.max(76, ratioScore + densityBonus - 3));
    console.log(`[staged:s1] frameCheck: PASS coverage=${coveragePct}`);
    return { ok: true, advisory: false, coveragePct, aspectRatio: aspect };
  } catch (err) {
    console.error('[staged:s1] frameCheck: manipulator FAILED → fail-open', err);
    // Never block user on manipulator quirks; let server QA validate
    return { ok: true, advisory: false, coveragePct: 88 };
  }
}

/**
 * Evaluate S3 garment frame silhouette coverage against the 85% target
 * and suggest a slot chip (Top | Bottom | Outerwear) from aspect ratio.
 */
export async function checkGarmentCaptureFrame(
  uri: string,
  currentSlot: UiGarmentSlot,
  width?: number,
  height?: number,
  options?: GarmentFrameCheckOptions,
): Promise<GarmentFrameCheck> {
  // Deliberate gallery selections and explicit overrides skip client heuristics entirely.
  if (options?.source === 'gallery' || options?.bypassSoftWarnings) {
    console.log(
      `[staged:s3] garmentFrameCheck: skipped (slot=${currentSlot} source=${options?.source ?? 'override'}) → fail-open`,
    );
    return { ok: true, advisory: false, coveragePct: 90, suggestedSlot: currentSlot };
  }

  try {
    console.log(`[staged:s3] garmentFrameCheck: start slot=${currentSlot} dims=${width ?? '?'}x${height ?? '?'}`);
    const thumb = await ImageManipulator.manipulateAsync(
      uri,
      [{ resize: { width: 96 } }],
      { compress: 0.55, format: ImageManipulator.SaveFormat.JPEG, base64: true },
    );

    const w = thumb.width && thumb.width > 0 ? thumb.width : width || 96;
    const h = thumb.height && thumb.height > 0 ? thumb.height : height || 128;
    const aspect = w / Math.max(h, 1);
    const b64 = thumb.base64 || '';
    const b64Len = b64.length || 4500;

    // Auto-suggest slot from framing geometry (tall narrow -> Bottom; wider -> Top/Outerwear),
    // while preserving explicit non-default selections such as shoes, legwear, or base_layer.
    const suggestedSlot: UiGarmentSlot =
      currentSlot === 'shoes' || currentSlot === 'legwear' || currentSlot === 'base_layer'
        ? currentSlot
        : aspect < 0.62
          ? 'bottom'
          : currentSlot === 'outerwear'
            ? 'outerwear'
            : 'inner_top';

    // Very sparse/blank frame -> garment too far or under-covered
    console.log(
      `[staged:s3] garmentFrameCheck: thumb dims=${thumb.width}x${thumb.height} aspect=${aspect.toFixed(2)} b64Len=${b64Len}${b64 ? '' : ' (base64 unavailable → default density)'}`,
    );
    if (b64Len < 1300) {
      if (currentSlot === 'shoes') {
        if (b64Len < MIN_DARK_FRAME_B64_LEN) {
          return {
            ok: false,
            advisory: false,
            coveragePct: 24,
            suggestedSlot,
            tip: 'This frame looks too dark — retake in even light with the shoes clearly visible.',
          };
        }
        return {
          ok: true,
          advisory: true,
          coveragePct: 68,
          suggestedSlot,
          tip: 'Looks like the frame is mostly empty — move closer or use a plainer background.',
        };
      }
      return {
        ok: false,
        advisory: false,
        coveragePct: 48,
        suggestedSlot,
        tip: "Let's try that again — move a little closer so the garment fills the outline on a plain surface.",
      };
    }

    // Extremely noisy/cluttered background produces abnormally high compressed size for 96px thumbnail
    if (b64Len > 16000) {
      return {
        ok: true,
        advisory: false,
        coveragePct: 85,
        suggestedSlot,
        tip: 'Tip: lay it flat on a plain surface for the cleanest edge.',
      };
    }

    const coveragePct = Math.min(97, Math.max(85, Math.round(84 + Math.min(13, b64Len / 900))));
    console.log(`[staged:s3] garmentFrameCheck: PASS coverage=${coveragePct} slot=${suggestedSlot} b64Len=${b64Len}`);
    return { ok: true, advisory: false, coveragePct, suggestedSlot };
  } catch (err) {
    console.error('[staged:s3] garmentFrameCheck: manipulator FAILED → fail-open', err);
    return { ok: true, advisory: false, coveragePct: 88, suggestedSlot: currentSlot };
  }
}
