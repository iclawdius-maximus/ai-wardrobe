import * as ImageManipulator from 'expo-image-manipulator';

export type BodyPhotoSource = 'camera' | 'gallery';

export interface ProfileBodyPhotoFields {
  model_photo_url?: string | null;
  body_scan_photos?: string[] | null;
  body_scan_status?: string | null;
}

export interface ExistingBodyPhotoInfo {
  hasExistingPhoto: boolean;
  existingPhotoUrl: string | null;
  source: 'model_photo_url' | 'body_scan_photos' | null;
  hasCompletedScan: boolean;
}

export interface BodyPhotoValidationResult {
  ok: boolean;
  /** True only for unreadable/unusable files; framing/lighting warnings are always soft so valid captures are never dead-ended. */
  isHardError: boolean;
  warning?: string;
  aspectRatio?: number;
}

export type BodyPhotoErrorKind = 'network' | 'timeout' | 'pose_or_framing' | 'server' | 'unknown';

export interface ClassifiedBodyPhotoError {
  kind: BodyPhotoErrorKind;
  title: string;
  message: string;
  canRetry: boolean;
  shouldSuggestKeepExisting: boolean;
}

const VIDEO_EXT_RE = /\.(mp4|mov|m4v|webm|avi|mkv)(\?.*)?$/i;

const NETWORK_ERROR_RE =
  /network request failed|failed to fetch|fetch failed|load failed|networkerror|network error|offline|unreachable|connection refused|connection reset|econnrefused|econnreset|enotfound|enetunreach|ehostunreach|eai_again|socket hang up/i;

const TIMEOUT_ERROR_RE = /\btimed?\s*out\b|\btimeout\b|\bETIMEDOUT\b|AbortError/i;

const POSE_OR_FRAMING_ERROR_RE =
  /poseerror|pose\s*error|unable to detect pose|no pose detected|face\/head missing|head not detected|face not detected|person not detected|body not detected|no person|partial body|full_body_visible|out of frame|cropped/i;

/** Maximum dimension (longest edge) for uploaded model photos while preserving exact aspect ratio. */
export const MAX_MODEL_PHOTO_DIMENSION = 1280;

/**
 * Relaxed minimum base64 length for a 96px thumbnail at 0.55 JPEG quality.
 * Minimalist/plain-wall studio photos legitimately compress to ~800-1300 bytes;
 * only near-black/lens-covered frames fall below 600 chars.
 */
const MIN_DARK_FRAME_B64_LEN = 600;

/**
 * Relaxed maximum width/height aspect ratio for portrait/full-body captures.
 * Computed strictly from post-EXIF-rotation thumbnail dimensions so upright photos
 * with rotated sensor metadata (e.g., 4032x3024 + EXIF Orientation 6) are never
 * falsely flagged as landscape.
 */
const MAX_PORTRAIT_ASPECT_RATIO = 1.35;

/**
 * Returns true if the URL is a non-empty photo/image URL and NOT a video file
 * (preserving the rule that .mp4/.mov body-scan videos must not be passed to FASHN).
 */
export function isValidBodyPhotoUrl(url: string | null | undefined): url is string {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (!trimmed) return false;
  if (VIDEO_EXT_RE.test(trimmed)) return false;
  return true;
}

/**
 * Detect whether a user profile already has a usable body photo on file, checking
 * `model_photo_url` first and falling back to any valid non-video image in `body_scan_photos`.
 */
export function resolveExistingBodyPhoto(
  profile: ProfileBodyPhotoFields | null | undefined
): ExistingBodyPhotoInfo {
  if (!profile) {
    return {
      hasExistingPhoto: false,
      existingPhotoUrl: null,
      source: null,
      hasCompletedScan: false,
    };
  }

  const hasCompletedScan = profile.body_scan_status === 'complete';

  if (isValidBodyPhotoUrl(profile.model_photo_url)) {
    return {
      hasExistingPhoto: true,
      existingPhotoUrl: profile.model_photo_url.trim(),
      source: 'model_photo_url',
      hasCompletedScan,
    };
  }

  if (Array.isArray(profile.body_scan_photos)) {
    const validImage = profile.body_scan_photos.find((entry) => isValidBodyPhotoUrl(entry));
    if (validImage) {
      return {
        hasExistingPhoto: true,
        existingPhotoUrl: validImage.trim(),
        source: 'body_scan_photos',
        hasCompletedScan,
      };
    }
  }

  return {
    hasExistingPhoto: false,
    existingPhotoUrl: null,
    source: null,
    hasCompletedScan,
  };
}

/**
 * Compute an aspect-ratio-preserving resize action for `expo-image-manipulator`.
 *
 * Per Expo SDK 54 `expo-image-manipulator` docs, specifying BOTH `width` and `height`
 * stretches/squashes the image to those exact dimensions. Passing only ONE axis scales
 * proportionally and keeps human body proportions intact for pose detection.
 */
export function computePortraitResizeAction(
  width?: number,
  height?: number,
  maxDimension: number = MAX_MODEL_PHOTO_DIMENSION
): ImageManipulator.Action[] {
  if (!width || !height || width <= 0 || height <= 0) {
    return [{ resize: { width: Math.min(1024, maxDimension) } }];
  }

  if (width <= maxDimension && height <= maxDimension) {
    return [];
  }

  if (height >= width) {
    return [{ resize: { height: maxDimension } }];
  }

  return [{ resize: { width: maxDimension } }];
}

/**
 * Append or refresh a cache-busting query parameter on a public storage URL so
 * React Native Image and downstream FASHN fetches never serve a stale overwritten photo.
 */
export function withCacheBuster(url: string, timestamp: number = Date.now()): string {
  const cleaned = url.replace(/([?&])v=\d+(&?)/, (_m, sep, trailing) => {
    if (sep === '?' && trailing) return '?';
    if (sep === '&' && trailing) return '&';
    return '';
  });
  const separator = cleaned.includes('?') ? '&' : '?';
  return `${cleaned}${separator}v=${timestamp}`;
}

/**
 * Lightweight, EXIF-safe, fail-open body photo framing check.
 *
 * Key guarantees to prevent spurious "step back" rejections on valid photos:
 * 1. Gallery selections are never rejected by client heuristics (user deliberately chose the photo).
 * 2. Aspect ratio is computed from post-EXIF-rotation manipulator dimensions (`thumb.width/thumb.height`)
 *    rather than raw sensor `width/height`, preventing EXIF-rotated upright portraits from failing as landscape.
 * 3. Lowered dark-frame byte floor (`< 600` chars) with fail-open on unavailable base64 so plain-wall studio
 *    photos do not trigger false rejections.
 * 4. All framing/lighting advisories return `isHardError: false`, allowing the user to proceed with "Use Photo Anyway".
 */
export async function validateBodyPhoto(
  uri: string,
  options: {
    source: BodyPhotoSource;
    width?: number;
    height?: number;
    bypassSoftWarnings?: boolean;
  }
): Promise<BodyPhotoValidationResult> {
  if (!uri || !uri.trim()) {
    return {
      ok: false,
      isHardError: true,
      warning: 'No photo selected. Please choose or take a photo.',
    };
  }

  // Deliberate gallery selections and explicit user overrides skip client heuristics.
  if (options.source === 'gallery' || options.bypassSoftWarnings) {
    return { ok: true, isHardError: false };
  }

  try {
    const thumb = await ImageManipulator.manipulateAsync(
      uri,
      [{ resize: { width: 96 } }],
      { compress: 0.55, format: ImageManipulator.SaveFormat.JPEG, base64: true }
    );

    // Prefer post-EXIF-rotation dimensions from the manipulator when valid;
    // fall back to caller dimensions only if manipulator did not report them.
    const w = thumb.width && thumb.width > 0 ? thumb.width : options.width || 96;
    const h = thumb.height && thumb.height > 0 ? thumb.height : options.height || 128;
    const aspectRatio = w / Math.max(h, 1);

    const b64Len = thumb.base64 ? thumb.base64.length : 0;

    // Fail-open when base64 is unavailable (common on Android content:// URIs or mocked environments)
    if (b64Len > 0 && b64Len < MIN_DARK_FRAME_B64_LEN) {
      return {
        ok: false,
        isHardError: false,
        aspectRatio,
        warning:
          'This photo looks very dark. For best results, use even lighting — or tap "Use Photo Anyway" to continue.',
      };
    }

    if (aspectRatio > MAX_PORTRAIT_ASPECT_RATIO) {
      return {
        ok: false,
        isHardError: false,
        aspectRatio,
        warning:
          'This photo looks horizontal. Upright full-body photos work best — or tap "Use Photo Anyway" to continue.',
      };
    }

    return { ok: true, isHardError: false, aspectRatio };
  } catch {
    // Fail-open on manipulator errors so valid photos are never blocked client-side.
    return { ok: true, isHardError: false };
  }
}

function extractErrorText(err: unknown): string {
  if (typeof err === 'string') return err.trim();
  if (err instanceof Error) return err.message.trim();
  if (err && typeof err === 'object' && 'message' in err) {
    const msg = (err as { message?: unknown }).message;
    if (typeof msg === 'string') return msg.trim();
    if (msg != null) return JSON.stringify(msg);
  }
  if (err && typeof err === 'object') {
    try {
      return JSON.stringify(err);
    } catch {
      return '';
    }
  }
  return '';
}

/**
 * Classify body photo upload, scan, or FASHN pose errors so network/server/unknown
 * failures are NEVER falsely blamed on framing ("move further back" / "step back").
 */
export function classifyBodyPhotoError(err: unknown): ClassifiedBodyPhotoError {
  const raw = extractErrorText(err);

  if (TIMEOUT_ERROR_RE.test(raw)) {
    return {
      kind: 'timeout',
      title: 'Request Timed Out',
      message:
        'The service took too long to respond — your photo was not rejected. Please try again.',
      canRetry: true,
      shouldSuggestKeepExisting: true,
    };
  }

  if (NETWORK_ERROR_RE.test(raw)) {
    return {
      kind: 'network',
      title: 'Connection Hiccup',
      message:
        'We could not reach the server right now — your photo was not rejected. Check your connection and try again.',
      canRetry: true,
      shouldSuggestKeepExisting: true,
    };
  }

  if (POSE_OR_FRAMING_ERROR_RE.test(raw)) {
    return {
      kind: 'pose_or_framing',
      title: 'Body Detection Issue',
      message:
        'The try-on service had trouble detecting a full-body pose in this photo. You can retry with this photo, keep your existing photo, or upload a clear upright head-to-toe shot.',
      canRetry: true,
      shouldSuggestKeepExisting: true,
    };
  }

  if (raw) {
    const truncated = raw.length > 180 ? `${raw.slice(0, 179).trimEnd()}…` : raw;
    return {
      kind: 'server',
      title: 'Upload / Processing Error',
      message: truncated,
      canRetry: true,
      shouldSuggestKeepExisting: true,
    };
  }

  return {
    kind: 'unknown',
    title: 'Something Went Wrong',
    message: 'Could not complete the request. Please try again.',
    canRetry: true,
    shouldSuggestKeepExisting: true,
  };
}
