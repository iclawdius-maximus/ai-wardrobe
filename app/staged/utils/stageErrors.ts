/**
 * Error classification & presentation for Staged First-Run pipeline screens
 * (S2 AvatarBuildStage, S4 DigitizeStage, S5 RevealStage).
 *
 * Prevents network / timeout / backend infrastructure outages from being masked
 * behind capture-coach framing copy ("Step back so head and shoes fit in frame"
 * or "lay the garment flat on a plain surface").
 */

export type StageErrorKind = 'network' | 'timeout' | 'cancelled' | 'server' | 'unknown';

export interface ClassifiedStageError {
  kind: StageErrorKind;
  userMessage: string;
}

export type StagedFlowKind = 'avatar' | 'digitize' | 'reveal';

export interface StageErrorPresentation {
  kind: Exclude<StageErrorKind, 'cancelled'>;
  title: string;
  body: string;
  /** True when in-place "Try again" should be promoted as the primary CTA. */
  preferRetry: boolean;
}

export const CONNECTION_HICCUP_TITLE = 'Connection hiccup';
export const CONNECTION_HICCUP_BODY =
  "We couldn't reach the studio just now — check your connection and try again in a minute.";

export const AVATAR_COACH_TITLE = 'Could not calibrate body';
export const AVATAR_COACH_BODY =
  "Let's try that again — we weren't able to see your full body clearly. Step back so head and shoes fit in frame.";

export const DIGITIZE_COACH_TITLE = 'Could not isolate garment';
export const DIGITIZE_COACH_BODY =
  "Let's try that again — lay the garment flat on a plain surface with even light.";

export const REVEAL_FALLBACK_BODY =
  "Let's try that again — styling took a little longer than expected.";

export const UNKNOWN_STAGE_ERROR_TITLE = 'Something went wrong';
export const UNKNOWN_STAGE_ERROR_MESSAGE =
  'Something went wrong — please try again.';

export const MAX_SERVER_ERROR_CHARS = 180;

/**
 * Explicit, unambiguous engine/worker framing & pose-QA substrings for S2
 * (Avatar build) that should retain the body capture-coach copy.
 *
 * Intentionally tightened to exclude generic bare `qa gate failed`, VLM
 * nondeterminism (`full_body_visible`, `camera_tilt`), inter-pass generation
 * drift, and broad substrings (`full body`, `cropped`, `framing`, `too dark`).
 */
export const AVATAR_FRAMING_ERROR_PATTERNS: readonly string[] = [
  'qa gate failed: face/head missing',
  'pose qa gate failed',
  'face/head missing',
  'missing anatomy joints',
  'unable to detect pose',
  'no pose detected',
  'poseerror',
  'head not detected',
  'face not detected',
  'person not detected',
  'body not detected',
  'no person detected',
] as const;

/**
 * Worker / VLM nondeterministic QA or opaque avatar failure tokens that must
 * NOT blame user framing — instead they present neutral retry copy.
 */
export const AVATAR_NONDETERMINISTIC_QA_PATTERNS: readonly string[] = [
  'qa gate failed',
  'full_body_visible',
  'camera_tilt',
  'audit_capture',
  'vlm_audit',
  'avatar_build_failed',
  'stage_failed',
  'ip-1 failed',
  'ip-4 failed',
  'keypoint drift',
  'head ratio drift',
  'shoulder line drift',
  'leg/torso split drift',
] as const;

/**
 * Explicit engine/worker framing & cutout-QA substrings for S4 (Garment digitize)
 * that should retain the garment capture-coach copy.
 *
 * Sourced from `approach2_worker/worker.py`, `approach2_worker/track1_synth.py`,
 * `approach2_worker/inter_pass_qa.py`, and `approach2_worker/vlm_fallback.py`.
 */
export const DIGITIZE_FRAMING_ERROR_PATTERNS: readonly string[] = [
  'empty_garment_fg',
  'garment-class cutout failed',
  'qa gate failed',
  'ip-3 failed',
  'seam sobel halo',
  'flatlay_confidence',
  'edges_clean',
  'no garment',
  'garment not detected',
  'empty cutout',
  'empty mask',
  'empty foreground',
  'background clutter',
  'low contrast',
  'cropped',
  'out of frame',
  'too dark',
  'low light',
  'framing',
] as const;

/**
 * Explicit engine/worker QA substrings for S5 (Reveal outfit render).
 */
export const REVEAL_QA_ERROR_PATTERNS: readonly string[] = [
  'qa gate failed: face/head missing',
  'qa gate failed',
  'ip-1 failed',
  'ip-2 failed',
  'ip-3 failed',
  'ip-4 failed',
  'ip-5 failed',
  'inner layer wiped',
] as const;

const NETWORK_ERROR_CODES = new Set([
  'ECONNREFUSED',
  'ECONNRESET',
  'ENOTFOUND',
  'ENETUNREACH',
  'EHOSTUNREACH',
  'EAI_AGAIN',
  'ERR_NETWORK',
  'ERR_INTERNET_DISCONNECTED',
  'ERR_NAME_NOT_RESOLVED',
  'ERR_CONNECTION_REFUSED',
  'ERR_CONNECTION_RESET',
]);

const TIMEOUT_ERROR_CODES = new Set([
  'ETIMEDOUT',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
]);

const NETWORK_MESSAGE_RE =
  /network request failed|failed to fetch|fetch failed|\bload failed\b|networkerror|network error|internet connection appears to be offline|\boffline\b|unable to resolve host|could not resolve host|unreachable|connection refused|connection reset|econnrefused|econnreset|enotfound|enetunreach|ehostunreach|eai_again|err_network|socket hang up|failed to connect/i;

const FETCH_TYPEERROR_RE =
  /fetch|network|load|connect|host|dns|offline|socket|ssl|tls|http/i;

const TIMEOUT_MESSAGE_RE = /\btimed?\s*out\b|\btimeout\b|\bETIMEDOUT\b/i;

function getErrorName(err: unknown): string {
  if (err && typeof err === 'object' && 'name' in err) {
    return String((err as { name?: unknown }).name ?? '');
  }
  return '';
}

function getErrorMessage(err: unknown): string {
  if (typeof err === 'string') return err;
  if (err && typeof err === 'object' && 'message' in err) {
    return String((err as { message?: unknown }).message ?? '');
  }
  return '';
}

function getErrorCode(err: unknown): string {
  if (err && typeof err === 'object' && 'code' in err) {
    return String((err as { code?: unknown }).code ?? '');
  }
  return '';
}

function isNonRetryableStageError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  return (
    getErrorName(err) === 'NonRetryableStageError' ||
    (err as { nonRetryable?: unknown }).nonRetryable === true
  );
}

export function truncateErrorDetail(raw: string, maxChars: number = MAX_SERVER_ERROR_CHARS): string {
  const cleaned = raw.replace(/\s+/g, ' ').trim();
  if (!cleaned) return '';
  if (cleaned.length <= maxChars) return cleaned;
  return `${cleaned.slice(0, Math.max(1, maxChars - 1)).trimEnd()}…`;
}

/**
 * Classify a rejected stage pipeline error into a failure mode and user-facing message.
 */
export function classifyStageError(err: unknown): ClassifiedStageError {
  const rawMessage = getErrorMessage(err).trim();
  const name = getErrorName(err);
  const code = getErrorCode(err).toUpperCase();

  // 1. Explicit user/lifecycle cancellation — silently ignored by callers.
  if (rawMessage === 'CANCELLED') {
    return { kind: 'cancelled', userMessage: '' };
  }

  // 2. AbortError / AbortSignal.timeout DOMException "TimeoutError" / poll TIMEOUT => timeout.
  if (
    name === 'TimeoutError' ||
    name === 'AbortError' ||
    rawMessage === 'TIMEOUT' ||
    TIMEOUT_ERROR_CODES.has(code)
  ) {
    return { kind: 'timeout', userMessage: CONNECTION_HICCUP_BODY };
  }

  const nonRetryable = isNonRetryableStageError(err);

  if (!nonRetryable && TIMEOUT_MESSAGE_RE.test(rawMessage)) {
    return { kind: 'timeout', userMessage: CONNECTION_HICCUP_BODY };
  }

  // 3. Fetch network failures (TypeError from fetch on unreachable host / offline,
  //    or wrapped Supabase/storage/queue network errors).
  if (!nonRetryable) {
    if (NETWORK_ERROR_CODES.has(code) || NETWORK_MESSAGE_RE.test(rawMessage)) {
      return { kind: 'network', userMessage: CONNECTION_HICCUP_BODY };
    }
    if (err && typeof err === 'object' && 'cause' in err) {
      const cause = (err as { cause?: unknown }).cause;
      if (cause !== undefined && cause !== err) {
        const nested = classifyStageError(cause);
        if (nested.kind === 'network' || nested.kind === 'timeout') {
          return nested;
        }
      }
    }
    if ((err instanceof TypeError || name === 'TypeError') && FETCH_TYPEERROR_RE.test(rawMessage)) {
      return { kind: 'network', userMessage: CONNECTION_HICCUP_BODY };
    }
  }

  // 4. NonRetryableStageError with engine-provided error detail => server.
  if (nonRetryable) {
    const detail = truncateErrorDetail(rawMessage);
    return {
      kind: 'server',
      userMessage: detail || UNKNOWN_STAGE_ERROR_MESSAGE,
    };
  }

  // 5. Fallback unknown error.
  return {
    kind: 'unknown',
    userMessage: truncateErrorDetail(rawMessage) || UNKNOWN_STAGE_ERROR_MESSAGE,
  };
}

/**
 * Returns true if an engine-provided error message corresponds to a capture framing
 * or QA check failure for the given stage (and should therefore keep capture-coach copy).
 */
export function isFramingOrQaEngineError(stage: StagedFlowKind, engineError: string): boolean {
  const lower = engineError.toLowerCase();
  if (!lower) return false;
  const patterns =
    stage === 'avatar'
      ? AVATAR_FRAMING_ERROR_PATTERNS
      : stage === 'digitize'
        ? DIGITIZE_FRAMING_ERROR_PATTERNS
        : REVEAL_QA_ERROR_PATTERNS;
  return patterns.some((token) => lower.includes(token));
}

/**
 * Returns true if an avatar server error is a nondeterministic worker/VLM QA
 * rejection or opaque failure code that should surface neutral retry copy
 * instead of framing-coach copy or raw internal QA flags.
 */
export function isNondeterministicAvatarQaError(engineError: string): boolean {
  const lower = engineError.toLowerCase();
  if (!lower) return false;
  if (isFramingOrQaEngineError('avatar', lower)) return false;
  return AVATAR_NONDETERMINISTIC_QA_PATTERNS.some((token) => lower.includes(token));
}

/**
 * Resolve final title, body, and retry priority for a stage screen error banner.
 * Returns `null` when the error is an explicit cancellation (silently ignored).
 */
export function resolveStageErrorPresentation(
  stage: StagedFlowKind,
  err: unknown,
  options?: { defaultTitle?: string },
): StageErrorPresentation | null {
  const classified = classifyStageError(err);
  if (classified.kind === 'cancelled') {
    return null;
  }

  if (classified.kind === 'network' || classified.kind === 'timeout') {
    return {
      kind: classified.kind,
      title: CONNECTION_HICCUP_TITLE,
      body: CONNECTION_HICCUP_BODY,
      preferRetry: true,
    };
  }

  const defaultTitle =
    options?.defaultTitle ??
    (stage === 'avatar'
      ? AVATAR_COACH_TITLE
      : stage === 'digitize'
        ? DIGITIZE_COACH_TITLE
        : 'Styling interrupted');
  const coachBody =
    stage === 'avatar'
      ? AVATAR_COACH_BODY
      : stage === 'digitize'
        ? DIGITIZE_COACH_BODY
        : REVEAL_FALLBACK_BODY;

  if (classified.kind === 'server') {
    if (isFramingOrQaEngineError(stage, classified.userMessage)) {
      return {
        kind: 'server',
        title: defaultTitle,
        body: coachBody,
        preferRetry: stage === 'reveal',
      };
    }
    if (stage === 'avatar' && isNondeterministicAvatarQaError(classified.userMessage)) {
      return {
        kind: 'server',
        title: options?.defaultTitle ?? UNKNOWN_STAGE_ERROR_TITLE,
        body: UNKNOWN_STAGE_ERROR_MESSAGE,
        preferRetry: true,
      };
    }
    return {
      kind: 'server',
      title: defaultTitle,
      body: classified.userMessage,
      preferRetry: true,
    };
  }

  // Unclassified / unknown errors (Supabase upload errors, HTTP 502, JS exceptions,
  // etc.) must NEVER fall through to framing-coach copy. Always surface neutral copy
  // and promote in-place retry.
  return {
    kind: 'unknown',
    title: options?.defaultTitle ?? UNKNOWN_STAGE_ERROR_TITLE,
    body: UNKNOWN_STAGE_ERROR_MESSAGE,
    preferRetry: true,
  };
}
