/**
 * Strict uid-scoping authorization rules for the `r2-signed-url` Edge Function.
 *
 * Pure TypeScript module (no Deno globals) so both the live Supabase Edge
 * Function and Jest unit tests exercise the exact same policy code.
 */

export type PresignMethod = 'GET' | 'PUT';

export const ALLOWED_TOP_PREFIXES = new Set([
  'hair_plates',
  'watch_assets',
  'plates',
  'captures',
  'jobs',
  'renders',
  'garments',
  'outfits',
]);

export const MIN_EXPIRES_SECONDS = 60;
export const MAX_EXPIRES_SECONDS = 3600;
export const DEFAULT_EXPIRES_SECONDS = 900;

export interface OwnershipLookup {
  userOwnsSubject(uid: string, subjectId: string): Promise<boolean>;
  userOwnsJobOrReference(uid: string, jobId: string, fullKey: string): Promise<boolean>;
  userOwnsRender(uid: string, fullKey: string): Promise<boolean>;
}

export interface KeyValidationResult {
  valid: boolean;
  key?: string;
  topPrefix?: string;
  secondSegment?: string;
  reason?: string;
}

export interface AuthDecision {
  allowed: boolean;
  reason: string;
  normalizedKey?: string;
}

export function clampExpiresIn(raw: unknown): number {
  const n = typeof raw === 'number' && Number.isFinite(raw) ? Math.floor(raw) : DEFAULT_EXPIRES_SECONDS;
  return Math.max(MIN_EXPIRES_SECONDS, Math.min(MAX_EXPIRES_SECONDS, n));
}

export function normalizeMethod(raw: unknown): PresignMethod | null {
  if (raw === undefined || raw === null || raw === '') return 'GET';
  if (typeof raw !== 'string') return null;
  const upper = raw.trim().toUpperCase();
  if (upper === 'GET' || upper === 'PUT') return upper;
  return null;
}

/**
 * Validate and normalize an R2 object key. Rejects traversal, backslashes,
 * query/fragment suffixes, encoded slash/dot tricks, and non-whitelisted
 * top-level prefixes (e.g. `worker/`, `runpod-logs/`).
 */
export function validateObjectKey(rawKey: unknown): KeyValidationResult {
  if (typeof rawKey !== 'string') {
    return { valid: false, reason: 'invalid_key_type' };
  }
  const key = rawKey.trim();
  if (!key || key.length > 1024) {
    return { valid: false, reason: 'invalid_key_length' };
  }
  if (
    key.startsWith('/') ||
    key.endsWith('/') ||
    key.includes('\\') ||
    key.includes('?') ||
    key.includes('#') ||
    key.includes('//') ||
    /[\x00-\x1f\x7f]/.test(key)
  ) {
    return { valid: false, reason: 'unsafe_key_characters' };
  }
  const lower = key.toLowerCase();
  if (lower.includes('%2e') || lower.includes('%2f') || lower.includes('%5c') || lower.includes('%00')) {
    return { valid: false, reason: 'encoded_traversal_denied' };
  }

  const segments = key.split('/');
  if (segments.length < 3) {
    // All user-scoped keys have at least <prefix>/<scope-or-id>/<filename>
    // (exception: renders/<file> could have 2 segments if flat, checked below)
    if (!(segments.length === 2 && segments[0] === 'renders')) {
      return { valid: false, reason: 'key_too_shallow' };
    }
  }
  for (const seg of segments) {
    if (!seg || seg === '.' || seg === '..') {
      return { valid: false, reason: 'path_traversal_denied' };
    }
  }

  const topPrefix = segments[0];
  if (!ALLOWED_TOP_PREFIXES.has(topPrefix)) {
    return { valid: false, reason: `prefix_denied:${topPrefix}` };
  }

  return {
    valid: true,
    key,
    topPrefix,
    secondSegment: segments[1],
  };
}

/**
 * Extract `subject_id` from canonical `avatar_id` (`av_<subject_id>_<mode>`).
 */
export function subjectIdFromAvatarId(avatarId: string | null | undefined): string | null {
  const parts = String(avatarId ?? '').trim().split('_');
  if (parts.length >= 3 && parts[0] === 'av') {
    return parts.slice(1, -1).join('_') || null;
  }
  return null;
}

/**
 * Authorize whether authenticated user `uid` may mint a presigned `method` URL
 * for `rawKey`. Default-deny on every path not explicitly authorized.
 */
export async function authorizeKeyAccess(params: {
  uid: string;
  isAnonymous?: boolean;
  rawKey: unknown;
  method: PresignMethod;
  lookup: OwnershipLookup;
}): Promise<AuthDecision> {
  const uid = typeof params.uid === 'string' ? params.uid.trim() : '';
  if (!uid || params.isAnonymous) {
    return { allowed: false, reason: 'authentication_required' };
  }

  const check = validateObjectKey(params.rawKey);
  if (!check.valid || !check.key || !check.topPrefix || !check.secondSegment) {
    return { allowed: false, reason: check.reason ?? 'invalid_key' };
  }

  const authRef = `auth_${uid}`;
  const { key, topPrefix, secondSegment } = check;
  const { method, lookup } = params;

  // 1. Hair plates: strictly own auth_<uid> prefix, read-only for clients
  if (topPrefix === 'hair_plates') {
    if (secondSegment !== authRef) {
      return { allowed: false, reason: 'hair_plates_uid_mismatch' };
    }
    if (method !== 'GET') {
      return { allowed: false, reason: 'hair_plates_read_only' };
    }
    return { allowed: true, reason: 'hair_plates_own_uid', normalizedKey: key };
  }

  // 1b. Watch assets: strictly own auth_<uid> scope; GET for hydration, PUT for
  // raw-photo upload & plate/render writes issued client-side (service-role
  // worker writes bypass this function entirely).
  if (topPrefix === 'watch_assets') {
    if (secondSegment !== authRef) {
      return { allowed: false, reason: 'watch_assets_uid_mismatch' };
    }
    return { allowed: true, reason: 'watch_assets_own_uid', normalizedKey: key };
  }

  // 2. Avatar plates, garments, outfits: strictly own auth_<uid> prefix
  if (topPrefix === 'plates' || topPrefix === 'garments' || topPrefix === 'outfits') {
    if (secondSegment !== authRef) {
      return { allowed: false, reason: `${topPrefix}_uid_mismatch` };
    }
    return { allowed: true, reason: `${topPrefix}_own_uid`, normalizedKey: key };
  }

  // 3. Captures: auth_<uid> prefix OR subject_id owned by uid in approach2_subjects
  if (topPrefix === 'captures') {
    if (secondSegment === authRef) {
      return { allowed: true, reason: 'captures_own_auth_ref', normalizedKey: key };
    }
    // Never allow cross-user auth_<other> even if a DB row were misconfigured
    if (secondSegment.startsWith('auth_')) {
      return { allowed: false, reason: 'captures_other_auth_ref_denied' };
    }
    const ownsSubject = await lookup.userOwnsSubject(uid, secondSegment);
    if (ownsSubject) {
      return { allowed: true, reason: 'captures_owned_subject', normalizedKey: key };
    }
    return { allowed: false, reason: 'captures_subject_not_owned' };
  }

  // 4. Jobs: GET only; verified via approach2_jobs payload ownership OR owned row URI ref
  if (topPrefix === 'jobs') {
    if (method !== 'GET') {
      return { allowed: false, reason: 'jobs_read_only' };
    }
    const ownsJob = await lookup.userOwnsJobOrReference(uid, secondSegment, key);
    if (ownsJob) {
      return { allowed: true, reason: 'jobs_owned', normalizedKey: key };
    }
    return { allowed: false, reason: 'jobs_not_owned' };
  }

  // 5. Renders: GET only; own auth_<uid> prefix OR owned render cache / row reference
  if (topPrefix === 'renders') {
    if (method !== 'GET') {
      return { allowed: false, reason: 'renders_read_only' };
    }
    if (secondSegment === authRef) {
      return { allowed: true, reason: 'renders_own_auth_ref', normalizedKey: key };
    }
    if (secondSegment.startsWith('auth_')) {
      return { allowed: false, reason: 'renders_other_auth_ref_denied' };
    }
    const ownsRender = await lookup.userOwnsRender(uid, key);
    if (ownsRender) {
      return { allowed: true, reason: 'renders_owned', normalizedKey: key };
    }
    return { allowed: false, reason: 'renders_not_owned' };
  }

  return { allowed: false, reason: 'default_deny' };
}
