/**
 * Cloudflare R2 presigned-URL storage client for the mobile app.
 *
 * The R2 bucket (`ai-wardrobe`) is strictly private and NO S3/R2 secrets ever
 * ship in the app bundle. Every GET and PUT URL is minted on demand through
 * the JWT-verified `r2-signed-url` Supabase Edge Function, which enforces
 * strict per-uid scoping and denies anonymous callers.
 */

import { supabase, waitForAuthSession } from '../supabase';

export const R2_BUCKET = 'ai-wardrobe';
export const R2_DEFAULT_TTL_SECONDS = 900; // 15 min short-TTL

const R2_SCHEME_RE = /^r2:\/\/([a-z0-9-]+)\/(.+?)(?:\?.*)?$/i;
const R2_HTTPS_RE =
  /^https:\/\/[a-z0-9-]+\.r2\.cloudflarestorage\.com\/([a-z0-9-]+)\/(.+?)(?:\?.*)?$/i;
const SUPABASE_ARTIFACT_RE =
  /\/storage\/v1\/object\/(?:public|sign|authenticated)\/approach2-artifacts\/(.+?)(?:\?.*)?$/;

export function buildCanonicalR2Uri(objectKey: string, bucket = R2_BUCKET): string {
  const cleanKey = objectKey.replace(/^\/+/, '');
  return `r2://${bucket}/${cleanKey}`;
}

export function isCanonicalR2Uri(uri: string | null | undefined): boolean {
  return typeof uri === 'string' && R2_SCHEME_RE.test(uri.trim());
}

/**
 * Extract the bucket-relative object key from:
 *   - canonical R2 URIs: `r2://ai-wardrobe/<key>`
 *   - presigned R2 URLs: `https://<account>.r2.cloudflarestorage.com/ai-wardrobe/<key>?...`
 *   - legacy Supabase Storage URLs: `.../storage/v1/object/(public|sign|authenticated)/approach2-artifacts/<key>`
 */
export function extractR2OrArtifactKey(uri: string | null | undefined): string | null {
  if (!uri || typeof uri !== 'string') return null;
  const trimmed = uri.trim();
  if (!trimmed) return null;

  for (const re of [R2_SCHEME_RE, R2_HTTPS_RE]) {
    const m = trimmed.match(re);
    if (m?.[2]) {
      try {
        return decodeURIComponent(m[2]);
      } catch {
        return m[2];
      }
    }
  }

  const supaMatch = trimmed.match(SUPABASE_ARTIFACT_RE);
  if (supaMatch?.[1]) {
    try {
      return decodeURIComponent(supaMatch[1]);
    } catch {
      return supaMatch[1];
    }
  }

  return null;
}

export type R2PresignResult =
  | {
      status: 'ok';
      url: string;
      key: string;
      expiresIn: number;
      expiresAt: number;
    }
  | {
      status: 'not_found' | 'forbidden' | 'unauthenticated' | 'unavailable' | 'error';
      reason?: string;
    };

function extractHttpStatus(err: unknown): number | null {
  if (!err || typeof err !== 'object') return null;
  const ctx = (err as { context?: { status?: unknown } }).context;
  if (ctx && typeof ctx.status === 'number') return ctx.status;
  const status = (err as { status?: unknown }).status;
  if (typeof status === 'number') return status;
  return null;
}

/**
 * Call the JWT-verified `r2-signed-url` Edge Function to mint a short-TTL
 * presigned GET or PUT URL for `key`.
 */
export async function requestR2SignedUrl(params: {
  key: string;
  method?: 'GET' | 'PUT';
  expiresIn?: number;
  checkExists?: boolean;
}): Promise<R2PresignResult> {
  const invoke = supabase.functions?.invoke;
  if (typeof invoke !== 'function') {
    return { status: 'unavailable', reason: 'functions_client_unavailable' };
  }

  const session = await waitForAuthSession();
  const accessToken = session?.access_token;
  if (!accessToken) {
    return { status: 'unauthenticated', reason: 'no_auth_session' };
  }

  const method = params.method ?? 'GET';
  const expiresIn = params.expiresIn ?? R2_DEFAULT_TTL_SECONDS;
  const cleanKey = params.key.replace(/^\/+/, '');

  try {
    const { data, error } = await invoke.call(supabase.functions, 'r2-signed-url', {
      body: {
        key: cleanKey,
        method,
        expiresIn,
        ...(params.checkExists ? { checkExists: true } : {}),
      },
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    });

    if (error) {
      const httpStatus = extractHttpStatus(error);
      if (httpStatus === 404) {
        return { status: 'not_found', reason: 'object_not_found' };
      }
      if (httpStatus === 401) {
        return { status: 'unauthenticated', reason: 'invalid_token' };
      }
      if (httpStatus === 403) {
        return { status: 'forbidden', reason: 'scope_denied' };
      }
      console.warn(
        '[r2Storage] r2-signed-url error:',
        method,
        cleanKey,
        httpStatus ?? (error as Error)?.message ?? 'unknown',
      );
      return { status: 'error', reason: (error as Error)?.message ?? 'invoke_error' };
    }

    const payload = data as
      | {
          ok?: boolean;
          url?: string;
          key?: string;
          expiresIn?: number;
          expiresAt?: number;
          exists?: boolean;
          error?: string;
          reason?: string;
        }
      | null;

    if (payload?.ok && typeof payload.url === 'string' && payload.url.startsWith('https://')) {
      const ttl = typeof payload.expiresIn === 'number' ? payload.expiresIn : expiresIn;
      const expAt =
        typeof payload.expiresAt === 'number' ? payload.expiresAt : Date.now() + ttl * 1000;
      console.log('[r2Storage] r2-signed-url OK:', method, cleanKey, `ttl=${ttl}s`);
      return {
        status: 'ok',
        url: payload.url,
        key: payload.key || cleanKey,
        expiresIn: ttl,
        expiresAt: expAt,
      };
    }

    if (payload?.exists === false) {
      return { status: 'not_found', reason: 'object_not_found' };
    }

    return {
      status: 'error',
      reason: payload?.reason || payload?.error || 'empty_signed_url',
    };
  } catch (err) {
    console.warn(
      '[r2Storage] r2-signed-url threw:',
      method,
      cleanKey,
      String((err as Error)?.message ?? err),
    );
    return { status: 'error', reason: String((err as Error)?.message ?? err) };
  }
}

/**
 * Upload raw bytes directly to private R2 bucket `ai-wardrobe` via a
 * short-TTL presigned PUT URL from `r2-signed-url`. Returns the canonical
 * `r2://ai-wardrobe/<key>` URI on success, or throws on HTTP PUT failure.
 */
export async function uploadBytesToR2(params: {
  key: string;
  bytes: ArrayBuffer | Uint8Array;
  contentType: string;
  expiresIn?: number;
}): Promise<{ ok: true; canonicalUri: string; key: string } | { ok: false; status: string; reason?: string }> {
  const signed = await requestR2SignedUrl({
    key: params.key,
    method: 'PUT',
    expiresIn: params.expiresIn ?? 300,
  });
  if (signed.status !== 'ok') {
    return { ok: false, status: signed.status, reason: signed.reason };
  }

  const putRes = await fetch(signed.url, {
    method: 'PUT',
    headers: {
      'Content-Type': params.contentType,
    },
    body: params.bytes as unknown as BodyInit,
  });

  if (!putRes.ok) {
    return {
      ok: false,
      status: 'put_failed',
      reason: `R2 PUT HTTP ${putRes.status}`,
    };
  }

  console.log('[r2Storage] R2 PUT OK:', signed.key);
  return {
    ok: true,
    canonicalUri: buildCanonicalR2Uri(signed.key),
    key: signed.key,
  };
}
