/**
 * Approach2 storage URL resolver — R2 primary with temporary Supabase fallback.
 *
 * User image objects live in the private Cloudflare R2 bucket `ai-wardrobe`
 * (mirroring the `approach2-artifacts` path layout). This helper extracts the
 * bucket-relative key from canonical `r2://ai-wardrobe/...` URIs, presigned R2
 * URLs, or legacy Supabase `/object/(public|sign|authenticated)/approach2-artifacts/`
 * URLs and mints a fresh short-TTL R2 presigned GET via the JWT-verified
 * `r2-signed-url` Edge Function.
 *
 * Temporary transition fallback: if R2 presigning is unavailable or returns a
 * miss during cut-over, falls back to Supabase `createSignedUrl(...)`.
 */
import { supabase } from '../supabase';
import {
  extractR2OrArtifactKey,
  requestR2SignedUrl,
  R2_DEFAULT_TTL_SECONDS,
} from './r2Storage';

const BUCKET = 'approach2-artifacts';

export function extractApproach2ArtifactPath(uri: string): string | null {
  return extractR2OrArtifactKey(uri);
}

export async function resolveApproach2StorageUri(
  uri: string,
  expiresInSeconds = R2_DEFAULT_TTL_SECONDS,
): Promise<string> {
  const objectPath = extractApproach2ArtifactPath(uri);
  if (!objectPath) return uri;

  // 1. Primary path: R2 presigned GET via JWT-verified Edge Function
  try {
    const r2 = await requestR2SignedUrl({
      key: objectPath,
      method: 'GET',
      expiresIn: Math.min(3600, Math.max(60, expiresInSeconds)),
    });
    if (r2.status === 'ok') {
      return r2.url;
    }
  } catch (err) {
    console.warn(
      '[storageUrls] R2 presign threw for',
      objectPath,
      String((err as Error)?.message ?? err),
    );
  }

  // 2. Temporary Supabase fallback (retained until owner approves source cut-over)
  try {
    const storageFrom = supabase.storage?.from?.(BUCKET);
    if (!storageFrom?.createSignedUrl) return uri;
    const { data, error } = await storageFrom.createSignedUrl(
      objectPath,
      expiresInSeconds,
    );
    if (error || !data?.signedUrl) {
      console.warn(
        '[storageUrls] createSignedUrl failed for',
        objectPath,
        error?.message ?? 'empty signedUrl',
      );
      return uri;
    }
    return data.signedUrl;
  } catch (err) {
    console.warn(
      '[storageUrls] createSignedUrl threw for',
      objectPath,
      String((err as Error)?.message ?? err),
    );
    return uri;
  }
}
