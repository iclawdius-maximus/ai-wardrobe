/**
 * Approach2 storage URL resolver.
 *
 * Since privacy lockdown (migration 20261226143000_privacy_scoping.sql), the
 * `approach2-artifacts` bucket is non-public (`public = false`) so anon
 * clients cannot bypass storage.objects RLS via `/object/public/`.
 *
 * Pipeline paths (`captures/`, `jobs/`, `renders/`, `worker/`, `runpod-logs/`)
 * still have a public SELECT RLS policy, and user likeness plates
 * (`hair_plates/auth_<uid>/`, `plates/auth_<uid>/`) have an authenticated
 * own-uid SELECT RLS policy — BOTH work via `createSignedUrl(...)`, whereas
 * `/storage/v1/object/public/approach2-artifacts/...` returns HTTP 400.
 *
 * This helper transparently upgrades legacy `/object/public/approach2-artifacts/`
 * URLs into fresh signed URLs using the single shared Supabase client (carrying
 * the active user's JWT when signed in).
 */
import { supabase } from '../supabase';

const BUCKET = 'approach2-artifacts';
const STORAGE_PREFIX_RE =
  /\/storage\/v1\/object\/(?:public|sign|authenticated)\/approach2-artifacts\/(.+?)(?:\?.*)?$/;

export function extractApproach2ArtifactPath(uri: string): string | null {
  if (!uri || typeof uri !== 'string') return null;
  const m = uri.match(STORAGE_PREFIX_RE);
  if (!m?.[1]) return null;
  try {
    return decodeURIComponent(m[1]);
  } catch {
    return m[1];
  }
}

export async function resolveApproach2StorageUri(
  uri: string,
  expiresInSeconds = 60 * 60 * 24,
): Promise<string> {
  const objectPath = extractApproach2ArtifactPath(uri);
  if (!objectPath) return uri;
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
