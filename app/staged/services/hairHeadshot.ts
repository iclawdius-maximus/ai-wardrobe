/**
 * User headshot extraction (Hairstyles v1.2 — J amendment 14:43).
 *
 * THE DECK BASE IS THE USER'S OWN AVATAR PHOTO: a neckline-and-up crop of
 * the existing avatar image (AvatarProfile.frontImageUrl / localFrontUri,
 * the front capture the avatar was built from), used as the SAME base on
 * every picker card while per-style renders hydrate over the wire.
 *
 * Client-side only (an expo-image-manipulator crop — never an engine job
 * and never an outfit-render dependency). The crop is:
 *   1. Cached on-device (AsyncStorage per avatar+source-URI identity) —
 *      re-open of the picker is instant, offline-safe.
 *   2. Uploaded once to Supabase Storage `approach2-artifacts` under
 *      `hair/<userRef>/headshot.jpg` so per-style `head_render` jobs can
 *      reference a stable URL as their model/base image (stagedPipeline
 *      uploadCaptureImage convention; the worker downloads the reference,
 *      no app presence required at poll time).
 *
 * GRACEFUL DEGRADATION (spec'd fallback): no avatar / failed crop →
 * resolveUserHeadshot() returns null and the picker falls back to the
 * documented v1.1 behavior (bundled style exemplar cards) PLUS the line
 * 'Upload your body photo to see styles on you'.
 *
 * OUTFIT INVARIANT (spec decision 2): nothing here touches outfitGen or
 * any outfit/vton render path — a local crop + one storage upload only.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import {
  ImageManipulator,
  SaveFormat,
  manipulateAsync,
} from 'expo-image-manipulator';
import { supabase } from '../../../lib/supabase';
import {
  buildCanonicalR2Uri,
  extractR2OrArtifactKey,
  requestR2SignedUrl,
  uploadBytesToR2,
} from '../../../lib/approach2/r2Storage';
import { resolveApproach2StorageUri } from '../../../lib/approach2/storageUrls';
import { loadAccountWardrobeFromSupabase } from './anonDataMigration';
import { isAuthenticatedHairRef } from './hairPreferences';
import { Platform } from 'react-native';
import type { AvatarProfile } from '../types';

const HEADSHOT_CACHE_KEY = '@ai_wardrobe_hair_headshot_v1';

/** In-memory session cache of R2 object keys already verified live via HEAD.
 * Prevents 25 parallel hydrateHairCard calls from repeating existence checks
 * while still detecting server-side purges/GC on the first Generate tap of a
 * session. */
const verifiedRemoteHeadshotKeys = new Set<string>();

/** Clear in-memory verified remote headshot keys (called on auth/session reset). */
export function resetVerifiedHeadshotCache(): void {
  verifiedRemoteHeadshotKeys.clear();
}

function safeExtractR2Key(uri: string | null | undefined): string | null {
  if (typeof extractR2OrArtifactKey === 'function') {
    return extractR2OrArtifactKey(uri);
  }
  if (!uri || typeof uri !== 'string') return null;
  const m = uri.trim().match(/^r2:\/\/[a-z0-9-]+\/(.+?)(?:\?.*)?$/i);
  return m?.[1] ?? null;
}

function safeCanonicalR2Uri(key: string): string {
  if (typeof buildCanonicalR2Uri === 'function') {
    return buildCanonicalR2Uri(key);
  }
  return `r2://ai-wardrobe/${key.replace(/^\/+/, '')}`;
}

/** Neckline-and-up crop: top band of the front capture. Standard staged
 * captures are head-centered portraits, so a top-strip crop of this
 * fraction (centered horizontally) reliably frames head + shoulders. */
export const HEADSHOT_CROP_FRACTION = 0.42;
/** Render width of the produced crop (height follows source aspect). */
export const HEADSHOT_TARGET_WIDTH = 720;

export interface UserHeadshot {
  /** Local device URI of the neckline-up crop (picker card base). */
  localUri: string;
  /** Stable public URL the head_render jobs reference (null until the
   * once-per-user upload succeeds; enqueue retries it opportunistically). */
  remoteUri: string | null;
  sourceUri: string;
  avatarId: string;
}

interface CacheShape {
  [avatarSourceKey: string]: { localUri: string; remoteUri?: string | null };
}

/** The avatar identity the crop is bound to: avatarId + stable source key
 * (normalized across presigned R2 query refreshes so a refreshed signature
 * for the same photo still hits cache, while a new photo key produces a fresh crop). */
function headshotCacheKeyFor(avatar: AvatarProfile): string {
  const raw = avatar.frontImageUrl || avatar.avatarUri || avatar.localFrontUri || '';
  const stableSource = safeExtractR2Key(raw) || raw;
  return `${avatar.avatarId}|${stableSource}`;
}

function pickSourceCandidates(avatar: AvatarProfile): string[] {
  const ordered = [
    avatar.frontImageUrl,
    avatar.avatarUri,
    avatar.localFrontUri,
  ];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of ordered) {
    const trimmed = typeof raw === 'string' ? raw.trim() : '';
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

async function readCache(): Promise<CacheShape> {
  try {
    const raw = await AsyncStorage.getItem(HEADSHOT_CACHE_KEY);
    return raw ? (JSON.parse(raw) as CacheShape) : {};
  } catch {
    return {};
  }
}

async function writeCache(cache: CacheShape): Promise<void> {
  try {
    await AsyncStorage.setItem(HEADSHOT_CACHE_KEY, JSON.stringify(cache));
  } catch {
    // cache is best-effort; crop can always be regenerated locally
  }
}

export function mergeRemoteHeadshotUri(
  avatar: AvatarProfile,
  remoteUri: string,
): Promise<void> {
  return (async () => {
    const key = headshotCacheKeyFor(avatar);
    const cache = await readCache();
    const entry = cache[key];
    if (!entry) return;
    cache[key] = { ...entry, remoteUri };
    await writeCache(cache);
  })();
}

/** Clear a stale/purged `remoteUri` from the cached headshot entry while keeping the local crop. */
export async function clearRemoteHeadshotUri(avatar: AvatarProfile): Promise<void> {
  const key = headshotCacheKeyFor(avatar);
  const cache = await readCache();
  const entry = cache[key];
  if (!entry) return;
  cache[key] = { ...entry, remoteUri: null };
  await writeCache(cache);
}

/** Drop the cached headshot entry entirely so the next resolve re-crops from the avatar source. */
export async function invalidateCachedHeadshot(avatar: AvatarProfile): Promise<void> {
  const key = headshotCacheKeyFor(avatar);
  const cache = await readCache();
  if (key in cache) {
    delete cache[key];
    await writeCache(cache);
  }
}

/**
 * Produce (or serve from cache) the user's neckline-up headshot crop.
 * Tries every candidate URI on the avatar profile (resolving `r2://` and
 * signed storage URLs on demand and gracefully skipping missing/corrupt local
 * or stale remote URIs). Returns null when no candidate can be cropped.
 */
export async function resolveUserHeadshot(
  avatar: AvatarProfile | null,
): Promise<UserHeadshot | null> {
  if (!avatar) return null;
  const candidates = pickSourceCandidates(avatar);
  if (candidates.length === 0) return null;

  const key = headshotCacheKeyFor(avatar);
  const cache = await readCache();
  const cached = cache[key];
  if (cached?.localUri) {
    // Local crop file vanished (cache clears/OS cleanup) — regenerate.
    let stillThere = true;
    try {
      if (cached.localUri.startsWith('file://') && Platform.OS !== 'web') {
        const probe = await fetch(cached.localUri, { method: 'HEAD' });
        stillThere = probe.ok;
      }
    } catch {
      stillThere = false;
    }
    if (stillThere) {
      return {
        localUri: cached.localUri,
        remoteUri: cached.remoteUri ?? null,
        sourceUri: candidates[0],
        avatarId: avatar.avatarId,
      };
    }
    delete cache[key];
    await writeCache(cache);
  }

  const safeAvatarId =
    avatar.avatarId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64) || 'avatar';

  for (let idx = 0; idx < candidates.length; idx++) {
    const candidate = candidates[idx];
    let localInputUri = candidate;

    if (!candidate.startsWith('file://')) {
      // expo-image-manipulator (v14 context API) reads LOCAL files only —
      // resolve canonical r2:// / Supabase storage URIs to fresh signed HTTPS
      // URLs and download to a local cache file before cropping.
      try {
        const downloadableUri = await resolveApproach2StorageUri(candidate);
        if (!downloadableUri || /^r2:\/\//i.test(downloadableUri)) {
          console.warn(
            '[hairHeadshot] unresolved r2:// source URI; trying next candidate',
          );
          continue;
        }
        const { File, Paths } = require('expo-file-system');
        const localTarget = new File(
          Paths.cache,
          `hair_headshot_src_${safeAvatarId}_${idx}.jpg`,
        );
        if (localTarget.exists) {
          try {
            localTarget.delete();
          } catch {
            // overwrite below
          }
        }
        const dl = await File.downloadFileAsync(downloadableUri, localTarget, {
          idempotent: true,
        });
        localInputUri = dl.uri;
      } catch (err) {
        console.warn('[hairHeadshot] remote source download failed:', err);
        continue;
      }
    }

    try {
      // Crop: the top HEADSHOT_CROP_FRACTION band, horizontally centered.
      // Source dimensions come from the manipulator itself (single resize
      // first — cropping against a normalized width keeps geometry stable
      // across arbitrary capture resolutions).
      const normalized = await manipulateAsync(
        localInputUri,
        [{ resize: { width: HEADSHOT_TARGET_WIDTH } }],
        { compress: 0.9, format: SaveFormat.JPEG },
      );
      const cropHeight = Math.max(
        1,
        Math.round(normalized.height * HEADSHOT_CROP_FRACTION),
      );
      const cropWidth = Math.min(normalized.width, HEADSHOT_TARGET_WIDTH);
      const cropX = Math.max(0, Math.round((normalized.width - cropWidth) / 2));
      const cropped = await manipulateAsync(
        normalized.uri,
        [
          {
            crop: {
              originX: cropX,
              originY: 0,
              width: cropWidth,
              height: cropHeight,
            },
          },
        ],
        {
          compress: 0.85,
          format: SaveFormat.JPEG,
        },
      );
      const headshot: UserHeadshot = {
        localUri: cropped.uri,
        remoteUri: cached?.remoteUri ?? null,
        sourceUri: candidates[0],
        avatarId: avatar.avatarId,
      };
      cache[key] = { localUri: cropped.uri, remoteUri: headshot.remoteUri };
      await writeCache(cache);
      return headshot;
    } catch (err) {
      console.warn(
        '[hairHeadshot] headshot crop failed for candidate (trying fallback):',
        String((err as Error)?.message ?? err),
      );
    }
  }

  return null;
}

/**
 * Resolve the user's headshot crop, and if the in-memory/cached avatar fails
 * (e.g. stale AsyncStorage object key after a backend photo repair or purged
 * iOS Caches file), self-heal once by re-hydrating the signed-in account's
 * authoritative subject row from Supabase `approach2_subjects`.
 */
export async function resolveUserHeadshotWithRemoteFallback(
  avatar: AvatarProfile | null,
  authUid?: string | null,
): Promise<{ headshot: UserHeadshot | null; avatar: AvatarProfile | null }> {
  const direct = await resolveUserHeadshot(avatar);
  if (direct) {
    return { headshot: direct, avatar };
  }

  const cleanUid = typeof authUid === 'string' ? authUid.trim() : '';
  if (!cleanUid) {
    return { headshot: null, avatar };
  }

  try {
    const remote = await loadAccountWardrobeFromSupabase(cleanUid);
    if (remote.avatar) {
      const recovered = await resolveUserHeadshot(remote.avatar);
      if (recovered) {
        return { headshot: recovered, avatar: remote.avatar };
      }
    }
  } catch (err) {
    console.warn(
      '[hairHeadshot] remote avatar fallback failed:',
      String((err as Error)?.message ?? err),
    );
  }

  return { headshot: null, avatar };
}

async function readLocalHeadshotBytes(
  localUri: string,
): Promise<ArrayBuffer | Uint8Array> {
  try {
    const resp = await fetch(localUri);
    if (resp && resp.ok && typeof resp.arrayBuffer === 'function') {
      const buf = await resp.arrayBuffer();
      if (buf && buf.byteLength > 0) return buf;
    }
  } catch {
    // Fall through to native Expo FileSystem read below.
  }

  try {
    const { File } = require('expo-file-system');
    if (typeof File === 'function') {
      const f = new File(localUri);
      if (typeof f.bytes === 'function') {
        const bytes: Uint8Array = await f.bytes();
        if (bytes && bytes.byteLength > 0) return bytes;
      }
    }
  } catch {
    // Re-throw below
  }

  throw new Error(`Unable to read local headshot bytes from ${localUri}`);
}

/**
 * Upload the crop (once per user+source) and return its worker-readable URI.
 * Called before enqueueing `head_render` jobs. When a cached `remoteUri` points
 * to a managed R2/Supabase artifact key, verifies via `r2-signed-url`
 * (`checkExists: true`, cached once per session) that the remote object still
 * exists — if it was purged or GC'd, clears the stale cache entry and
 * re-uploads `localUri` so workers never receive a 404 `base_head_plate_uri`.
 */
export async function uploadUserHeadshot(
  userRef: string,
  headshot: UserHeadshot,
): Promise<string | null> {
  if (!isAuthenticatedHairRef(userRef)) {
    console.warn(
      '[hairHeadshot] blocked headshot upload for non-auth user_ref:',
      userRef || '(empty)',
    );
    return null;
  }

  if (headshot.remoteUri) {
    const remoteKey = safeExtractR2Key(headshot.remoteUri);
    if (!remoteKey) {
      // Non-R2 external URL (e.g. CDN or test fixture): keep as-is.
      return headshot.remoteUri;
    }
    if (verifiedRemoteHeadshotKeys.has(remoteKey)) {
      return safeCanonicalR2Uri(remoteKey);
    }
    if (typeof requestR2SignedUrl === 'function') {
      const probe = await requestR2SignedUrl({
        key: remoteKey,
        method: 'GET',
        checkExists: true,
      });
      if (probe.status === 'ok') {
        verifiedRemoteHeadshotKeys.add(remoteKey);
        return safeCanonicalR2Uri(remoteKey);
      }
      if (probe.status === 'unavailable') {
        // Offline / mocked environment without functions client: preserve cached URI.
        return headshot.remoteUri;
      }
      if (probe.status === 'not_found') {
        console.warn(
          '[hairHeadshot] cached remote headshot missing in R2 (purged/GC); re-uploading:',
          remoteKey,
        );
        await clearRemoteHeadshotUri(headshotAvatarRef(headshot));
      } else {
        console.warn(
          '[hairHeadshot] cached remote headshot verify failed; attempting re-upload:',
          remoteKey,
          probe.status,
        );
      }
    } else {
      return headshot.remoteUri;
    }
  }

  try {
    const clean = userRef.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64);
    // Auth-scoped captures prefix (matches authenticated SELECT RLS
    // `captures/auth_<uid>/%`).
    const path = `captures/${clean}/hair_headshot_${headshot.avatarId}.jpg`;
    const bytes = await readLocalHeadshotBytes(headshot.localUri);

    // 1. Primary path: presigned PUT to private R2 bucket `ai-wardrobe`
    const r2Up = await uploadBytesToR2({
      key: path,
      bytes,
      contentType: 'image/jpeg',
    });
    if (r2Up.ok) {
      verifiedRemoteHeadshotKeys.add(r2Up.key || path);
      await mergeRemoteHeadshotUri(headshotAvatarRef(headshot), r2Up.canonicalUri);
      return r2Up.canonicalUri;
    }

    // 2. Temporary transition fallback: Supabase Storage upload
    const { error } = await supabase.storage
      .from('approach2-artifacts')
      .upload(path, bytes, { contentType: 'image/jpeg', upsert: true });
    if (error) {
      console.warn('[hairHeadshot] upload failed:', error.message);
      return null;
    }
    const { data } = supabase.storage
      .from('approach2-artifacts')
      .getPublicUrl(path);
    if (data?.publicUrl) {
      await mergeRemoteHeadshotUri(headshotAvatarRef(headshot), data.publicUrl);
      return data.publicUrl;
    }
    return null;
  } catch (err) {
    console.warn(
      '[hairHeadshot] upload threw:',
      String((err as Error)?.message ?? err),
    );
    return null;
  }
}

/** Internal: the upload merge needs the avatar identity; UserHeadshot
 * carries what the cache key needs via sourceUri + avatarId, so we
 * reconstruct a minimal AvatarProfile ref. */
function headshotAvatarRef(headshot: UserHeadshot): AvatarProfile {
  return {
    avatarId: headshot.avatarId,
    subjectId: '',
    frontImageUrl: headshot.sourceUri,
    avatarUri: headshot.sourceUri,
    pxPerCm: 0,
    createdAt: '',
  } as AvatarProfile;
}

/** Copy shown when the deck base cannot be the user's photo. */
export const HAIR_HEADSHOT_UPLOAD_HINT =
  'Upload your body photo to see styles on you';
