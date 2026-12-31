/**
 * Watch plate segmentation — converts a raw user watch photo into a canonical
 * transparent RGBA plate (`watch_assets/auth_<uid>/<watch_id>/plate.png`).
 *
 * Mirrors `app/staged/services/hairSegmentation.ts`:
 *   - Uploads raw watch photo to `captures/auth_<uid>/watch_raw_<watch_id>.jpg`
 *   - Enqueues `watch_plate_segmentation` via `POST /v2/avatar/{id}/watches/plate`
 *     with Supabase `approach2_jobs` direct-enqueue fallback
 *   - Polls via `pollEngineOrSupabaseJob`
 *   - Probes existing plated watch PNG directly in R2 (`checkExists: true`)
 *
 * OUTFIT INVARIANT: never calls `runOutfitRenderStage` or modifies outfits/garments.
 */

import { supabase } from '../../../lib/supabase';
import { enqueueJob } from '../../../lib/approach2/queue';
import {
  buildCanonicalR2Uri,
  requestR2SignedUrl,
  uploadBytesToR2,
} from '../../../lib/approach2/r2Storage';
import { ENGINE_BASE_URL, pollEngineOrSupabaseJob } from './stagedPipeline';
import { withEnginePostTimeout } from './hairJobs';
import { isAuthenticatedHairRef } from './hairPreferences';
import type { AvatarProfile } from '../types';

export const WATCH_SEGMENT_JOB_TYPE = 'watch_plate_segmentation';
export const AUTH_REQUIRED_FOR_WATCH_SEGMENTATION =
  'AUTH_REQUIRED_FOR_WATCH_SEGMENTATION';

const WATCH_SEGMENT_TIMEOUT_MS = 480_000;

export interface WatchPlateAsset {
  watchId: string;
  watchPlateUri: string;
  widthPx?: number;
  heightPx?: number;
  fgCoverage?: number;
  dialAspectRatio?: number;
  method?: string;
}

function sanitizeRef(raw: string, maxLen = 64): string {
  return raw.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, maxLen);
}

export function isAuthenticatedWatchRef(
  userRef: string | null | undefined,
): boolean {
  return isAuthenticatedHairRef(userRef);
}

function canonicalR2Uri(key: string): string {
  if (typeof buildCanonicalR2Uri === 'function') {
    return buildCanonicalR2Uri(key);
  }
  return `r2://ai-wardrobe/${key.replace(/^\/+/, '')}`;
}

export function watchRawCaptureKey(userRef: string, watchId: string): string {
  return `captures/${sanitizeRef(userRef)}/watch_raw_${sanitizeRef(watchId, 60)}.jpg`;
}

export function watchPlateStorageKey(userRef: string, watchId: string): string {
  return `watch_assets/${sanitizeRef(userRef)}/${sanitizeRef(watchId, 60)}/plate.png`;
}

async function readLocalWatchPhotoBytes(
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

  throw new Error(`Unable to read local watch photo bytes from ${localUri}`);
}

/**
 * Upload raw watch photo to `captures/auth_<uid>/watch_raw_<watch_id>.jpg`
 * (R2 presigned PUT primary, Supabase Storage transition fallback).
 */
export async function uploadRawWatchPhoto(
  userRef: string,
  watchId: string,
  localOrRemoteUri: string,
): Promise<string> {
  if (!isAuthenticatedWatchRef(userRef)) {
    throw new Error(AUTH_REQUIRED_FOR_WATCH_SEGMENTATION);
  }
  const trimmed = localOrRemoteUri.trim();
  if (!trimmed) {
    throw new Error('WATCH_SEGMENT_MISSING_SOURCE_IMAGE');
  }
  if (/^(https?:|r2:)\/\//i.test(trimmed)) {
    return trimmed;
  }

  const key = watchRawCaptureKey(userRef, watchId);
  const bytes = await readLocalWatchPhotoBytes(trimmed);

  const r2Up = await uploadBytesToR2({
    key,
    bytes,
    contentType: 'image/jpeg',
  });
  if (r2Up.ok) {
    return r2Up.canonicalUri;
  }

  const { error } = await supabase.storage
    .from('approach2-artifacts')
    .upload(key, bytes, { contentType: 'image/jpeg', upsert: true });
  if (error) {
    throw new Error(`WATCH_RAW_UPLOAD_FAILED: ${error.message}`);
  }
  const { data } = supabase.storage
    .from('approach2-artifacts')
    .getPublicUrl(key);
  if (!data?.publicUrl) {
    throw new Error('WATCH_RAW_UPLOAD_FAILED');
  }
  return data.publicUrl;
}

/**
 * Probe whether a segmented watch plate already exists in R2 for `(userRef, watchId)`.
 */
export async function probeExistingWatchPlate(
  userRef: string,
  watchId: string,
): Promise<WatchPlateAsset | null> {
  if (!isAuthenticatedWatchRef(userRef) || !watchId.trim()) {
    return null;
  }

  const plateKey = watchPlateStorageKey(userRef, watchId);
  if (typeof requestR2SignedUrl === 'function') {
    try {
      const probe = await requestR2SignedUrl({
        key: plateKey,
        method: 'GET',
        checkExists: true,
      });
      if (probe.status === 'ok') {
        return {
          watchId,
          watchPlateUri: canonicalR2Uri(plateKey),
          method: 'r2_probe_hit',
        };
      }
    } catch {
      // Offline / unreachable
    }
  }

  return null;
}

export interface QueueWatchPlateParams {
  avatar: AvatarProfile;
  userRef: string;
  watchId: string;
  sourceImageUri: string;
  watchStyleId?: string;
  caseMm?: number;
}

/**
 * Queue watch plate segmentation idempotently (engine POST → Supabase direct enqueue fallback).
 */
export async function queueWatchPlateSegmentation(
  params: QueueWatchPlateParams,
): Promise<{ alreadySegmented: boolean; jobId: string | null; watchPlateUri: string | null }> {
  const { avatar, userRef, watchId } = params;
  if (!isAuthenticatedWatchRef(userRef)) {
    throw new Error(AUTH_REQUIRED_FOR_WATCH_SEGMENTATION);
  }

  const existing = await probeExistingWatchPlate(userRef, watchId);
  if (existing?.watchPlateUri) {
    return {
      alreadySegmented: true,
      jobId: null,
      watchPlateUri: existing.watchPlateUri,
    };
  }

  const remoteSourceUri = await uploadRawWatchPhoto(
    userRef,
    watchId,
    params.sourceImageUri,
  );
  const cleanRef = sanitizeRef(userRef);
  const cleanWatch = sanitizeRef(watchId, 60);
  const plateKey = watchPlateStorageKey(cleanRef, cleanWatch);

  const payload = {
    user_ref: cleanRef,
    avatar_id: avatar.avatarId,
    ...(avatar.subjectId ? { subject_id: avatar.subjectId } : {}),
    watch_id: watchId,
    source_image_uri: remoteSourceUri,
    watch_style_id: params.watchStyleId || 'custom_upload',
    case_mm: params.caseMm ?? 40.0,
    outputs: {
      watch_plate_uri: plateKey,
    },
  };

  let jobId: string | null = null;
  try {
    const res = await fetch(
      `${ENGINE_BASE_URL}/v2/avatar/${encodeURIComponent(avatar.avatarId)}/watches/plate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: withEnginePostTimeout(),
      },
    );
    if (res.ok) {
      const data = (await res.json()) as Record<string, unknown>;
      if (typeof data.job_id === 'string' && data.job_id.trim()) {
        jobId = data.job_id.trim();
      }
    }
  } catch {
    // Fall through to Supabase direct enqueue
  }
  if (!jobId) {
    jobId = await enqueueJob(WATCH_SEGMENT_JOB_TYPE, payload);
  }
  return { alreadySegmented: false, jobId, watchPlateUri: null };
}

export function extractWatchPlateFromResult(
  watchId: string,
  resObj: Record<string, unknown>,
  fallbackRenderUri?: string | null,
): WatchPlateAsset | null {
  const plateRaw = (resObj.watch_plate ?? resObj) as Record<string, unknown>;
  const uri =
    (typeof plateRaw.watch_plate_uri === 'string' && plateRaw.watch_plate_uri) ||
    (typeof resObj.watch_plate_uri === 'string' && resObj.watch_plate_uri) ||
    (typeof fallbackRenderUri === 'string' && fallbackRenderUri) ||
    null;
  if (!uri) return null;
  return {
    watchId,
    watchPlateUri: uri,
    widthPx: typeof plateRaw.width_px === 'number' ? plateRaw.width_px : undefined,
    heightPx: typeof plateRaw.height_px === 'number' ? plateRaw.height_px : undefined,
    fgCoverage: typeof plateRaw.fg_coverage === 'number' ? plateRaw.fg_coverage : undefined,
    dialAspectRatio:
      typeof plateRaw.dial_aspect_ratio === 'number'
        ? plateRaw.dial_aspect_ratio
        : undefined,
    method: typeof plateRaw.method === 'string' ? plateRaw.method : undefined,
  };
}

/**
 * Ensure a watch photo has a plated transparent RGBA PNG (probe → queue → poll).
 */
export async function ensureWatchPlateSegmented(
  params: QueueWatchPlateParams,
  onStage?: (stage: string) => void,
): Promise<WatchPlateAsset> {
  const existing = await probeExistingWatchPlate(params.userRef, params.watchId);
  if (existing?.watchPlateUri) {
    return existing;
  }

  const queued = await queueWatchPlateSegmentation(params);
  if (queued.alreadySegmented && queued.watchPlateUri) {
    return { watchId: params.watchId, watchPlateUri: queued.watchPlateUri };
  }
  if (!queued.jobId) {
    throw new Error('WATCH_SEGMENT_ENQUEUE_FAILED');
  }

  onStage?.('cutout');
  const done = await pollEngineOrSupabaseJob(
    queued.jobId,
    WATCH_SEGMENT_TIMEOUT_MS,
    { onProgress: (stage: string) => onStage?.(stage) },
    { pollIntervalMs: 10_000 },
  );
  if (done.status === 'failed') {
    throw new Error(done.error || 'WATCH_SEGMENTATION_FAILED');
  }

  const resObj = (done.result || {}) as Record<string, unknown>;
  const extracted = extractWatchPlateFromResult(
    params.watchId,
    resObj,
    done.render_uri ?? null,
  );
  if (!extracted) {
    throw new Error('WATCH_SEGMENTATION_INCOMPLETE');
  }
  return extracted;
}
