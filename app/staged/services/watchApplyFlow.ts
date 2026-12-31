/**
 * Watch apply flow (Watches v1) — mirrors `app/staged/services/hairApplyFlow.ts`.
 *
 * Single-tap orchestration:
 *   1. Ensure the target avatar pose (default `wrist_show`) exists: check
 *      `GET /v2/avatar/{avatar_id}/poses`; if missing, lazily enqueue ONE
 *      `avatar_pose` job via `POST /v2/avatar/{avatar_id}/poses/wrist_show`
 *      and poll to completion.
 *   2. Ensure the watch plate PNG exists via `ensureWatchPlateSegmented`.
 *   3. Check cache (`user_watch_assets` row / direct R2 existence probe).
 *   4. Enqueue ONE `watch_render` job with seam-fail fallback.
 *
 * OUTFIT INVARIANT: never calls `runOutfitRenderStage` and never invalidates
 * existing outfit renders.
 */

import { supabase } from '../../../lib/supabase';
import {
  buildCanonicalR2Uri,
  requestR2SignedUrl,
} from '../../../lib/approach2/r2Storage';
import type { AvatarProfile, PoseId } from '../types';
import { isAuthenticatedHairRef, resolveHairUserId } from './hairPreferences';
import {
  fetchAvatarPoses,
  pollEngineOrSupabaseJob,
  requestAvatarPose,
} from './stagedPipeline';
import {
  AUTH_REQUIRED_FOR_WATCH_RENDER,
  renderWatchWithSeamFallback,
  WATCH_RENDER_JOB_TYPE,
  type WatchRenderResult,
  type WatchWristSide,
} from './watchJobs';
import { ensureWatchPlateSegmented } from './watchSegmentation';

const POSE_WAIT_TIMEOUT_MS = 480_000;

export interface WatchApplyParams {
  avatar: AvatarProfile | null;
  watchId: string;
  sourceImageUri: string;
  poseId?: PoseId | string;
  wrist?: WatchWristSide;
  watchStyleId?: string;
  caseMm?: number;
  subjectId?: string | null;
  userRef?: string | null;
  onStage?: (stage: string) => void;
}

export interface WatchApplyResult extends WatchRenderResult {
  cacheHit: boolean;
}

function sanitizeSegment(raw: string, maxLen = 64): string {
  return raw.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, maxLen);
}

export function watchRenderStorageKey(
  userRef: string,
  watchId: string,
  poseId: string,
  wrist: WatchWristSide,
): string {
  const safeUser = sanitizeSegment(userRef, 64);
  const safeWatch = sanitizeSegment(watchId, 60);
  const safePose = sanitizeSegment(poseId, 40);
  return `watch_assets/${safeUser}/${safeWatch}@${safePose}_${wrist}.png`;
}

export function watchLayerStorageKey(
  userRef: string,
  watchId: string,
  poseId: string,
  wrist: WatchWristSide,
): string {
  const safeUser = sanitizeSegment(userRef, 64);
  const safeWatch = sanitizeSegment(watchId, 60);
  const safePose = sanitizeSegment(poseId, 40);
  return `watch_assets/${safeUser}/${safeWatch}@${safePose}_${wrist}_layer.png`;
}

function canonicalR2Uri(key: string): string {
  if (typeof buildCanonicalR2Uri === 'function') {
    return buildCanonicalR2Uri(key);
  }
  return `r2://ai-wardrobe/${key.replace(/^\/+/, '')}`;
}

/**
 * Ensure the requested posed avatar exists (default `wrist_show`).
 * Uses `fetchAvatarPoses` + on-demand `requestAvatarPose` so `wrist_show` stays
 * lazy and never inflates onboarding P1 fan-out.
 */
export async function ensureWatchAvatarPose(
  avatar: AvatarProfile,
  poseId: PoseId | string = 'wrist_show',
  onStage?: (stage: string) => void,
): Promise<string> {
  const targetPose = String(poseId || 'wrist_show').trim() || 'wrist_show';
  if (targetPose === 'neutral_standing') {
    return avatar.avatarUri || avatar.frontImageUrl;
  }

  const existingPoses = await fetchAvatarPoses(avatar.avatarId);
  const matched = existingPoses.find((p) => p.poseId === targetPose);
  if (matched?.status === 'complete' && matched.imageUri) {
    return matched.imageUri;
  }

  onStage?.('generating_pose');
  const enq = await requestAvatarPose(avatar.avatarId, targetPose);
  if (enq?.status === 'complete' && enq.imageUri) {
    return enq.imageUri;
  }
  const jobId = enq?.jobId || matched?.jobId || null;
  if (!jobId) {
    throw new Error('WATCH_POSE_ENQUEUE_FAILED');
  }

  const done = await pollEngineOrSupabaseJob(
    jobId,
    POSE_WAIT_TIMEOUT_MS,
    { onProgress: (stage: string) => onStage?.(stage) },
    { pollIntervalMs: 10_000 },
  );
  if (done.status === 'failed') {
    throw new Error(done.error || 'WATCH_POSE_GENERATION_FAILED');
  }

  const resObj = (done.result || {}) as Record<string, unknown>;
  const poseUri =
    (typeof done.render_uri === 'string' && done.render_uri) ||
    (typeof resObj.pose_uri === 'string' && resObj.pose_uri) ||
    null;
  if (!poseUri) {
    throw new Error('WATCH_POSE_INCOMPLETE');
  }
  return poseUri;
}

async function loadCachedWatchRender(
  userRef: string,
  watchId: string,
  poseId: string,
  wrist: WatchWristSide,
): Promise<{ watchRenderUri: string; watchLayerUri: string | null; watchPlateUri: string } | null> {
  // 1. Check additive `user_watch_assets` metadata table (auth RLS scoped).
  try {
    const res = await supabase
      .from('user_watch_assets')
      .select('watch_render_uri, watch_layer_uri, watch_plate_uri')
      .eq('user_ref', userRef)
      .eq('watch_id', watchId)
      .eq('pose_id', poseId)
      .eq('wrist', wrist)
      .maybeSingle();
    const row = res.data as {
      watch_render_uri?: string | null;
      watch_layer_uri?: string | null;
      watch_plate_uri?: string | null;
    } | null;
    if (!res.error && row?.watch_render_uri) {
      return {
        watchRenderUri: row.watch_render_uri,
        watchLayerUri: row.watch_layer_uri ?? null,
        watchPlateUri: row.watch_plate_uri ?? '',
      };
    }
  } catch {
    // Fall through to direct R2 existence probe
  }

  // 2. Direct R2 existence probe fallback.
  if (typeof requestR2SignedUrl === 'function') {
    try {
      const renderKey = watchRenderStorageKey(userRef, watchId, poseId, wrist);
      const probe = await requestR2SignedUrl({
        key: renderKey,
        method: 'GET',
        checkExists: true,
      });
      if (probe.status === 'ok') {
        const layerKey = watchLayerStorageKey(userRef, watchId, poseId, wrist);
        let layerUri: string | null = null;
        try {
          const layerProbe = await requestR2SignedUrl({
            key: layerKey,
            method: 'GET',
            checkExists: true,
          });
          if (layerProbe.status === 'ok') {
            layerUri = canonicalR2Uri(layerKey);
          }
        } catch {
          // Optional layer
        }
        return {
          watchRenderUri: canonicalR2Uri(renderKey),
          watchLayerUri: layerUri,
          watchPlateUri: canonicalR2Uri(
            `watch_assets/${sanitizeSegment(userRef)}/${sanitizeSegment(watchId, 60)}/plate.png`,
          ),
        };
      }
    } catch {
      // Offline / unreachable
    }
  }

  return null;
}

/**
 * Single-tap Apply flow for Watches v1.
 * Never triggers `outfit_render` or invalidates outfit renders.
 */
export async function applyWatchWithRender(
  params: WatchApplyParams,
): Promise<WatchApplyResult> {
  const { avatar, watchId, sourceImageUri, onStage } = params;
  if (!avatar) throw new Error('NO_AVATAR');

  const userRef = params.userRef?.trim() || (await resolveHairUserId(params.subjectId));
  if (!isAuthenticatedHairRef(userRef)) {
    throw new Error(AUTH_REQUIRED_FOR_WATCH_RENDER);
  }

  const poseId = String(params.poseId || 'wrist_show').trim() || 'wrist_show';
  const wrist: WatchWristSide = params.wrist === 'right' ? 'right' : 'left';

  // 1. Instant cache check
  const cached = await loadCachedWatchRender(userRef, watchId, poseId, wrist);
  if (cached) {
    return {
      watchRenderUri: cached.watchRenderUri,
      watchLayerUri: cached.watchLayerUri,
      watchPlateUri: cached.watchPlateUri,
      poseId,
      wrist,
      seamPassed: true,
      retriedOnce: false,
      cacheHit: true,
    };
  }

  // 2. Ensure posed avatar (`wrist_show` by default) + plated watch PNG exist
  const [baseAvatarUri, plate] = await Promise.all([
    ensureWatchAvatarPose(avatar, poseId, onStage),
    ensureWatchPlateSegmented(
      {
        avatar,
        userRef,
        watchId,
        sourceImageUri,
        watchStyleId: params.watchStyleId,
        caseMm: params.caseMm,
      },
      onStage,
    ),
  ]);

  // 3. Enqueue ONE watch_render job (with single seam retry fallback)
  const result = await renderWatchWithSeamFallback(
    {
      userRef,
      avatarId: avatar.avatarId,
      subjectId: avatar.subjectId,
      watchId,
      watchPlateUri: plate.watchPlateUri,
      baseAvatarUri,
      poseId,
      wrist,
      watchStyleId: params.watchStyleId,
      caseMm: params.caseMm,
    },
    onStage,
  );

  // 4. Best-effort metadata upsert in `user_watch_assets` (never fatal)
  try {
    const authUid = userRef.startsWith('auth_') ? userRef.slice('auth_'.length) : null;
    if (authUid) {
      await supabase.from('user_watch_assets').upsert(
        {
          user_id: authUid,
          user_ref: userRef,
          watch_id: watchId,
          avatar_id: avatar.avatarId,
          pose_id: poseId,
          wrist,
          watch_style_id: params.watchStyleId || 'custom_upload',
          case_mm: params.caseMm ?? 40.0,
          source_image_uri: sourceImageUri,
          watch_plate_uri: result.watchPlateUri,
          watch_render_uri: result.watchRenderUri,
          watch_layer_uri: result.watchLayerUri,
          cache_marker_key: `watch_${userRef}_${watchId}_${poseId}_${wrist}`.slice(0, 80),
          updated_at: new Date().toISOString(),
        },
        { onConflict: 'user_ref,watch_id,pose_id,wrist' },
      );
    }
  } catch (err) {
    console.warn('[watchApplyFlow] user_watch_assets upsert failed (non-fatal):', err);
  }

  return { ...result, cacheHit: false };
}

export { WATCH_RENDER_JOB_TYPE };
