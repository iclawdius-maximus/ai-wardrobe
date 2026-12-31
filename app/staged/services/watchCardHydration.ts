/**
 * Watch card hydration (Watches v1) — mirrors `app/staged/services/hairCardHydration.ts`.
 *
 * - Completed-only AsyncStorage cache (`@ai_wardrobe_watch_card_cache_v1`)
 * - R2 presigned GET hydration (`watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>.png`)
 * - `reconcileQueuedWatchCard` with `STALE_QUEUED_CARD_MS = 2h` so stale
 *   `queued:<jobId>` markers revert cleanly.
 *
 * OUTFIT INVARIANT: only `watch_render` jobs are tracked here — never `outfit_render`.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';
import {
  R2_DEFAULT_TTL_SECONDS,
  requestR2SignedUrl,
} from '../../../lib/approach2/r2Storage';
import { resolveApproach2StorageUri } from '../../../lib/approach2/storageUrls';
import { isAuthenticatedHairRef } from './hairPreferences';
import {
  watchLayerStorageKey,
  watchRenderStorageKey,
} from './watchApplyFlow';
import {
  enqueueWatchRenderJob,
  WATCH_RENDER_JOB_TYPE,
  type WatchWristSide,
} from './watchJobs';
import type { AvatarProfile } from '../types';

export type WatchCardStatus = 'pending' | 'completed' | 'failed';

export interface WatchCardRender {
  status: WatchCardStatus;
  imageUri: string | null;
  layerUri?: string | null;
  error: string | null;
  expiresAt?: number;
  queuedAt?: number;
}

export const STALE_QUEUED_CARD_MS = 2 * 60 * 60 * 1000;

const CACHE_KEY = '@ai_wardrobe_watch_card_cache_v1';
const inflight = new Set<string>();
const cardCache = new Map<string, WatchCardRender>();
const sessionResetListeners = new Set<() => void>();
let cacheLoaded = false;
let cacheLoadPromise: Promise<void> | null = null;

export function registerWatchSessionResetListener(listener: () => void): void {
  sessionResetListeners.add(listener);
}

export function watchCardCacheMarker(
  userRef: string,
  watchId: string,
  poseId: string,
  wrist: WatchWristSide,
): string {
  return `watch_${userRef}_${watchId}_${poseId}_${wrist}`.slice(0, 80);
}

function scopedCardKey(
  userRef: string,
  watchId: string,
  poseId: string,
  wrist: WatchWristSide,
): string {
  return `${userRef}|${watchId}@${poseId}_${wrist}`;
}

function isFreshCompleted(entry: WatchCardRender | undefined): boolean {
  if (!entry || entry.status !== 'completed' || !entry.imageUri) return false;
  if (typeof entry.expiresAt === 'number' && Date.now() >= entry.expiresAt) {
    return false;
  }
  return true;
}

export function extractQueuedWatchJobId(
  entry: WatchCardRender | undefined,
): string | null {
  if (!entry || entry.status !== 'pending' || typeof entry.error !== 'string') {
    return null;
  }
  if (!entry.error.startsWith('queued:')) return null;
  const id = entry.error.slice('queued:'.length).trim();
  return id || null;
}

export function isQueuedWatchCardStale(
  entry: WatchCardRender | undefined,
  nowMs: number = Date.now(),
  maxAgeMs: number = STALE_QUEUED_CARD_MS,
): boolean {
  if (!extractQueuedWatchJobId(entry)) return false;
  if (typeof entry?.queuedAt !== 'number' || !Number.isFinite(entry.queuedAt)) {
    return false;
  }
  return nowMs - entry.queuedAt >= maxAgeMs;
}

export function peekWatchCardRender(
  userRef: string,
  watchId: string,
  poseId = 'wrist_show',
  wrist: WatchWristSide = 'left',
): WatchCardRender {
  if (!isAuthenticatedHairRef(userRef)) {
    return { status: 'pending', imageUri: null, error: null };
  }
  const entry = cardCache.get(scopedCardKey(userRef, watchId, poseId, wrist));
  return entry ?? { status: 'pending', imageUri: null, error: null };
}

async function loadDiskCache(): Promise<void> {
  if (cacheLoaded) return;
  if (!cacheLoadPromise) {
    cacheLoadPromise = (async () => {
      try {
        const raw = await AsyncStorage.getItem(CACHE_KEY);
        if (!raw) return;
        const parsed = JSON.parse(raw) as Record<string, WatchCardRender>;
        for (const [k, v] of Object.entries(parsed)) {
          if (
            v &&
            v.status === 'completed' &&
            typeof v.imageUri === 'string' &&
            (typeof v.expiresAt !== 'number' || Date.now() < v.expiresAt)
          ) {
            cardCache.set(k, v);
          }
        }
      } catch {
        // best-effort cache
      } finally {
        cacheLoaded = true;
      }
    })();
  }
  await cacheLoadPromise;
}

async function persistDiskCache(): Promise<void> {
  try {
    const obj: Record<string, WatchCardRender> = {};
    for (const [k, v] of cardCache.entries()) {
      if (v && v.status === 'completed' && v.imageUri) {
        obj[k] = v;
      }
    }
    await AsyncStorage.setItem(CACHE_KEY, JSON.stringify(obj));
  } catch {
    // best-effort cache
  }
}

export async function clearWatchCardCache(): Promise<void> {
  cardCache.clear();
  inflight.clear();
  cacheLoaded = false;
  cacheLoadPromise = null;
  for (const listener of sessionResetListeners) {
    try {
      listener();
    } catch {
      // best-effort
    }
  }
  try {
    await AsyncStorage.removeItem?.(CACHE_KEY);
  } catch {
    // best-effort
  }
}

export function resetWatchCardSessionState(): void {
  cardCache.clear();
  inflight.clear();
  cacheLoaded = false;
  cacheLoadPromise = null;
  for (const listener of sessionResetListeners) {
    try {
      listener();
    } catch {
      // best-effort
    }
  }
}

/**
 * Reconcile an in-memory `queued:<jobId>` watch card against local age (2h)
 * and the `approach2_jobs` row. Clears stale/failed queued markers cleanly.
 */
export async function reconcileQueuedWatchCard(
  userRef: string,
  watchId: string,
  poseId = 'wrist_show',
  wrist: WatchWristSide = 'left',
  opts: { maxAgeMs?: number; nowMs?: number } = {},
): Promise<boolean> {
  if (!isAuthenticatedHairRef(userRef)) return false;
  await loadDiskCache();
  const key = scopedCardKey(userRef, watchId, poseId, wrist);
  const current = cardCache.get(key);
  const jobId = extractQueuedWatchJobId(current);
  if (!jobId) return false;

  const nowMs = opts.nowMs ?? Date.now();
  const maxAgeMs = opts.maxAgeMs ?? STALE_QUEUED_CARD_MS;

  if (isQueuedWatchCardStale(current, nowMs, maxAgeMs)) {
    cardCache.delete(key);
    return true;
  }

  try {
    const res = await supabase
      .from('approach2_jobs')
      .select('status, error, updated_at, created_at')
      .eq('id', jobId)
      .maybeSingle();
    const row = res.data as {
      status?: string | null;
      updated_at?: string | null;
      created_at?: string | null;
    } | null;
    if (!res.error && row) {
      const status = String(row.status ?? '').trim().toLowerCase();
      if (status === 'failed' || status === 'cancelled') {
        cardCache.delete(key);
        return true;
      }
      if (status === 'pending') {
        const rawTs = row.updated_at || row.created_at;
        const parsedMs = rawTs ? Date.parse(rawTs) : Number.NaN;
        if (Number.isFinite(parsedMs) && nowMs - parsedMs >= maxAgeMs) {
          cardCache.delete(key);
          return true;
        }
      }
    }
  } catch {
    // Offline: keep queued state unless locally stale
  }
  return false;
}

/**
 * Read-only watch card snapshot: memory/disk cache → `user_watch_assets` row →
 * direct R2 presigned GET probe (`watch_assets/auth_<uid>/<watch_id>@<pose_id>_<wrist>.png`).
 */
export async function getWatchCardRender(
  userRef: string,
  watchId: string,
  poseId = 'wrist_show',
  wrist: WatchWristSide = 'left',
  opts: { skipTableLookup?: boolean } = {},
): Promise<WatchCardRender> {
  if (!isAuthenticatedHairRef(userRef)) {
    return { status: 'pending', imageUri: null, error: null };
  }
  await loadDiskCache();
  const key = scopedCardKey(userRef, watchId, poseId, wrist);
  const cached = cardCache.get(key);
  if (cached && isFreshCompleted(cached)) return cached;

  if (!opts.skipTableLookup) {
    try {
      const res = await supabase
        .from('user_watch_assets')
        .select('watch_render_uri, watch_layer_uri')
        .eq('user_ref', userRef)
        .eq('watch_id', watchId)
        .eq('pose_id', poseId)
        .eq('wrist', wrist)
        .maybeSingle();
      const row = res.data as {
        watch_render_uri?: string | null;
        watch_layer_uri?: string | null;
      } | null;
      if (!res.error && row?.watch_render_uri) {
        const resolvedUri = await resolveApproach2StorageUri(row.watch_render_uri);
        const resolvedLayer = row.watch_layer_uri
          ? await resolveApproach2StorageUri(row.watch_layer_uri)
          : null;
        const done: WatchCardRender = {
          status: 'completed',
          imageUri: resolvedUri,
          layerUri: resolvedLayer,
          error: null,
          expiresAt: Date.now() + (R2_DEFAULT_TTL_SECONDS - 60) * 1000,
        };
        cardCache.set(key, done);
        void persistDiskCache();
        return done;
      }
    } catch {
      // Fall through to direct R2 probe
    }
  }

  const renderKey = watchRenderStorageKey(userRef, watchId, poseId, wrist);
  const r2Res = await requestR2SignedUrl({
    key: renderKey,
    method: 'GET',
    expiresIn: R2_DEFAULT_TTL_SECONDS,
    checkExists: true,
  });
  if (r2Res.status === 'ok') {
    let layerUri: string | null = null;
    try {
      const layerKey = watchLayerStorageKey(userRef, watchId, poseId, wrist);
      const layerRes = await requestR2SignedUrl({
        key: layerKey,
        method: 'GET',
        expiresIn: R2_DEFAULT_TTL_SECONDS,
        checkExists: true,
      });
      if (layerRes.status === 'ok') {
        layerUri = layerRes.url;
      }
    } catch {
      // Optional wrist cutout layer
    }
    const done: WatchCardRender = {
      status: 'completed',
      imageUri: r2Res.url,
      layerUri,
      error: null,
      expiresAt: Math.max(Date.now() + 30_000, r2Res.expiresAt - 60_000),
    };
    cardCache.set(key, done);
    void persistDiskCache();
    return done;
  }

  let latest = cardCache.get(key);
  if (latest && extractQueuedWatchJobId(latest)) {
    if (isQueuedWatchCardStale(latest)) {
      cardCache.delete(key);
      latest = undefined;
    } else if (!opts.skipTableLookup) {
      const cleared = await reconcileQueuedWatchCard(userRef, watchId, poseId, wrist);
      if (cleared) latest = undefined;
    }
  }
  return latest && latest.status !== 'completed'
    ? latest
    : { status: 'pending', imageUri: null, error: null };
}

/**
 * Explicit enqueue helper for one watch card (invoked ONLY from explicit user
 * tap via `watchRenderGate.ts` — NEVER on mount or scroll).
 */
export async function hydrateWatchCard(params: {
  avatar: AvatarProfile | null;
  userRef: string;
  watchId: string;
  watchPlateUri: string;
  baseAvatarUri: string;
  poseId?: string;
  wrist?: WatchWristSide;
  watchStyleId?: string;
  caseMm?: number;
  onSettled?: (watchId: string, poseId: string, wrist: WatchWristSide) => void;
}): Promise<void> {
  const { avatar, userRef, watchId, watchPlateUri, baseAvatarUri, onSettled } = params;
  if (!avatar || !watchPlateUri || !baseAvatarUri) return;
  if (!isAuthenticatedHairRef(userRef)) return;

  const poseId = params.poseId || 'wrist_show';
  const wrist: WatchWristSide = params.wrist === 'right' ? 'right' : 'left';
  const key = scopedCardKey(userRef, watchId, poseId, wrist);
  await loadDiskCache();
  const cached = cardCache.get(key);
  if (isFreshCompleted(cached)) return;
  if (inflight.has(key)) return;
  inflight.add(key);

  try {
    if (extractQueuedWatchJobId(cached)) {
      const cleared = await reconcileQueuedWatchCard(userRef, watchId, poseId, wrist);
      if (!cleared) return;
    }

    const existing = await getWatchCardRender(userRef, watchId, poseId, wrist);
    if (existing.status === 'completed' && existing.imageUri) {
      onSettled?.(watchId, poseId, wrist);
      return;
    }

    const jobId = await enqueueWatchRenderJob({
      userRef,
      avatarId: avatar.avatarId,
      subjectId: avatar.subjectId,
      watchId,
      watchPlateUri,
      baseAvatarUri,
      poseId,
      wrist,
      watchStyleId: params.watchStyleId,
      caseMm: params.caseMm,
    });
    cardCache.set(key, {
      status: 'pending',
      imageUri: null,
      error: `queued:${jobId}`,
      queuedAt: Date.now(),
    });
  } catch (err) {
    console.warn(
      '[watchCardHydration] enqueue deferred (card stays pending):',
      String((err as Error)?.message ?? err).slice(0, 120),
    );
  } finally {
    inflight.delete(key);
  }
}

export { WATCH_RENDER_JOB_TYPE };
