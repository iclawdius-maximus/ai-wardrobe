/**
 * Hair card hydration (Hairstyles v1.2 — the per-user headshot deck).
 *
 * CARD MODEL (J amendment 14:43): every deck card shows THE USER'S OWN
 * headshot (neckline-up crop of the avatar photo, hairHeadshot.ts) with
 * the selected hairstyle rendered ON IT by an engine `head_render` job.
 * Card state per (user, style, color-chip the user actually views):
 *
 *   PENDING   → user headshot base + 'see it on you — rendering' text
 *               chip (zero exemplar photos; queued until a worker exists —
 *               the same graceful no-false-success pattern as v1.1 Apply).
 *   COMPLETED → engine-rendered user-headshot-with-hairstyle image
 *               (cached per (user, style, color) — instant on return).
 *   FAILED    → stays in the PENDING visuals with a retry affordance
 *               (seam-fail fallback rule: a failed render NEVER replaces
 *               the base card; the user headshot stays as the base).
 *
 * LAZY ENQUEUE: a job is enqueued only when the user first VIEWS a
 * (style, color) combo — never all 48 at once. Apply-time enqueues are
 * the existing v1.1 chain (hairSegmentationGate), unchanged.
 *
 * CACHE: (user_ref, style_id, hair_color) → rendered image URI, persisted
 * via AsyncStorage mirror + engine marker row (hairApplyFlow's
 * `hair_<userRef>_<style>_<color>` profiles-row convention — the same
 * cache the Apply path reads, so Apply of a previewed style is instant
 * and vice versa).
 *
 * ENGINE-OFFLINE GRACE: admission endpooints unreachable → the card
 * simply remains PENDING (retry on next view); enqueue failures never
 * surface as card errors. OUTFIT INVARIANT: only `head_render` jobs are
 * enqueued here — never outfit_render/vton.
 */

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../../lib/supabase';
import { requestR2SignedUrl, R2_DEFAULT_TTL_SECONDS } from '../../../lib/approach2/r2Storage';
import { resolveApproach2StorageUri } from '../../../lib/approach2/storageUrls';
import { HEAD_RENDER_JOB_TYPE, enqueueHeadRenderJob } from './hairJobs';
import { isAuthenticatedHairRef } from './hairPreferences';
import {
  resetVerifiedHeadshotCache,
  uploadUserHeadshot,
  type UserHeadshot,
} from './hairHeadshot';
import { loadAvatarPlates } from './hairSegmentation';
import type { AvatarProfile } from '../types';

export type HairCardStatus = 'pending' | 'completed' | 'failed';

export interface HairCardRender {
  status: HairCardStatus;
  /** Rendered user-headshot-with-hairstyle image (completed only). */
  imageUri: string | null;
  /** Non-fatal detail (failed only; user-facing copy is generic). */
  error: string | null;
  /** Optional epoch-ms expiry for signed storage URLs (re-signed on expiry). */
  expiresAt?: number;
  /** Optional epoch-ms timestamp when a `queued:<jobId>` marker was recorded. */
  queuedAt?: number;
}

/** Default stale-pending window (2h), matching engine AUTOSCALER_STALE_JOB_EXPIRY_SEC. */
export const STALE_QUEUED_CARD_MS = 2 * 60 * 60 * 1000;

const CACHE_KEY = '@ai_wardrobe_hair_card_cache_v3'; // v3: non-completed states no longer persisted (stale queued: markers from agent-debug era faked the Generating UI and suppressed real enqueues)
const LEGACY_CACHE_KEY = '@ai_wardrobe_hair_card_cache_v1';
const SIGNED_URL_SECONDS = 60 * 60 * 24;
/** Refresh cached signed URLs 4h before actual 24h expiry. */
const SIGNED_URL_CACHE_TTL_MS = 20 * 60 * 60 * 1000;
/** In-flight dedupe: one enqueue per (userRef|style@color) per session. */
const inflight = new Set<string>();
const cardCache = new Map<string, HairCardRender>();
const sessionResetListeners = new Set<() => void>();
let cacheLoaded = false;
let cacheLoadPromise: Promise<void> | null = null;

/** Register a session-state reset hook (kept in sync with auth switches & tests). */
export function registerHairSessionResetListener(listener: () => void): void {
  sessionResetListeners.add(listener);
}

/** Read current in-memory card state without network probes (e.g. right after hydrateHairCard). */
export function peekHairCardRender(
  userRef: string,
  styleId: string,
  color: string,
): HairCardRender {
  if (!isAuthenticatedHairRef(userRef)) {
    return { status: 'pending', imageUri: null, error: null };
  }
  const entry = cardCache.get(scopedCardKey(userRef, styleId, color));
  return entry ?? { status: 'pending', imageUri: null, error: null };
}

/** Marker-row convention shared with hairApplyFlow (cache key truncated). */
export function hairCardCacheMarker(
  userRef: string,
  styleId: string,
  color: string,
): string {
  return `hair_${userRef}_${styleId}_${color}`.slice(0, 80);
}

function scopedCardKey(userRef: string, styleId: string, color: string): string {
  return `${userRef}|${styleId}@${color}`;
}

function isFreshCompleted(entry: HairCardRender | undefined): boolean {
  if (!entry || entry.status !== 'completed' || !entry.imageUri) return false;
  if (typeof entry.expiresAt === 'number' && Date.now() >= entry.expiresAt) {
    return false;
  }
  return true;
}

function isUsableMarkerUri(uri: string | null | undefined): uri is string {
  if (typeof uri !== 'string') return false;
  const trimmed = uri.trim();
  if (!trimmed) return false;
  // Never treat a stale `queued:` marker string as a completed image URI.
  if (trimmed.startsWith('queued:')) return false;
  return true;
}

/** Extract the queued job id from a pending `queued:<jobId>` card entry. */
export function extractQueuedJobId(entry: HairCardRender | undefined): string | null {
  if (!entry || entry.status !== 'pending' || typeof entry.error !== 'string') {
    return null;
  }
  if (!entry.error.startsWith('queued:')) return null;
  const id = entry.error.slice('queued:'.length).trim();
  return id || null;
}

/** True when an in-memory `queued:<jobId>` card entry has aged past the stale window. */
export function isQueuedCardStale(
  entry: HairCardRender | undefined,
  nowMs: number = Date.now(),
  maxAgeMs: number = STALE_QUEUED_CARD_MS,
): boolean {
  if (!extractQueuedJobId(entry)) return false;
  if (typeof entry?.queuedAt !== 'number' || !Number.isFinite(entry.queuedAt)) {
    return false;
  }
  return nowMs - entry.queuedAt >= maxAgeMs;
}

/**
 * Reconcile an in-memory `queued:<jobId>` card against local age and the
 * `approach2_jobs` row. Clears the stale/failed `queued:` marker so the card
 * reverts cleanly to the Generate CTA rather than staying stuck on queued text.
 * Returns true when a stale/expired queued state was cleared.
 */
export async function reconcileQueuedHairCard(
  userRef: string,
  styleId: string,
  color: string,
  opts: { maxAgeMs?: number; nowMs?: number } = {},
): Promise<boolean> {
  if (!isAuthenticatedHairRef(userRef)) return false;
  await loadDiskCache();
  const key = scopedCardKey(userRef, styleId, color);
  const current = cardCache.get(key);
  const jobId = extractQueuedJobId(current);
  if (!jobId) return false;

  const nowMs = opts.nowMs ?? Date.now();
  const maxAgeMs = opts.maxAgeMs ?? STALE_QUEUED_CARD_MS;

  if (isQueuedCardStale(current, nowMs, maxAgeMs)) {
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
      error?: string | null;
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
    // Offline or mocked client without approach2_jobs table: preserve queued state unless locally stale.
  }

  return false;
}

async function loadDiskCache(): Promise<void> {
  if (cacheLoaded) return;
  if (!cacheLoadPromise) {
    cacheLoadPromise = (async () => {
      try {
        const raw = await AsyncStorage.getItem(CACHE_KEY);
        if (!raw) return;
        const parsed = JSON.parse(raw) as Record<string, HairCardRender>;
        for (const [k, v] of Object.entries(parsed)) {
          // Owner directive 12/26: ONLY completed renders persist. Pending/queued
          // states are transient — restoring them faked the Generating UI and
          // suppressed real enqueues after backend cleanups. Rebuild from live
          // probes instead.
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
    const obj: Record<string, HairCardRender> = {};
    for (const [k, v] of cardCache.entries()) {
      // Persist completed renders only — transient pending/queued states
      // must never survive a relaunch (they read as fake in-flight work).
      if (v && v.status === 'completed' && v.imageUri) obj[k] = v;
    }
    await AsyncStorage.setItem(CACHE_KEY, JSON.stringify(obj));
  } catch {
    // best-effort cache
  }
}

/** Clear both in-memory and disk hair card caches (called on auth changes). */
export async function clearHairCardCache(): Promise<void> {
  cardCache.clear();
  inflight.clear();
  cacheLoaded = false;
  cacheLoadPromise = null;
  resetVerifiedHeadshotCache();
  for (const listener of sessionResetListeners) {
    try {
      listener();
    } catch {
      // best-effort listener cleanup
    }
  }
  try {
    await AsyncStorage.removeItem?.(CACHE_KEY);
    await AsyncStorage.removeItem?.(LEGACY_CACHE_KEY);
  } catch {
    // best-effort
  }
}

/**
 * Snapshot card state for a (style, color) combo: in-memory/disk cache →
 * engine marker row (completed renders from ANY path — Apply included).
 * Absent everything = pending state (that is the card's resting look
 * while its job queues/renders).
 */
export async function getHairCardRender(
  userRef: string,
  styleId: string,
  color: string,
  opts: { skipMarkerRow?: boolean } = {},
): Promise<HairCardRender> {
  if (!isAuthenticatedHairRef(userRef)) {
    return { status: 'pending', imageUri: null, error: null };
  }
  await loadDiskCache();
  const key = scopedCardKey(userRef, styleId, color);
  const cached: HairCardRender | undefined = cardCache.get(key);
  if (cached && isFreshCompleted(cached)) return cached;

  if (!opts.skipMarkerRow) {
    try {
      const res = await supabase
        .from('profiles')
        .select('head_plate_uri')
        .eq('avatar_id', hairCardCacheMarker(userRef, styleId, color))
        .maybeSingle();
      const data = res.data as { head_plate_uri?: string | null } | null;
      if (!res.error && isUsableMarkerUri(data?.head_plate_uri)) {
        const resolvedUri = await resolveApproach2StorageUri(data.head_plate_uri);
        const done: HairCardRender = {
          status: 'completed',
          imageUri: resolvedUri,
          error: null,
          expiresAt: Date.now() + (R2_DEFAULT_TTL_SECONDS - 60) * 1000,
        };
        cardCache.set(key, done);
        void persistDiskCache();
        return done;
      }
    } catch {
      // offline: treat as pending (base stays; retry affordance stands)
    }
  }
  const hasFreshCache = isFreshCompleted(cached);
  // Worker output-contract fallback: the engine writes
  // hair_plates/auth_<uid>/<styleId>@<color>.png to the private
  // approach2-artifacts bucket. Probe strictly the signed-in user's own
  // auth-scoped prefix (never any shared/legacy anchor).
  if (!hasFreshCache) {
    if (typeof supabase.auth?.getSession === 'function') {
      try {
        await supabase.auth.getSession();
      } catch (err) {
        console.warn(
          '[hairCardHydration] session restore check failed:',
          String((err as Error)?.message ?? err),
        );
      }
    }
    const cleanRef = userRef.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64);
    const artifactPath = `hair_plates/${cleanRef}/${styleId}@${color}.png`;

    // 1. Primary path: R2 presigned GET via JWT-verified `r2-signed-url` Edge Function
    //    (with server-side HEAD existence check — no RN HEAD fetch).
    const r2Res = await requestR2SignedUrl({
      key: artifactPath,
      method: 'GET',
      expiresIn: R2_DEFAULT_TTL_SECONDS,
      checkExists: true,
    });
    if (r2Res.status === 'ok') {
      console.log('[hairCardHydration] R2 presign hit:', artifactPath);
      const done: HairCardRender = {
        status: 'completed',
        imageUri: r2Res.url,
        error: null,
        expiresAt: Math.max(Date.now() + 30_000, r2Res.expiresAt - 60_000),
      };
      cardCache.set(key, done);
      void persistDiskCache();
      return done;
    }

    // 2. Temporary Supabase Storage fallback (probe R2 first, Supabase second
    //    during transition until owner approves source cut-over).
    const storageFrom = supabase.storage?.from?.('approach2-artifacts');
    if (storageFrom?.createSignedUrl) {
      try {
        // NOTE: createSignedUrl VALIDATES key existence (errors
        // 'Object not found' for missing keys — verified). Do NOT add a
        // HEAD fetch here: RN fetch mishandles HEAD.
        const { data: signed, error: signedErr } = await storageFrom.createSignedUrl(
          artifactPath,
          SIGNED_URL_SECONDS,
        );
        if (!signedErr && signed?.signedUrl) {
          const done: HairCardRender = {
            status: 'completed',
            imageUri: signed.signedUrl,
            error: null,
            expiresAt: Date.now() + SIGNED_URL_CACHE_TTL_MS,
          };
          cardCache.set(key, done);
          void persistDiskCache();
          return done;
        }
        console.warn(
          '[hairCardHydration] createSignedUrl miss:',
          artifactPath,
          signedErr?.message ?? 'no signedUrl',
        );
      } catch (err) {
        console.warn(
          '[hairCardHydration] createSignedUrl threw:',
          artifactPath,
          String((err as Error)?.message ?? err),
        );
      }
    }
  }
  let latestCached = cardCache.get(key);
  if (latestCached && extractQueuedJobId(latestCached)) {
    if (isQueuedCardStale(latestCached)) {
      cardCache.delete(key);
      latestCached = undefined;
    } else if (!opts.skipMarkerRow) {
      const cleared = await reconcileQueuedHairCard(userRef, styleId, color);
      if (cleared) {
        latestCached = undefined;
      }
    }
  }
  return latestCached && latestCached.status !== 'completed'
    ? latestCached
    : { status: 'pending', imageUri: null, error: null };
}

/**
 * LAZY ENQUEUE (one job per viewed style × color): fire-and-forget from
 * the card view handler. Checks the marker row first (never double-queue
 * a completed render, Apply path included), dedupes in-flight cards,
 * resolves the head plate base — falling back to the USER HEADSHOT crop
 * URI (the job's base_head_plate_uri; the worker renders hairstyle onto
 * the user's own neckline-up image) when the avatar's split plates are
 * not segmented yet — uploads the headshot once per user, and enqueues
 * ONE `head_render`. All failure modes leave the card PENDING (never a
 * hard error; retry happens on the card's next view/refresh cycle).
 */
export async function hydrateHairCard(
  avatar: AvatarProfile | null,
  userRef: string,
  styleId: string,
  color: string,
  headshot: UserHeadshot | null,
  onSettled?: (styleId: string, color: string) => void,
): Promise<void> {
  if (!avatar || !headshot) return; // no avatar: nothing to hydrate
  if (!isAuthenticatedHairRef(userRef)) {
    console.warn(
      '[hairCardHydration] blocked anonymous head_render enqueue (auth required):',
      userRef || '(empty)',
    );
    return;
  }
  const key = scopedCardKey(userRef, styleId, color);
  await loadDiskCache();
  const cached = cardCache.get(key);
  if (isFreshCompleted(cached)) return;
  if (inflight.has(key)) return;
  inflight.add(key);
  try {
    // Pending-state dedupe: if this combo already has a non-stale `queued:<jobId>`
    // marker in memory, reconcile against local age & DB status; only re-enqueue
    // if the previous job expired/failed/cancelled. Keeps N presses idempotent.
    if (extractQueuedJobId(cached)) {
      const cleared = await reconcileQueuedHairCard(userRef, styleId, color);
      if (!cleared) {
        return;
      }
    }

    // Remote-completed check (storage probe) before any enqueue.
    const existing = await getHairCardRender(userRef, styleId, color, {
      skipMarkerRow: true,
    });
    if (existing.status === 'completed' && existing.imageUri) {
      onSettled?.(styleId, color);
      return;
    }
    let markerUri: string | null = null;
    try {
      const res = await supabase
        .from('profiles')
        .select('head_plate_uri')
        .eq('avatar_id', hairCardCacheMarker(userRef, styleId, color))
        .maybeSingle();
      const data = res.data as { head_plate_uri?: string | null } | null;
      if (!res.error && isUsableMarkerUri(data?.head_plate_uri)) markerUri = data.head_plate_uri;
    } catch {
      // no marker reachable — proceed to enqueue
    }
    if (markerUri) {
      cardCache.set(key, {
        status: 'completed',
        imageUri: markerUri,
        error: null,
      });
      void persistDiskCache();
      onSettled?.(styleId, color);
      return;
    }

    // Base image priority for deck headshot cards: the verified/uploaded
    // neckline-up headshot crop (`captures/auth_<uid>/hair_headshot_*.jpg`,
    // 720px wide, undistorted aspect with real shoulders/background — never
    // squashed by the worker's 1024px clamp), falling back to the segmented
    // head plate (`plates/auth_<uid>/head.png`) only if headshot upload fails.
    let baseUri: string | null = await uploadUserHeadshot(userRef, headshot);
    if (!baseUri) {
      try {
        const plates = await loadAvatarPlates(avatar.avatarId, userRef);
        if (plates.platesSegmented && plates.headPlateUri) {
          baseUri = plates.headPlateUri;
        }
      } catch {
        // plate read failure → stay pending
      }
    }
    if (!baseUri) return;

    const jobId = await enqueueHeadRenderJob({
      userRef,
      avatarId: avatar.avatarId,
      headPlateUri: baseUri,
      bodyPlateUri: null,
      hairstyleId: styleId,
      hairColor: color,
    });
    cardCache.set(key, {
      status: 'pending',
      imageUri: null,
      error: `queued:${jobId}`,
      queuedAt: Date.now(),
    });
    void persistDiskCache();
  } catch (err) {
    // Engine-offline / plate-unavailable: card stays pending — the base
    // card is never replaced by a failure (seam-fail fallback rule).
    console.warn(
      '[hairCardHydration] enqueue deferred (card stays pending):',
      String((err as Error)?.message ?? err).slice(0, 120),
    );
  } finally {
    inflight.delete(key);
  }
}

/**
 * Completion sweep: poll the engine marker rows for previously-queued
 * cards and flip them to completed. Called when the picker re-focuses
 * (cheap; only for combos the user has actually viewed). When every
 * viewed card lands, callers fire the guarded batch-ready notification.
 */
export async function settleHairCards(
  userRef: string,
  viewed: string[], // card keys 'style@color'
): Promise<number> {
  if (!isAuthenticatedHairRef(userRef)) return 0;
  await loadDiskCache();
  let landed = 0;
  for (const combo of viewed) {
    const [styleId, color] = combo.split('@');
    if (!styleId || !color) continue;
    const key = scopedCardKey(userRef, styleId, color);
    const current = cardCache.get(key);
    if (isFreshCompleted(current)) continue;
    if (current?.status === 'pending' && !current.error?.startsWith('queued:')) {
      // never enqueued (offline) — leave for the view-handler retry
      continue;
    }
    try {
      const res = await supabase
        .from('profiles')
        .select('head_plate_uri')
        .eq('avatar_id', hairCardCacheMarker(userRef, styleId, color))
        .maybeSingle();
      const data = res.data as { head_plate_uri?: string | null } | null;
      if (!res.error && isUsableMarkerUri(data?.head_plate_uri)) {
        cardCache.set(key, {
          status: 'completed',
          imageUri: data.head_plate_uri,
          error: null,
        });
        landed++;
      } else if (extractQueuedJobId(current)) {
        // Reconcile expired/failed jobs so stale `queued:` states revert cleanly.
        await reconcileQueuedHairCard(userRef, styleId, color);
      }
    } catch {
      // keep pending
    }
  }
  if (landed > 0) void persistDiskCache();
  return landed;
}

/** Test/session helper: clear the module session state (disk kept). */
export function resetHairCardSessionState(): void {
  cardCache.clear();
  inflight.clear();
  cacheLoaded = false;
  cacheLoadPromise = null;
  resetVerifiedHeadshotCache();
  for (const listener of sessionResetListeners) {
    try {
      listener();
    } catch {
      // best-effort listener cleanup
    }
  }
}

export { HEAD_RENDER_JOB_TYPE };
