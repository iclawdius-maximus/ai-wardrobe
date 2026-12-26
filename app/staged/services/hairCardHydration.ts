/**
 * Hair card hydration (Hairstyles v1.2 — the per-user headshot deck).
 *
 * CARD MODEL (J amendment 14:43): every deck card shows THE USER'S OWN
 * headshot (neckline-up crop of the avatar photo, hairHeadshot.ts) with
 * the selected hairstyle rendered ON IT by an engine `head_render` job.
 * Card state per (user, style, color-chip the user actually views):
 *
 *   PENDING   → user headshot base + small style exemplar reference thumb
 *               + 'see it on you — rendering' (queued until a worker
 *               exists — the same graceful no-false-success pattern as
 *               v1.1 Apply).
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
import { HEAD_RENDER_JOB_TYPE, enqueueHeadRenderJob } from './hairJobs';
import { uploadUserHeadshot, type UserHeadshot } from './hairHeadshot';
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
}

const CACHE_KEY = '@ai_wardrobe_hair_card_cache_v2';
const LEGACY_CACHE_KEY = '@ai_wardrobe_hair_card_cache_v1';
const SIGNED_URL_SECONDS = 60 * 60 * 24;
/** Refresh cached signed URLs 4h before actual 24h expiry. */
const SIGNED_URL_CACHE_TTL_MS = 20 * 60 * 60 * 1000;
/**
 * Catalog anchor: the canonical avatar whose full 48-combo template batch
 * was rendered by scripts/enqueue_hair_catalog_batch.mjs (user_ref
 * 'iclawd' keyed by AVATAR id). Plates under this ref are seam-validated
 * batch renders available to ALL devices as pre-rendered style previews;
 * the per-user path is always probed first so user-specific renders win.
 */
const CATALOG_ANCHOR_REF = 'iclawd';
/** In-flight dedupe: one enqueue per (userRef|style@color) per session. */
const inflight = new Set<string>();
const cardCache = new Map<string, HairCardRender>();
let cacheLoaded = false;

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

async function loadDiskCache(): Promise<void> {
  if (cacheLoaded) return;
  cacheLoaded = true;
  try {
    const raw = await AsyncStorage.getItem(CACHE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as Record<string, HairCardRender>;
    for (const [k, v] of Object.entries(parsed)) {
      if (
        v &&
        (v.status === 'completed' || v.status === 'pending') &&
        (v.status !== 'completed' ||
          (typeof v.imageUri === 'string' &&
            (typeof v.expiresAt !== 'number' || Date.now() < v.expiresAt)))
      ) {
        cardCache.set(k, v);
      }
    }
  } catch {
    // best-effort cache
  }
}

async function persistDiskCache(): Promise<void> {
  try {
    const obj: Record<string, HairCardRender> = {};
    for (const [k, v] of cardCache.entries()) obj[k] = v;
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
      if (!res.error && data?.head_plate_uri) {
        const done: HairCardRender = {
          status: 'completed',
          imageUri: data.head_plate_uri,
          error: null,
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
  // hair_plates/<userRef>/<styleId>@<color>.png to the approach2-artifacts
  // bucket. Prod worker's profiles marker upsert is best-effort
  // (record_marker absent) — so the card also probes the artifact
  // directly (createSignedUrl) before giving up.
  if (!hasFreshCache) {
    // Ensure supabase-js has restored any persisted JWT session before
    // firing an authenticated storage.createSignedUrl call.
    if (userRef.startsWith('auth_') && typeof supabase.auth?.getSession === 'function') {
      try {
        await supabase.auth.getSession();
      } catch (err) {
        console.warn(
          '[hairCardHydration] session restore check failed:',
          String((err as Error)?.message ?? err),
        );
      }
    }
    // Probe order: AUTH-scoped per-user path first (post-privacy-lockdown
    // the iclawd anchor path is denied to clients — the 48 catalog renders
    // were copied server-side to hair_plates/auth_<uid>/ matching the
    // authenticated policy), anchor last as legacy fallback.
    const cleanRef = userRef.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64);
    const candidateRefs = [cleanRef, CATALOG_ANCHOR_REF].filter(
      (v, i, a) => a.indexOf(v) === i,
    );
    const storageFrom = supabase.storage?.from?.('approach2-artifacts');
    for (const ref of candidateRefs) {
      if (!storageFrom?.createSignedUrl) break;
      const artifactPath = `hair_plates/${ref}/${styleId}@${color}.png`;
      try {
        // NOTE: createSignedUrl VALIDATES key existence (errors
        // 'Object not found' for missing keys — verified). Do NOT add a
        // HEAD fetch here: RN fetch mishandles HEAD, which broke the
        // anchor probe on-device while node tests passed.
        const { data: signed, error: signedErr } = await storageFrom.createSignedUrl(
          artifactPath,
          SIGNED_URL_SECONDS,
        );
        if (signedErr || !signed?.signedUrl) {
          if (ref === cleanRef) {
            console.warn(
              '[hairCardHydration] createSignedUrl miss:',
              artifactPath,
              signedErr?.message ?? 'no signedUrl',
            );
          }
          continue;
        }
        const done: HairCardRender = {
          status: 'completed',
          imageUri: signed.signedUrl,
          error: null,
          expiresAt: Date.now() + SIGNED_URL_CACHE_TTL_MS,
        };
        cardCache.set(key, done);
        void persistDiskCache();
        return done;
      } catch (err) {
        if (ref === cleanRef) {
          console.warn(
            '[hairCardHydration] createSignedUrl threw:',
            artifactPath,
            String((err as Error)?.message ?? err),
          );
        }
      }
    }
  }
  return cached && cached.status !== 'completed'
    ? cached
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
  if (!avatar || !headshot) return; // fallback deck: nothing to hydrate
  const key = scopedCardKey(userRef, styleId, color);
  await loadDiskCache();
  const cached = cardCache.get(key);
  if (isFreshCompleted(cached)) return;
  if (inflight.has(key)) return;
  inflight.add(key);
  try {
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
      if (!res.error && data?.head_plate_uri) markerUri = data.head_plate_uri;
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

    // Stable model/base URL for the job (worker-downloadable). The headshot
    // upload is once-per-user; until it lands, keep the card pending and
    // let the next view retry the enqueue.
    const remoteBase = await uploadUserHeadshot(userRef, headshot);
    if (!remoteBase) return;

    // Base image priority: the avatar's segmented head plate (exact
    // neckline mask) when present, else the headshot crop itself.
    let baseUri = remoteBase;
    try {
      const plates = await loadAvatarPlates(avatar.avatarId);
      if (plates.platesSegmented && plates.headPlateUri) {
        baseUri = plates.headPlateUri;
      }
    } catch {
      // plate read failure → headshot crop base is correct
    }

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
      if (!res.error && data?.head_plate_uri) {
        cardCache.set(key, {
          status: 'completed',
          imageUri: data.head_plate_uri,
          error: null,
        });
        landed++;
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
}

export { HEAD_RENDER_JOB_TYPE };
