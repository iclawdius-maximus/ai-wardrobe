/**
 * Explicit Hair Render Gate (Render Gate v1 — owner directive 2026-12-26).
 *
 * TRIGGER & VISIBILITY RULE (documented contract):
 *
 * 1. NO AUTOMATIC TRIGGERS:
 *    - Onboarding body-photo upload (`BodyCaptureStage`, `AvatarBuildStage`,
 *      `StagedFlowScreen`, `stagedPipeline`) NEVER triggers
 *      `avatar_plate_segmentation` or `head_render`.
 *    - Merely opening the Hairstyles screen (`HairstylePickerScreen`),
 *      swiping between styles, or tapping color chips NEVER enqueues any
 *      job or uploads any headshot. Browsing performs READ-ONLY hydration
 *      via `probeDeckHairRenders` / `getHairCardRender` only.
 *
 * 2. EXPLICIT BUTTON TRIGGER (`triggerHairPreviewGeneration`):
 *    - Invoked ONLY when the user presses "Generate my previews" on the
 *      Hairstyles screen.
 *    - Hard-blocks non-authenticated identities (`isAuthenticatedHairRef`
 *      check — `AUTH_REQUIRED_FOR_HEAD_RENDER`, preserving b602acd).
 *    - Step (a): ensures the user's head plate exists by checking
 *      `loadAvatarPlates(avatar.avatarId)` and, if missing/unsegmented,
 *      enqueueing `avatar_plate_segmentation` via
 *      `queueAvatarPlateSegmentation` against a worker-downloadable avatar
 *      photo source.
 *    - Step (b): enqueues `head_render` for ONLY the user's chosen Q1 hair
 *      color across `HAIRSTYLE_CATALOG` styles (6 styles × 1 selected color)
 *      via the existing `hydrateHairCard` helper (which routes through
 *      R2/Supabase storage helpers, skips already-completed and
 *      already-queued combos, and records `queued:<jobId>` pending states).
 *    - Step (c): cards display pending states while workers run; live
 *      read-only polling + focus/view probes pick up landed renders and
 *      hydrate the cards.
 *
 * 3. BUTTON VISIBILITY RULE (`shouldShowGeneratePreviewsButton`):
 *    - Visible ONLY when ALL hold:
 *        a. auth restoration has finished (`!authLoading`),
 *        b. the user is signed in (`authUid` non-empty),
 *        c. the initial read-only deck probe has completed (`initialProbeDone`),
 *        d. the user has an avatar photo source (`hasAvatar`),
 *        e. the 3-step hair intro questionnaire (Q1 color, Q2 texture,
 *           Q3 face shape) is completely answered (`questionnaireComplete`), and
 *        f. ZERO hairstyle renderings exist for the user
 *           (`completedRenderCount === 0`).
 *    - Once pressed, while jobs are queued/running and `completedRenderCount === 0`,
 *      the button remains in its busy/disabled pending state
 *      (`Generating your hairstyle previews…`) to prevent duplicate taps.
 *    - The moment ANY rendering exists or lands (`completedRenderCount > 0`),
 *      the button hides and stays hidden across restarts (initial probe finds
 *      cached/stored renders and sets `completedRenderCount > 0`).
 *    - After renders exist, swiping/browsing continues to be strictly
 *      read-only (enqueues ZERO new jobs). Users who want a specific
 *      unrendered style × color combo can explicitly tap the Apply CTA
 *      (`enqueueHairApplyJobs`).
 *
 * OUTFIT INVARIANT (spec decision 2): this module has zero coupling to
 * outfitGen or outfit/vton rendering — only `avatar_plate_segmentation` and
 * `head_render` via the existing hair helpers.
 */

import { supabase } from '../../../lib/supabase';
import type { AvatarProfile } from '../types';
import {
  STALE_QUEUED_CARD_MS,
  getHairCardRender,
  hydrateHairCard,
  peekHairCardRender,
  registerHairSessionResetListener,
  type HairCardRender,
} from './hairCardHydration';
import {
  invalidateCachedHeadshot,
  resolveUserHeadshotWithRemoteFallback,
  uploadUserHeadshot,
  type UserHeadshot,
} from './hairHeadshot';
import { AUTH_REQUIRED_FOR_HEAD_RENDER } from './hairJobs';
import { isAuthenticatedHairRef } from './hairPreferences';
import {
  AUTH_REQUIRED_FOR_PLATE_SEGMENTATION,
  loadAvatarPlates,
  queueAvatarPlateSegmentation,
} from './hairSegmentation';
import { HAIRSTYLE_CATALOG } from './hairstyleCatalog';

/** Visible OTA delivery marker placed near the Generate button. */
export const RENDER_GATE_MARKER = 'Render Gate v1';

export const HAIR_GENERATE_BUTTON_LABEL = 'Generate my previews';
export const HAIR_GENERATE_PENDING_LABEL = 'Generating your hairstyle previews…';
export const HAIR_GENERATE_OFFLINE_MESSAGE =
  'Render engine offline — tap to try again';
export const HAIR_COLOR_REQUIRED_ERROR = 'HAIR_COLOR_REQUIRED';

/** Session-scoped dedupe for pending segmentation jobs + concurrent trigger presses. */
const queuedSegmentationByKey = new Map<string, { jobId: string; queuedAt: number }>();
const inflightTriggersByKey = new Map<string, Promise<HairRenderGateTriggerResult>>();

registerHairSessionResetListener(() => {
  queuedSegmentationByKey.clear();
  inflightTriggersByKey.clear();
});

/**
 * Unique ordered color list derived directly from `HAIRSTYLE_CATALOG`
 * (each style entry's own `colorways` array — never hardcoded).
 */
export function getCatalogHairColors(): string[] {
  const seen = new Set<string>();
  const colors: string[] = [];
  for (const style of HAIRSTYLE_CATALOG) {
    for (const rawColor of style.colorways ?? []) {
      const color = rawColor.trim();
      if (color && !seen.has(color)) {
        seen.add(color);
        colors.push(color);
      }
    }
  }
  return colors;
}

export interface CatalogHairCombo {
  styleId: string;
  color: string;
  combo: string;
}

/**
 * `(style × single colorway)` combos derived from `HAIRSTYLE_CATALOG` for the
 * user's chosen Q1 hair color ONLY.
 */
export function buildCatalogHairCombosForColor(
  color: string,
): CatalogHairCombo[] {
  const normalized = color.trim();
  if (!normalized) return [];
  const combos: CatalogHairCombo[] = [];
  for (const style of HAIRSTYLE_CATALOG) {
    if ((style.colorways ?? []).includes(normalized)) {
      combos.push({
        styleId: style.id,
        color: normalized,
        combo: `${style.id}@${normalized}`,
      });
    }
  }
  return combos;
}

/**
 * Full `(style × colorway)` matrix derived from `HAIRSTYLE_CATALOG`.
 * Kept for diagnostic/batch utilities; interactive preview generation uses
 * `buildCatalogHairCombosForColor(selectedHairColor)` exclusively.
 */
export function buildAllCatalogHairCombos(
  priorityColor?: string,
): CatalogHairCombo[] {
  const catalogColors = getCatalogHairColors();
  const preferred = (priorityColor ?? '').trim();
  const orderedColors =
    preferred && catalogColors.includes(preferred)
      ? [preferred, ...catalogColors.filter((c) => c !== preferred)]
      : catalogColors;

  const combos: CatalogHairCombo[] = [];
  for (const color of orderedColors) {
    for (const style of HAIRSTYLE_CATALOG) {
      if ((style.colorways ?? []).includes(color)) {
        combos.push({ styleId: style.id, color, combo: `${style.id}@${color}` });
      }
    }
  }
  return combos;
}

async function getReusableQueuedSegmentationJobId(
  segKey: string,
): Promise<string | null> {
  const existing = queuedSegmentationByKey.get(segKey);
  if (!existing) return null;
  const nowMs = Date.now();
  if (nowMs - existing.queuedAt >= STALE_QUEUED_CARD_MS) {
    queuedSegmentationByKey.delete(segKey);
    return null;
  }
  try {
    const res = await supabase
      .from('approach2_jobs')
      .select('status, updated_at, created_at')
      .eq('id', existing.jobId)
      .maybeSingle();
    const row = res.data as {
      status?: string | null;
      updated_at?: string | null;
      created_at?: string | null;
    } | null;
    if (!res.error && row) {
      const status = String(row.status ?? '').trim().toLowerCase();
      if (status === 'failed' || status === 'cancelled') {
        queuedSegmentationByKey.delete(segKey);
        return null;
      }
      if (status === 'pending') {
        const rawTs = row.updated_at || row.created_at;
        const parsedMs = rawTs ? Date.parse(rawTs) : Number.NaN;
        if (Number.isFinite(parsedMs) && nowMs - parsedMs >= STALE_QUEUED_CARD_MS) {
          queuedSegmentationByKey.delete(segKey);
          return null;
        }
      }
    }
  } catch {
    // Offline or mocked client without approach2_jobs row: keep non-stale queued id.
  }
  return existing.jobId;
}

export interface GenerateButtonVisibilityInput {
  /** True while Supabase auth session restoration is in progress. */
  authLoading: boolean;
  /** Signed-in Supabase auth user id (null/empty when anonymous). */
  authUid: string | null | undefined;
  /** True once the initial read-only deck render probe has finished. */
  initialProbeDone: boolean;
  /** True when an avatar photo source exists for this user. */
  hasAvatar: boolean;
  /** Count of completed hairstyle renderings available for this user. */
  completedRenderCount: number;
  /**
   * True ONLY when all 3 intro questionnaire questions (Q1 hair color,
   * Q2 hair texture, Q3 face shape) have been answered.
   */
  questionnaireComplete: boolean;
}

/**
 * Pure visibility predicate for the "Generate my previews" CTA.
 * Visible ONLY for signed-in users with an avatar who have answered all 3
 * intro questionnaire questions and have ZERO completed hairstyle renderings
 * after the initial read-only probe finishes.
 */
export function shouldShowGeneratePreviewsButton(
  input: GenerateButtonVisibilityInput,
): boolean {
  if (input.authLoading) return false;
  if (!input.authUid || !input.authUid.trim()) return false;
  if (!input.initialProbeDone) return false;
  if (!input.hasAvatar) return false;
  if (!input.questionnaireComplete) return false;
  return input.completedRenderCount === 0;
}

/** Count completed renders with a usable image URI. */
export function countCompletedHairRenders(
  renders: Record<string, HairCardRender | undefined>,
): number {
  let count = 0;
  for (const r of Object.values(renders)) {
    if (r?.status === 'completed' && Boolean(r.imageUri)) {
      count += 1;
    }
  }
  return count;
}

/** True when at least one card has an in-flight queued job marker. */
export function hasQueuedHairRenders(
  renders: Record<string, HairCardRender | undefined>,
): boolean {
  for (const r of Object.values(renders)) {
    if (r?.status === 'pending' && Boolean(r.error?.startsWith('queued:'))) {
      return true;
    }
  }
  return false;
}

export interface ProbeDeckHairRendersOptions {
  /** Palette colors to probe across all catalog styles (default: `['black']`). */
  colors?: string[];
  /** Extra `styleId@color` combos to probe (e.g., favorites or active color). */
  extraCombos?: string[];
  /** Pass through to `getHairCardRender` when polling storage directly. */
  skipMarkerRow?: boolean;
}

export interface ProbeDeckHairRendersResult {
  rendersByCombo: Record<string, HairCardRender>;
  completedCount: number;
}

/**
 * READ-ONLY deck probe: inspects cached/marker/R2/Supabase renders for the
 * signed-in user across the hairstyle catalog without EVER uploading a
 * headshot or enqueueing any segmentation/render job.
 *
 * Anonymous / non-`auth_` identities short-circuit immediately with zero
 * network calls (anon hard-block preserved).
 */
export async function probeDeckHairRenders(
  userRef: string,
  opts: ProbeDeckHairRendersOptions = {},
): Promise<ProbeDeckHairRendersResult> {
  if (!isAuthenticatedHairRef(userRef)) {
    return { rendersByCombo: {}, completedCount: 0 };
  }

  const colors = Array.from(
    new Set(
      (opts.colors && opts.colors.length > 0 ? opts.colors : ['black'])
        .map((c) => c.trim())
        .filter(Boolean),
    ),
  );
  const comboSet = new Set<string>();
  for (const color of colors) {
    for (const style of HAIRSTYLE_CATALOG) {
      comboSet.add(`${style.id}@${color}`);
    }
  }
  for (const combo of opts.extraCombos ?? []) {
    if (combo && combo.includes('@')) comboSet.add(combo);
  }

  const combos = Array.from(comboSet);
  const entries = await Promise.all(
    combos.map(async (combo): Promise<[string, HairCardRender]> => {
      const [styleId, color] = combo.split('@');
      if (!styleId || !color) {
        return [combo, { status: 'pending', imageUri: null, error: null }];
      }
      try {
        const render = await getHairCardRender(userRef, styleId, color, {
          skipMarkerRow: opts.skipMarkerRow,
        });
        return [combo, render];
      } catch {
        return [combo, { status: 'pending', imageUri: null, error: null }];
      }
    }),
  );

  const rendersByCombo: Record<string, HairCardRender> = {};
  for (const [combo, render] of entries) {
    rendersByCombo[combo] = render;
  }
  return {
    rendersByCombo,
    completedCount: countCompletedHairRenders(rendersByCombo),
  };
}

/**
 * Prefer a remote worker-downloadable URI when queueing server-side
 * `avatar_plate_segmentation` so a device-local `file://` path does not
 * shadow `frontImageUrl` / `avatarUri`.
 */
function avatarForRemoteSegmentation(avatar: AvatarProfile): AvatarProfile {
  const remoteFront =
    avatar.frontImageUrl && !avatar.frontImageUrl.startsWith('file://')
      ? avatar.frontImageUrl
      : '';
  const remoteAvatar =
    avatar.avatarUri && !avatar.avatarUri.startsWith('file://')
      ? avatar.avatarUri
      : '';
  if (remoteFront || remoteAvatar) {
    return {
      ...avatar,
      localFrontUri: undefined,
      frontImageUrl: remoteFront || remoteAvatar,
    };
  }
  return avatar;
}

export interface TriggerHairPreviewGenerationParams {
  avatar: AvatarProfile | null;
  userRef: string;
  headshot?: UserHeadshot | null;
  /**
   * REQUIRED Q1 hair color from the intro questionnaire. Headshot generation
   * enqueues ONLY this single color across the catalog styles.
   */
  targetColor: string;
  /** Optional callback forwarded to `hydrateHairCard` when a cached combo settles. */
  onSettled?: (styleId: string, color: string) => void;
}

export interface HairRenderGateTriggerResult {
  segmentQueued: boolean;
  segmentJobId: string | null;
  alreadySegmented: boolean;
  targetColor: string;
  targetColors: string[];
  combosAttempted: string[];
  combosQueued: string[];
  combosCompleted: string[];
  rendersByCombo: Record<string, HairCardRender>;
  /** True when neither segmentation nor any head_render could be queued/found. */
  allFailed: boolean;
}

/**
 * Explicit user-triggered generation chain behind "Generate my previews":
 *   1. Enforces authenticated `auth_<uid>` user_ref (anon hard-block) and a
 *      valid Q1 `targetColor` from the catalog.
 *   2. Ensures a local headshot crop exists (`resolveUserHeadshot`).
 *   3. Ensures the user's head plate exists (`loadAvatarPlates` →
 *      `queueAvatarPlateSegmentation` when missing/unsegmented).
 *   4. Enqueues `head_render` for ONLY the chosen Q1 hair color across
 *      `HAIRSTYLE_CATALOG` styles (6 styles × 1 color) via `hydrateHairCard`
 *      (which skips already-completed and non-stale already-queued combos,
 *      and routes through existing storage helpers).
 */
export async function triggerHairPreviewGeneration(
  params: TriggerHairPreviewGenerationParams,
): Promise<HairRenderGateTriggerResult> {
  const { avatar, userRef } = params;
  if (!isAuthenticatedHairRef(userRef)) {
    console.warn(
      '[hairRenderGate] blocked preview generation for non-auth user_ref:',
      userRef || '(empty)',
    );
    throw new Error(AUTH_REQUIRED_FOR_HEAD_RENDER);
  }
  if (!avatar) {
    throw new Error('NO_AVATAR');
  }
  const catalogColors = getCatalogHairColors();
  const requestedColor = (params.targetColor || '').trim();
  if (!requestedColor || !catalogColors.includes(requestedColor)) {
    throw new Error(HAIR_COLOR_REQUIRED_ERROR);
  }

  const triggerKey = `${userRef}|${avatar.avatarId}|${requestedColor}`;
  const active = inflightTriggersByKey.get(triggerKey);
  if (active) {
    return active;
  }

  const runPromise = runTriggerHairPreviewGeneration(
    params,
    avatar,
    userRef,
    requestedColor,
  ).finally(() => {
    if (inflightTriggersByKey.get(triggerKey) === runPromise) {
      inflightTriggersByKey.delete(triggerKey);
    }
  });
  inflightTriggersByKey.set(triggerKey, runPromise);
  return runPromise;
}

async function runTriggerHairPreviewGeneration(
  params: TriggerHairPreviewGenerationParams,
  avatar: AvatarProfile,
  userRef: string,
  targetColor: string,
): Promise<HairRenderGateTriggerResult> {
  const { onSettled } = params;

  let effectiveAvatar = avatar;
  let resolvedHeadshot = params.headshot ?? null;
  if (!resolvedHeadshot) {
    const uidFromRef = userRef.startsWith('auth_') ? userRef.slice(5) : null;
    const recovered = await resolveUserHeadshotWithRemoteFallback(
      avatar,
      uidFromRef,
    );
    resolvedHeadshot = recovered.headshot;
    if (recovered.avatar) {
      effectiveAvatar = recovered.avatar;
    }
  }
  if (!resolvedHeadshot) {
    throw new Error('HEADSHOT_UNAVAILABLE');
  }

  const scopedCombos = buildCatalogHairCombosForColor(targetColor);
  const targetColors = [targetColor];

  // Step (a): ensure head plate segmentation is queued if missing (deduped across repeat taps).
  let segmentQueued = false;
  let segmentJobId: string | null = null;
  let alreadySegmented = false;
  const segKey = `${userRef}|${effectiveAvatar.avatarId}`;
  try {
    const plates = await loadAvatarPlates(effectiveAvatar.avatarId, userRef);
    if (plates.platesSegmented && plates.headPlateUri) {
      alreadySegmented = true;
      queuedSegmentationByKey.delete(segKey);
    } else {
      const reusableSegId = await getReusableQueuedSegmentationJobId(segKey);
      if (reusableSegId) {
        segmentQueued = true;
        segmentJobId = reusableSegId;
      } else {
        const seg = await queueAvatarPlateSegmentation(
          avatarForRemoteSegmentation(effectiveAvatar),
          userRef,
        );
        alreadySegmented = seg.alreadySegmented;
        segmentQueued = !seg.alreadySegmented && Boolean(seg.jobId);
        segmentJobId = seg.jobId;
        if (segmentQueued && segmentJobId) {
          queuedSegmentationByKey.set(segKey, {
            jobId: segmentJobId,
            queuedAt: Date.now(),
          });
        }
      }
    }
  } catch (err) {
    const msg = String((err as Error)?.message ?? err);
    if (msg === AUTH_REQUIRED_FOR_PLATE_SEGMENTATION) {
      throw err;
    }
    console.warn(
      '[hairRenderGate] plate segmentation enqueue deferred:',
      msg.slice(0, 120),
    );
  }

  // Verify (or upload) the headshot once for the batch so all style enqueues
  // share a guaranteed-live remote base URI without repeating uploads or
  // sending a purged/GC'd cached URI that fails worker HEAD_RENDER_BASE_UNREADABLE.
  let batchHeadshot = resolvedHeadshot;
  let uploadedUri = await uploadUserHeadshot(userRef, batchHeadshot);
  if (!uploadedUri) {
    // Local cached crop may have vanished after a remote purge — re-crop fresh
    // from the authoritative avatar photo and upload once.
    try {
      await invalidateCachedHeadshot(effectiveAvatar);
      const uidFromRef = userRef.startsWith('auth_') ? userRef.slice(5) : null;
      const refreshed = await resolveUserHeadshotWithRemoteFallback(
        effectiveAvatar,
        uidFromRef,
      );
      if (refreshed.headshot) {
        batchHeadshot = refreshed.headshot;
        if (refreshed.avatar) effectiveAvatar = refreshed.avatar;
        uploadedUri = await uploadUserHeadshot(userRef, batchHeadshot);
      }
    } catch {
      // Best-effort recovery; hydrateHairCard handles missing remoteBase calmly.
    }
  }
  if (uploadedUri) {
    batchHeadshot = { ...batchHeadshot, remoteUri: uploadedUri };
  } else {
    // Never pass a stale unverified remoteUri down to hydrateHairCard.
    batchHeadshot = { ...batchHeadshot, remoteUri: null };
  }

  // Step (b): enqueue head_render ONLY for the chosen Q1 hair color across
  // HAIRSTYLE_CATALOG via hydrateHairCard (preserves R2/Supabase storage
  // helpers + headshot upload + cache/pending dedupe + auth gate).
  const combosAttempted: string[] = [];
  const combosQueued: string[] = [];
  const combosCompleted: string[] = [];
  const rendersByCombo: Record<string, HairCardRender> = {};

  await Promise.all(
    scopedCombos.map((item) =>
      hydrateHairCard(
        effectiveAvatar,
        userRef,
        item.styleId,
        item.color,
        batchHeadshot,
        onSettled,
      ),
    ),
  );
  for (const item of scopedCombos) {
    combosAttempted.push(item.combo);
    const state = peekHairCardRender(userRef, item.styleId, item.color);
    rendersByCombo[item.combo] = state;
    if (state.status === 'completed' && state.imageUri) {
      combosCompleted.push(item.combo);
    } else if (state.status === 'pending' && state.error?.startsWith('queued:')) {
      combosQueued.push(item.combo);
    }
  }

  const allFailed =
    !segmentQueued &&
    combosQueued.length === 0 &&
    combosCompleted.length === 0;

  return {
    segmentQueued,
    segmentJobId,
    alreadySegmented,
    targetColor,
    targetColors,
    combosAttempted,
    combosQueued,
    combosCompleted,
    rendersByCombo,
    allFailed,
  };
}
