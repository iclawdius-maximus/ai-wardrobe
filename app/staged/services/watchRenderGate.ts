/**
 * Explicit Watch Render Gate (Watches v1) — mirrors `app/staged/services/hairRenderGate.ts`.
 *
 * TRIGGER & VISIBILITY CONTRACT:
 *   1. NO AUTOMATIC GPU TRIGGERS on screen open, mount, or scroll. Browsing
 *      Watches performs READ-ONLY hydration via `probeWatchCards` /
 *      `getWatchCardRender` only.
 *   2. EXPLICIT USER TAP REQUIRED ("Try on wrist" / "Generate watch preview"):
 *      - Hard `auth_` check (`AUTH_REQUIRED_FOR_WATCH_RENDER`).
 *      - Session-scoped concurrent tap dedupe per `(userRef|avatarId|watchId|poseId|wrist)`.
 *      - Lazily ensures `wrist_show` avatar pose (if missing), watch plate
 *        segmentation (if missing), and enqueues ONE `watch_render`.
 *   3. OUTFIT INVARIANT: zero coupling to `outfitGen` or `outfit_render`.
 */

import type { AvatarProfile, PoseId } from '../types';
import { isAuthenticatedHairRef } from './hairPreferences';
import {
  ensureWatchAvatarPose,
} from './watchApplyFlow';
import {
  getWatchCardRender,
  hydrateWatchCard,
  peekWatchCardRender,
  registerWatchSessionResetListener,
  type WatchCardRender,
} from './watchCardHydration';
import {
  AUTH_REQUIRED_FOR_WATCH_RENDER,
  type WatchWristSide,
} from './watchJobs';
import {
  AUTH_REQUIRED_FOR_WATCH_SEGMENTATION,
  ensureWatchPlateSegmented,
} from './watchSegmentation';

export const WATCH_TRY_ON_BUTTON_LABEL = 'Try on wrist';
export const WATCH_GENERATE_PENDING_LABEL = 'Generating watch preview…';

const inflightWatchTriggers = new Map<string, Promise<WatchRenderGateTriggerResult>>();

registerWatchSessionResetListener(() => {
  inflightWatchTriggers.clear();
});

export interface WatchButtonVisibilityInput {
  authLoading: boolean;
  authUid: string | null | undefined;
  initialProbeDone: boolean;
  hasAvatar: boolean;
  hasWatchPhoto: boolean;
  isCompleted: boolean;
}

/**
 * Pure visibility predicate for the explicit "Try on wrist" CTA.
 */
export function shouldShowWatchTryOnButton(
  input: WatchButtonVisibilityInput,
): boolean {
  if (input.authLoading) return false;
  if (!input.authUid || !input.authUid.trim()) return false;
  if (!input.initialProbeDone) return false;
  if (!input.hasAvatar) return false;
  if (!input.hasWatchPhoto) return false;
  return !input.isCompleted;
}

/**
 * READ-ONLY probe across watch items on screen mount/scroll — NEVER enqueues
 * GPU jobs or uploads photos.
 */
export async function probeWatchCards(
  userRef: string,
  items: Array<{ watchId: string; poseId?: string; wrist?: WatchWristSide }>,
): Promise<Record<string, WatchCardRender>> {
  if (!isAuthenticatedHairRef(userRef)) {
    return {};
  }
  const results = await Promise.all(
    items.map(async (it): Promise<[string, WatchCardRender]> => {
      const poseId = it.poseId || 'wrist_show';
      const wrist: WatchWristSide = it.wrist === 'right' ? 'right' : 'left';
      const mapKey = `${it.watchId}@${poseId}_${wrist}`;
      try {
        const render = await getWatchCardRender(userRef, it.watchId, poseId, wrist);
        return [mapKey, render];
      } catch {
        return [mapKey, { status: 'pending', imageUri: null, error: null }];
      }
    }),
  );
  const out: Record<string, WatchCardRender> = {};
  for (const [k, v] of results) {
    out[k] = v;
  }
  return out;
}

export interface TriggerWatchPreviewParams {
  avatar: AvatarProfile | null;
  userRef: string;
  watchId: string;
  sourceImageUri: string;
  poseId?: PoseId | string;
  wrist?: WatchWristSide;
  watchStyleId?: string;
  caseMm?: number;
  onStage?: (stage: string) => void;
  onSettled?: (watchId: string, poseId: string, wrist: WatchWristSide) => void;
}

export interface WatchRenderGateTriggerResult {
  watchId: string;
  poseId: string;
  wrist: WatchWristSide;
  render: WatchCardRender;
  queued: boolean;
  completed: boolean;
}

/**
 * Explicit user-tap entry point ("Try on wrist" / "Generate watch preview").
 * Enforces hard `auth_` gate and session-scoped concurrent tap dedupe.
 */
export async function triggerWatchPreviewGeneration(
  params: TriggerWatchPreviewParams,
): Promise<WatchRenderGateTriggerResult> {
  const { avatar, userRef, watchId } = params;
  if (!isAuthenticatedHairRef(userRef)) {
    console.warn(
      '[watchRenderGate] blocked watch preview for non-auth user_ref:',
      userRef || '(empty)',
    );
    throw new Error(AUTH_REQUIRED_FOR_WATCH_RENDER);
  }
  if (!avatar) {
    throw new Error('NO_AVATAR');
  }
  if (!watchId.trim()) {
    throw new Error('WATCH_ID_REQUIRED');
  }

  const poseId = String(params.poseId || 'wrist_show').trim() || 'wrist_show';
  const wrist: WatchWristSide = params.wrist === 'right' ? 'right' : 'left';
  const triggerKey = `${userRef}|${avatar.avatarId}|${watchId}|${poseId}|${wrist}`;
  const active = inflightWatchTriggers.get(triggerKey);
  if (active) {
    return active;
  }

  const promise = runTriggerWatchPreview(params, avatar, userRef, poseId, wrist).finally(
    () => {
      if (inflightWatchTriggers.get(triggerKey) === promise) {
        inflightWatchTriggers.delete(triggerKey);
      }
    },
  );
  inflightWatchTriggers.set(triggerKey, promise);
  return promise;
}

async function runTriggerWatchPreview(
  params: TriggerWatchPreviewParams,
  avatar: AvatarProfile,
  userRef: string,
  poseId: string,
  wrist: WatchWristSide,
): Promise<WatchRenderGateTriggerResult> {
  const { watchId, sourceImageUri, onStage, onSettled } = params;

  const existing = await getWatchCardRender(userRef, watchId, poseId, wrist);
  if (existing.status === 'completed' && existing.imageUri) {
    onSettled?.(watchId, poseId, wrist);
    return {
      watchId,
      poseId,
      wrist,
      render: existing,
      queued: false,
      completed: true,
    };
  }

  let plateUri: string;
  try {
    const plate = await ensureWatchPlateSegmented(
      {
        avatar,
        userRef,
        watchId,
        sourceImageUri,
        watchStyleId: params.watchStyleId,
        caseMm: params.caseMm,
      },
      onStage,
    );
    plateUri = plate.watchPlateUri;
  } catch (err) {
    const msg = String((err as Error)?.message ?? err);
    if (msg === AUTH_REQUIRED_FOR_WATCH_SEGMENTATION) {
      throw err;
    }
    throw err;
  }

  const baseAvatarUri = await ensureWatchAvatarPose(avatar, poseId, onStage);

  await hydrateWatchCard({
    avatar,
    userRef,
    watchId,
    watchPlateUri: plateUri,
    baseAvatarUri,
    poseId,
    wrist,
    watchStyleId: params.watchStyleId,
    caseMm: params.caseMm,
    onSettled,
  });

  const state = peekWatchCardRender(userRef, watchId, poseId, wrist);
  const completed = state.status === 'completed' && Boolean(state.imageUri);
  const queued =
    !completed && state.status === 'pending' && Boolean(state.error?.startsWith('queued:'));
  return {
    watchId,
    poseId,
    wrist,
    render: state,
    queued,
    completed,
  };
}
