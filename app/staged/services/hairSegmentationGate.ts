/**
 * Hairstyles APPLY-TIME segmentation queue (Hair v1.1 UX fix).
 *
 * UX FIX (J 2026-12-25 14:31): the picker NEVER gates on segmentation —
 * browsing is always served by the bundled catalog exemplars
 * (hairstyleAssetMap; zero network, zero Supabase to open). The one-time
 * plate split moved to APPLY time: when the user applies a hairstyle and
 * the avatar is not yet segmented, the segmentation job + head_render job
 * are queued TOGETHER through the same pipeline infra
 * (engine POST → approach2_jobs direct-enqueue fallback). Jobs may sit in
 * `queued` until an engine worker claims them — that is the documented
 * visible 'queued' state, NOT an error.
 *
 * Engine-offline rule: if BOTH admission endpoints are unreachable, the
 * enqueue throws → the picker keeps the saved preference and shows the
 * inline offline hint ('Render engine offline — your choice is saved and
 * will render when the engine is available'). Never an alert; never a
 * gate on the deck.
 *
 * OUTFIT INVARIANT (spec decision 2, unchanged): only
 * `avatar_plate_segmentation` + `head_render` job types are enqueued
 * here — never outfit_render/vton. Asserted by HairInvariants.test.ts.
 */

import type { AvatarProfile } from '../types';
import { AUTH_REQUIRED_FOR_HEAD_RENDER, enqueueHeadRenderJob } from './hairJobs';
import { isAuthenticatedHairRef } from './hairPreferences';
import {
  loadAvatarPlates,
  queueAvatarPlateSegmentation,
} from './hairSegmentation';

/** Queued-only outcome: no worker has picked the chain up yet. */
export interface HairQueuedResult {
  outcome: 'queued' | 'offline';
  segmentJobId: string | null;
  headJobId: string | null;
}

export const HAIR_APPLY_QUEUED_MESSAGE =
  "Queued — we'll notify you when your new hair is ready";
export const HAIR_APPLY_OFFLINE_MESSAGE =
  'Render engine offline — your choice is saved and will render when the engine is available';

/**
 * Apply-time job chain (Hair v1.1): when the avatar is already segmented,
 * enqueue the single `head_render` job directly (worker presence still
 * shows as queued until claimed). When NOT segmented, fire the one-time
 * `avatar_plate_segmentation` enqueue AND the `head_render` (head job
 * consumes the head plate the segmentation produces; both are plain
 * queued rows through the standard pipeline infra). No polling here —
 * the queued state is the user-visible outcome until a worker lands.
 * Throws only when job admission is fully unreachable (offline hint).
 */
export async function enqueueHairApplyJobs(
  avatar: AvatarProfile,
  hairstyleId: string,
  hairColor: string,
  userRef: string,
): Promise<HairQueuedResult> {
  if (!isAuthenticatedHairRef(userRef)) {
    console.warn(
      '[hairSegmentationGate] blocked apply-time hair jobs for non-auth user_ref:',
      userRef || '(empty)',
    );
    throw new Error(AUTH_REQUIRED_FOR_HEAD_RENDER);
  }
  const plates = await loadAvatarPlates(avatar.avatarId, userRef);
  if (plates.platesSegmented && plates.headPlateUri) {
    const headJobId = await enqueueHeadRenderJob({
      userRef,
      avatarId: avatar.avatarId,
      headPlateUri: plates.headPlateUri,
      bodyPlateUri: plates.bodyPlateUri,
      hairstyleId,
      hairColor,
    });
    return { outcome: 'queued', segmentJobId: null, headJobId };
  }

  // Unsegmented: queue the one-time plate split + the head render together.
  const plateScope = userRef
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '_')
    .slice(0, 64);
  const expectedHeadPlateUri = `r2://ai-wardrobe/plates/${plateScope}/head.png`;
  const seg = await queueAvatarPlateSegmentation(avatar, userRef);
  if (seg.alreadySegmented) {
    // Race: plates landed between the read and the queue call — head job
    // can already reference the produced plate (worker ordering not
    // required: the head worker resolves the avatar's current plate refs).
    const headJobId = await enqueueHeadRenderJob({
      userRef,
      avatarId: avatar.avatarId,
      headPlateUri: expectedHeadPlateUri,
      bodyPlateUri: null,
      hairstyleId,
      hairColor,
    });
    return { outcome: 'queued', segmentJobId: null, headJobId };
  }
  if (!seg.jobId) throw new Error('SEGMENT_ENQUEUE_FAILED');
  const headJobId = await enqueueHeadRenderJob({
    userRef,
    avatarId: avatar.avatarId,
    headPlateUri: expectedHeadPlateUri,
    bodyPlateUri: null,
    hairstyleId,
    hairColor,
  });
  return { outcome: 'queued', segmentJobId: seg.jobId, headJobId };
}
