/**
 * Hair apply flow (Hairstyles v1, Plan B) — the Apply button's pipeline
 * side. Split from the picker screen so the render logic is testable and
 * the single-job contract is explicit:
 *
 *   ONE small head job per Apply: user's HEAD PLATE base × hairstyle ×
 *   colorway → new head plate artifact (+ composited preview). Cache key
 *   (user, hairstyle, color): a re-apply of the SAME triple skips the job
 *   entirely (instant favorite re-apply).
 *
 *   NO OUTFIT JOBS EVER: this module queues only `head_render`. It never
 *   calls runOutfitRenderStage, never writes garments/outfits, and never
 *   invalidates outfit renders — the BODY PLATE they were rendered against
 *   is untouched (spec decision 2). See HairInvariants.test.ts.
 *
 *   On completion the composed avatar (head plate over body plate) becomes
 *   visible in the Mirror/profile view via the updated profile head plate
 *   ref, and the outfitNotifications-pattern local notification
 *   ('Your new hairstyle is ready') fires — a guarded no-op until the
 *   native build with expo-notifications installs (same as outfit-gen).
 */

import { supabase } from '../../../lib/supabase';
import type { AvatarProfile } from '../types';
import { loadAvatarPlates, saveAvatarPlates, type AvatarPlates } from './hairSegmentation';
import {
  AUTH_REQUIRED_FOR_HEAD_RENDER,
  renderHeadWithSeamFallback,
  type HeadRenderResult,
} from './hairJobs';
import { isAuthenticatedHairRef, resolveHairUserId } from './hairPreferences';
import { scheduleHairReadyNotification } from './hairNotifications';

const HEAD_RENDER_JOB_TYPE = 'head_render';

export interface HairApplyParams {
  avatar: AvatarProfile | null;
  hairstyleId: string;
  hairColor: string;
  subjectId?: string | null;
  onStage?: (stage: string) => void;
}

export interface HairApplyResult extends HeadRenderResult {
  cacheHit: boolean;
}

/** Cache lookup is keyed on the marker row convention: avatar_id =
 * `hair_<userRef>_<style>_<color>` (truncated). Absent row = no cache. */
async function loadCachedHead(
  userRef: string,
  hairstyleId: string,
  hairColor: string,
): Promise<string | null> {
  try {
    const cacheKey = `hair_${userRef}_${hairstyleId}_${hairColor}`.slice(0, 80);
    const res = await supabase
      .from('profiles')
      .select('head_plate_uri')
      .eq('avatar_id', cacheKey)
      .maybeSingle();
    const data = res.data as { head_plate_uri?: string | null } | null;
    if (res.error || !data?.head_plate_uri) return null;
    return data.head_plate_uri;
  } catch {
    return null;
  }
}

export async function applyHairChoiceWithRender(
  params: HairApplyParams,
): Promise<HairApplyResult> {
  const { avatar, hairstyleId, hairColor, subjectId, onStage } = params;
  if (!avatar) throw new Error('NO_AVATAR');

  const userRef = await resolveHairUserId(subjectId);
  if (!isAuthenticatedHairRef(userRef)) {
    throw new Error(AUTH_REQUIRED_FOR_HEAD_RENDER);
  }
  const plates = await loadAvatarPlates(avatar.avatarId);
  if (!plates.platesSegmented || !plates.headPlateUri) {
    throw new Error('AVATAR_NOT_SEGMENTED');
  }

  // Cache check (instant favorite re-apply).
  const cacheKey = `hair_${userRef}_${hairstyleId}_${hairColor}`.slice(0, 80);
  const cached = await loadCachedHead(userRef, hairstyleId, hairColor);
  if (cached) {
    await persistActiveHead(avatar.avatarId, { headPlateUri: cached, bodyPlateUri: plates.bodyPlateUri, platesSegmented: true });
    void scheduleHairReadyNotification();
    return { headPlateUri: cached, compositeUri: null, seamPassed: true, retriedOnce: false, cacheHit: true };
  }

  // ONE head job (never an outfit job — spec decision 2).
  const result = await renderHeadWithSeamFallback(
    {
      userRef,
      avatarId: avatar.avatarId,
      headPlateUri: plates.headPlateUri,
      bodyPlateUri: plates.bodyPlateUri,
      hairstyleId,
      hairColor,
    },
    onStage,
  );

  await persistActiveHead(avatar.avatarId, {
    headPlateUri: result.headPlateUri,
    bodyPlateUri: plates.bodyPlateUri,
    platesSegmented: true,
  });
  // Cache marker row for the (user, hairstyle, color) triple.
  try {
    await supabase.from('profiles').upsert(
      {
        avatar_id: cacheKey,
        head_plate_uri: result.headPlateUri,
        plates_segmented: true,
        plates_segmented_at: new Date().toISOString(),
      },
      { onConflict: 'avatar_id' },
    );
  } catch (e) {
    console.warn('[hairApplyFlow] cache marker upsert failed (non-fatal):', e);
  }
  void scheduleHairReadyNotification();
  return { ...result, cacheHit: false };
}

async function persistActiveHead(avatarId: string, plates: AvatarPlates): Promise<void> {
  await saveAvatarPlates(avatarId, plates);
}

export { HEAD_RENDER_JOB_TYPE };
