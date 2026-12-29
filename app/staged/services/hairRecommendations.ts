/**
 * Face-shape hairstyle recommendation map (pure app-side catalog metadata).
 *
 * Maps each questionnaire `FaceShape` (`profiles.face_shape`) to an ordered,
 * deduplicated list of recommended hairstyle ids from the 25-style catalog
 * (`features/hairstyles/hairstyle_catalog.json` / `assets/catalog/hairstyle_catalog.json`).
 *
 * OUTFIT INVARIANT: pure static lookup — zero DB writes, zero worker changes,
 * zero coupling to outfitGen / outfit_render.
 */

import { isValidFaceShape, type FaceShape } from './hairQuestionnaire';

export const RECOMMENDED_BADGE_LABEL = 'Recommended';

/**
 * Recommended hairstyle ids per face shape, deduplicated and in badge order.
 *
 * Graphic guide mapping:
 * - Crew/Buzz Cut → crew_cut
 * - Undercut → under_cut
 * - Faux Hawk → faux_hawk
 * - Fringe Up / Side Fringe → fringe
 * - Quiff → quiff
 * - Pushed Back Long / Long Hair Pushed Back / Pushed Back / Side Parted Long → bro_flow
 * - Side Parted / Side Parted Short → side_part
 * - Slicked Back Side Part → slicked_back
 * - Long Fringes → curtains
 */
export const FACE_SHAPE_RECOMMENDATIONS: Readonly<
  Record<FaceShape, readonly string[]>
> = {
  oval: ['bro_flow', 'side_part', 'under_cut', 'fringe'],
  square: ['crew_cut', 'under_cut', 'faux_hawk', 'slicked_back'],
  oblong: ['side_part', 'crew_cut', 'fringe', 'curtains'],
  triangular: ['fringe', 'side_part', 'curtains'],
  round: ['faux_hawk', 'fringe', 'under_cut', 'quiff'],
  diamond: ['quiff', 'bro_flow', 'faux_hawk', 'curtains'],
  heart: ['curtains', 'bro_flow', 'under_cut'],
};

/**
 * Return the ordered list of recommended hairstyle ids for a given face shape.
 * Returns an empty list when no valid face shape is selected yet.
 */
export function getRecommendedHairstylesForFaceShape(
  faceShape: FaceShape | string | null | undefined,
): readonly string[] {
  if (!isValidFaceShape(faceShape)) return [];
  return FACE_SHAPE_RECOMMENDATIONS[faceShape];
}

/**
 * Return a lookup set of recommended hairstyle ids for a given face shape.
 * Returns an empty set when no valid face shape is selected yet.
 */
export function getRecommendedHairstyleSet(
  faceShape: FaceShape | string | null | undefined,
): ReadonlySet<string> {
  return new Set(getRecommendedHairstylesForFaceShape(faceShape));
}

/**
 * True when `styleId` is recommended for the user's selected `faceShape`.
 */
export function isHairstyleRecommendedForFaceShape(
  styleId: string,
  faceShape: FaceShape | string | null | undefined,
): boolean {
  if (!styleId || !isValidFaceShape(faceShape)) return false;
  return FACE_SHAPE_RECOMMENDATIONS[faceShape].includes(styleId);
}
