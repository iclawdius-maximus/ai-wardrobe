import type { GarmentSlot } from '../../lib/approach2/types';

/** Onboarding slider stages S1..S5 (indices 0..4); S6 (Closet) replaces slider on graduation. */
export type OnboardingStageIndex = 0 | 1 | 2 | 3 | 4;

/** User-selectable garment slots in S3 (chips: Top | Bottom | Outerwear | Shoes | Legwear | Base Layer). */
export type UiGarmentSlot =
  | 'inner_top'
  | 'bottom'
  | 'outerwear'
  | 'shoes'
  | 'legwear'
  | 'base_layer';

export type GarmentPhotoSource = 'flat-lay' | 'model';

export interface AvatarProfile {
  avatarId: string;
  subjectId: string;
  /** Original uploaded front capture URL in captures/<id>/ */
  frontImageUrl: string;
  /** Local file URI fallback from capture */
  localFrontUri?: string;
  /** Rendered studio twin matte cutout URL returned by `avatar` job */
  avatarUri: string;
  pxPerCm: number;
  bodyHeightPx?: number;
  measurementsCm?: Record<string, number>;
  createdAt: string;
}

export interface DigitizedGarment {
  garmentId: string;
  name: string;
  slot: UiGarmentSlot;
  size: string;
  /** Optional garment category hint (e.g. 'skirt', 'midi_skirt', 'jeans', 'shorts'). */
  category?: string;
  source: GarmentPhotoSource;
  /** Resolved photo type returned by `garment_digitize` (falls back to `source`). */
  garmentPhotoType?: GarmentPhotoSource;
  /** Original uploaded photo URL */
  originalImageUri: string;
  /** Cleaned cutout URL returned by `garment_digitize` job */
  cutoutUri: string;
  specsCm?: Record<string, number>;
  createdAt: string;
}

export interface SavedOutfitAccessory {
  garmentId: string;
  slot: 'accessories';
  name?: string;
  category?: string;
  imageUri?: string;
}

export interface SavedOutfit {
  outfitId: string;
  avatarUri: string;
  renderUri: string;
  layerIds: string[];
  /** Optional P4 accessories applied via the single combined post-pass (not S3 garment chips). */
  accessories?: SavedOutfitAccessory[];
  engineUsed?: string;
  createdAt: string;
}

export interface BodyCaptureDraft {
  localUri: string;
  width?: number;
  height?: number;
}

export interface GarmentCaptureDraft {
  localUri: string;
  slot: UiGarmentSlot;
  size: string;
  source: GarmentPhotoSource;
  width?: number;
  height?: number;
}

export const SLOT_DISPLAY_LABEL: Record<UiGarmentSlot, string> = {
  inner_top: 'Top',
  bottom: 'Bottom',
  outerwear: 'Outerwear',
  shoes: 'Shoes',
  legwear: 'Legwear',
  base_layer: 'Base Layer',
};

export const SLOT_Z_INDEX: Record<GarmentSlot, number> = {
  shoes: 5,
  bottom: 10,
  legwear: 12,
  base_layer: 15,
  inner_top: 20,
  mid_layer: 25,
  outerwear: 30,
  one_piece: 20,
  accessories: 40,
};
