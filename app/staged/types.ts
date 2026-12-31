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

/**
 * Style grammar (style feature pending — see outfitsGen.ts
 * STYLE INTEGRATION POINT). Shape intentionally loose until the style
 * system lands; the catalog YAMLs under styles/catalog/styles/ define
 * attr_rules / harmony_weights that will be projected into this contract.
 */
export interface StyleGrammar {
  styleId: string;
  /** e.g. 0..5 formality center from the style spec. */
  formalityCenter?: number;
  /** Slot-level attribute boosts keyed by slot id. */
  pushIn?: Record<string, number>;
  /** Slot-level attribute suppressions keyed by slot id. */
  pushOut?: Record<string, number>;
}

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

export interface StageHistoryEntry {
  stage: string;
  seconds: number;
  skipped?: boolean;
}

export interface LiveJobProgress {
  jobId: string;
  status: string;
  stage: string;
  elapsedSec: number;
  estimatedSec?: number;
  stageEstimates?: Record<string, number>;
  stageHistory?: StageHistoryEntry[];
  cutoutUri?: string | null;
  retrying?: boolean;
  retryStage?: string | null;
  hasPolled: boolean;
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
  /** True when garment cutout is usable in Closet while enrich/pose fan-out finishes in background. */
  enhancing?: boolean;
  /** Owning `garment_digitize` job_id used to clear `enhancing` chip once background enrich finishes. */
  digitizeJobId?: string | null;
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
  /** Optional garment category hint (e.g. 'boots', 'sneakers', 'heels', 'sandals', 'flats'). */
  category?: string;
  width?: number;
  height?: number;
}

/** Canonical footwear subtype hints matching approach2_worker/zindex_compiler.py SHOE_SUBTYPE_PROMPT_HINTS. */
export type ShoeCategoryHint = 'boots' | 'sneakers' | 'heels' | 'sandals' | 'flats';

export const SHOE_CATEGORY_OPTIONS: readonly { value: ShoeCategoryHint; label: string }[] = [
  { value: 'boots', label: 'Boots' },
  { value: 'sneakers', label: 'Sneakers' },
  { value: 'heels', label: 'Heels' },
  { value: 'sandals', label: 'Sandals' },
  { value: 'flats', label: 'Flats' },
] as const;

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
  watch: 45,
};

/** P1/P2 Pose Catalog IDs (mirrors `approach2_worker/poses.py`). */
export type PoseId = 'neutral_standing' | 'three_quarter_turn' | 'hand_on_hip' | 'wrist_show';

export const NEUTRAL_POSE_ID: PoseId = 'neutral_standing';

export interface PoseCatalogEntry {
  poseId: PoseId;
  label: string;
  isNeutral: boolean;
}

export const P1_POSE_CATALOG: readonly PoseCatalogEntry[] = [
  { poseId: 'neutral_standing', label: 'Neutral', isNeutral: true },
  { poseId: 'three_quarter_turn', label: '3/4 Turn', isNeutral: false },
  { poseId: 'hand_on_hip', label: 'Hand on Hip', isNeutral: false },
  { poseId: 'wrist_show', label: 'Wrist Show', isNeutral: false },
] as const;

export interface AvatarPoseSummary {
  avatarId: string;
  poseId: PoseId | string;
  label: string;
  status: string;
  imageUri?: string | null;
  jobId?: string | null;
  error?: string | null;
}

export type QueueJobStatus = 'pending' | 'running' | 'complete' | 'failed';

export interface QueueJobItem {
  id: string;
  jobType: string;
  title: string;
  status: QueueJobStatus;
  stage: string;
  poseId?: string | null;
  garmentId?: string | null;
  engine?: string | null;
  renderUri?: string | null;
  createdAt?: string | null;
  updatedAt?: string | null;
  error?: string | null;
}
