/**
 * Approach 2 — shared types (V2 Outfit-First Architecture).
 *
 * Authoritative contract between the secondary dev entry point
 * (EXPO_PUBLIC_DEV_ENTRY=approach2 / ApproachTwoLabScreen),
 * the Approach 2 Engine Server (approach2_engine/), and the
 * self-hosted Colab L4 worker (approach2_worker/).
 *
 * HARD RULE: Zero AI inference, weights, or secret API keys live in this app.
 */

export type CaptureSlotId = 'front' | 'right' | 'back' | 'left';

export interface CaptureSlotImage {
  slot: CaptureSlotId;
  /** Local file URI of the captured/picked image. */
  localUri: string;
  /** Optional remote URL after upload (may be null while local-only). */
  remoteUrl?: string | null;
  capturedAt: string;
}

/** User-supplied real-world measurements used to calibrate scale truth. */
export interface ScaleCalibration {
  /** Units: inches. */
  heightIn: number | null;
  /** Units: inches. */
  waistIn: number | null;
  /** Units: inches. */
  chestIn: number | null;
}

export interface CaptureBundle {
  subjectId: string;
  images: CaptureSlotImage[];
  calibration: ScaleCalibration;
  notes?: string;
}

/** Canonical garment layering slots (V2 §3 & §5C + Layer Expansion spec). */
export type GarmentSlot =
  | 'shoes'
  | 'bottom'
  | 'legwear'
  | 'base_layer'
  | 'inner_top'
  | 'mid_layer'
  | 'outerwear'
  | 'one_piece'
  | 'accessories'
  | 'watch';

export type FabricStretchClass = 'rigid' | 'low' | 'medium' | 'high';

export interface GarmentSpecsCm {
  chestCm?: number;
  waistCm?: number;
  hipCm?: number;
  shoulderCm?: number;
  sleeveCm?: number;
  bodyLengthCm?: number;
  inseamCm?: number;
  riseCm?: number;
  /** Fabric/insulation radial loft thickness added to underlying circumference (mm). */
  loftMm?: number;
  /** Garment digitization spec tier: 1=retail size chart, 2=flat-lay+ref card, 3=category prior. */
  specTier?: 1 | 2 | 3;
  confidence?: number;
}

/** First-class garment input for Outfit-First synthesis & Stacked Fit Engine. */
export interface GarmentItemInput {
  id: string;
  name?: string;
  imageUri: string;
  slot: GarmentSlot;
  sizeLabel: string;
  specsCm?: GarmentSpecsCm;
  fabricStretch?: FabricStretchClass;
  /** Optional garment category hint (e.g. 'tee', 'hoodie', 'jeans', 'jacket', 'shirt'). */
  category?: string;
  /** Optional photo source type ('flat-lay' | 'model'); defaults to 'flat-lay'. */
  source?: 'flat-lay' | 'model';
  /** Optional original un-cutout photo URI used when source === 'model'. */
  originalImageUri?: string;
}

export type TuckMode = 'untucked' | 'tucked' | 'french_tuck';
export type OuterwearClosure = 'open' | 'zipped' | 'buttoned';
export type SleeveStyle = 'full' | 'rolled';

export interface OutfitStylingFlags {
  tuckMode: TuckMode;
  outerwearClosure: OuterwearClosure;
  sleeveStyle: SleeveStyle;
}

export interface OutfitLayerSpec {
  garment_id: string;
  slot: GarmentSlot;
  z_index: number;
  size: string;
  garment_photo_type?: 'flat-lay' | 'model';
  garment_source_image_uri?: string;
  /** Optional hydrated garment payload for client/engine requests. */
  garment?: GarmentItemInput;
}

/** Persisted, deterministically cacheable multi-garment outfit graph (V2 §3). */
export interface OutfitSpec {
  outfit_id: string;
  avatar_id: string;
  layers: OutfitLayerSpec[];
  /** Optional P4 accessories applied via a single combined Qwen post-pass (not individual layers). */
  accessories?: OutfitLayerSpec[];
  styling: OutfitStylingFlags;
  cache_key: string;
}

/** Selectable self-hosted open-weight synthesis engines on Colab L4. */
export type EngineTrack =
  | 'track1_qwen'
  | 'track1_flux2_klein'
  | 'track2_dag'
  | 'track2_dag_fitdit'
  | 'track2_dag_fashn15'
  /** FASHN-only single-pass VTON — never escalates to Track-1 Qwen (v35 routing). */
  | 'track2_vton'
  | 'track2_vton_fashn15'
  | 'auto';

/** Mandatory Inter-Pass QA gate metrics (V2 §3B: IP-1, IP-2, IP-3). */
export interface InterPassQAMetrics {
  /** IP-1: ArcFace cosine similarity vs. Canonical Photo Twin (threshold >= 0.65). */
  ip1_arcface: number | null;
  /** IP-1: DWPose hand/wrist/head keypoint L2 drift % of body height (threshold <= 1.5%). */
  ip1_keypoint_drift_pct: number | null;
  /** IP-2: Protected non-mask region PSNR in dB (threshold >= 38.0 dB). */
  ip2_psnr_db: number | null;
  /** IP-2: Protected non-mask region L1 pixel diff (threshold <= 0.015). */
  ip2_l1: number | null;
  /** IP-3: Metric garment boundary error % vs. Stage 4b target (threshold <= 4.0%). */
  ip3_metric_boundary_pct: number | null;
  /** IP-3: Seam Sobel halo discontinuity score (lower is cleaner; threshold <= 0.35). */
  ip3_seam_halo_score: number | null;
  passed: boolean;
  retried?: boolean;
  escalated_to_track1?: boolean;
  warnings?: string[];
  pass_count?: number;
}

export type FitVerdict =
  | 'Too Tight'
  | 'Fitted'
  | 'Tailored'
  | 'Relaxed'
  | 'Oversized'
  | 'Unknown';

export interface LayerFitDelta {
  garment_id: string;
  name: string;
  slot: GarmentSlot;
  z_index: number;
  size: string;
  verdict: FitVerdict;
  /** Net ease in cm at the primary governing dimension (chest for tops/outer, waist for bottoms). */
  primary_ease_cm: number | null;
  /** Cumulative inner-layer circumference bulk added underneath this layer (cm). */
  inner_loft_added_cm: number;
  dimension_deltas_cm: Record<string, number>;
  notes: string[];
}

export interface StackedFitReport {
  outfit_id: string;
  overall_verdict: FitVerdict;
  layers: LayerFitDelta[];
  cross_layer_warnings: string[];
}

export interface Approach2MeasureResult {
  subjectId: string;
  measurementsCm: Record<string, number>;
  measurementsIn: Record<string, number>;
  pxPerCm: number | null;
  mode: 'M-Blind' | 'M-Calibrated';
  qaFlags: string[];
  method: string;
  raw?: unknown;
}

export interface Approach2AvatarResult {
  /** Persisted avatar ID if created via Engine Server. */
  avatarId?: string;
  /** URI of the photoreal avatar preview (image, not a 3D mesh). */
  previewUri: string | null;
  /** Structured size/geometry data for the person, as extracted (cm). */
  measurements: Record<string, number>;
  /** Provenance/method tag, e.g. 'mode3a-real-matte', 'mode3b-qwen-edit-2511'. */
  method: string;
  pxPerCm?: number | null;
  raw?: unknown;
}

export interface Approach2TryOnResult {
  /** URI of the composited try-on render (image). */
  renderUri: string | null;
  garmentSlots: string[];
  fidelityNotes?: string;
  outfitId?: string;
  cacheKey?: string;
  engineUsed?: EngineTrack | string;
  cacheHit?: boolean;
  fitReport?: StackedFitReport;
  interPassQa?: InterPassQAMetrics;
  latencyMs?: number;
  raw?: unknown;
}

/** Layer asset variant kind: v45 plain fallback vs v47 draped context-pair region. */
export type LayerAssetVariant = 'plain' | 'context';

/** Per-garment full-frame aligned RGBA layer asset keyed to one avatar (v45/v47). */
export interface AvatarLayerAsset {
  garmentId: string;
  slot: GarmentSlot;
  zIndex: number;
  uri: string;
  poseId?: string;
  variant?: LayerAssetVariant;
  renderedOver?: string[];
  cacheKey?: string;
  avatarHash?: string;
  sourceComboKey?: string | null;
  createdAt?: string | null;
  wrist?: 'left' | 'right';
  watchId?: string;
}

/** Status of one pipeline stage for harness display. */
export type StageStatus = 'idle' | 'running' | 'pass' | 'fail';

export interface Approach2StageState {
  id: 'capture' | 'measure' | 'avatar' | 'tryon';
  status: StageStatus;
  detail?: string;
  startedAt?: number;
  finishedAt?: number;
}

export type OutfitFixtureId = 'O1' | 'O2' | 'O3' | 'O4' | 'O5' | 'O6';

export interface OutfitFixturePreset {
  id: OutfitFixtureId;
  title: string;
  subtitle: string;
  stressTest: string;
  defaultStyling: OutfitStylingFlags;
  garments: GarmentItemInput[];
}
