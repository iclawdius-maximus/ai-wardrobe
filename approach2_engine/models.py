"""Pydantic v2 API schemas matching V2 §5A endpoints exactly."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

GarmentSlot = Literal[
    "shoes",
    "bottom",
    "legwear",
    "base_layer",
    "inner_top",
    "mid_layer",
    "outerwear",
    "one_piece",
    "accessories",
    "watch",
]
FabricStretch = Literal["rigid", "low", "medium", "high"]
TuckMode = Literal["untucked", "tucked", "french_tuck"]
OuterwearClosure = Literal["open", "zipped", "buttoned"]
SleeveStyle = Literal["full", "rolled"]
EngineTrack = Literal[
    "track1_qwen",
    "track1_flux2_klein",
    "track2_dag",
    "track2_dag_fitdit",
    "track2_dag_catvton",
    "track2_dag_fashn15",
    # track2_vton* = FASHN-only single-pass VTON; worker routing guarantees
    # allow_track1_escalation defaults False for these (never silently falls
    # back to Track-1 Qwen). J directive 2026-12-03: onboarding single-garment
    # renders must use the FASHN api model that satisfied the quality bar.
    "track2_vton",
    "track2_vton_fashn15",
    "auto",
]


class CaptureImageInput(BaseModel):
    slot: Literal["front", "right", "back", "left"]
    url: str


class CalibrationInput(BaseModel):
    height_in: Optional[float] = None
    waist_in: Optional[float] = None
    chest_in: Optional[float] = None


class MeasureRequest(BaseModel):
    subject_id: str
    images: List[CaptureImageInput] = Field(default_factory=list)
    calibration: CalibrationInput = Field(default_factory=CalibrationInput)
    silhouette_widths_px: Optional[Dict[str, float]] = None
    side_depths_px: Optional[Dict[str, float]] = None
    body_height_px: Optional[float] = None
    enqueue_colab_perception: bool = False


class BodyMeasurementProfile(BaseModel):
    subject_id: str
    mode: Literal["M-Blind", "M-Calibrated"]
    measurements_cm: Dict[str, float]
    measurements_in: Dict[str, float]
    px_per_cm: float
    qa_flags: List[str] = Field(default_factory=list)
    method: str = "ramanujan-ansur2-tape"
    job_id: Optional[str] = None


class AvatarRequest(BaseModel):
    subject_id: str
    front_image_url: Optional[str] = None
    mode: Literal["mode3a", "mode3b"] = "mode3a"
    # v69: photo polish toggle. Default True — L1 deterministic polish always
    # runs, plus the QA-gated generative polish (ArcFace identity gate) on the
    # mode3a path. App can send enhance_photo=false to ship the raw upload.
    enhance_photo: bool = True
    # v79 (J-approved experiments): polish variant directives.
    polish_experiment: Optional[str] = None  # None | "a2" | "b"
    ref_b_image_url: Optional[str] = None    # styled-target reference for exp B
    # v80 (J directive): verbatim prompt passthrough — the FULL unedited spec
    # text hits the model with zero translation/condensation.
    polish_prompt_override: Optional[str] = None
    polish_negative_override: Optional[str] = None
    # v81d (J Part 10): precision override for quantization-quality experiments.
    quant_mode: Optional[str] = None  # None | "nf4" | "int8" | "bf16"
    # v82 (J): generator selection for the L2 polish test.
    polish_backend: Optional[str] = None  # None(qwen) | "flux" | "instantid"
    # v88 (J 2026-12-23): test-batch QA bypass — ship the raw L2 generative
    # output unconditionally (measurement only, NEVER production).
    skip_l2_gates: Optional[bool] = None


class PrewarmRequest(BaseModel):
    subject_id: Optional[str] = None
    gpu_id: Optional[str] = None


class FanoutReconcileRequest(BaseModel):
    subject_id: Optional[str] = None
    job_id: Optional[str] = None


class FanoutReconcileResponse(BaseModel):
    ok: bool = True
    subject_id: Optional[str] = None
    advanced: int = 0
    promoted: int = 0
    reconciled_subjects: List[str] = Field(default_factory=list)


class CanonicalPhotoTwin(BaseModel):
    avatar_id: str
    subject_id: str
    mode: Literal["mode3a", "mode3b"]
    preview_uri: Optional[str] = None
    measurements_cm: Dict[str, float] = Field(default_factory=dict)
    px_per_cm: Optional[float] = None
    method: str
    job_id: Optional[str] = None
    estimated_sec: Optional[int] = None
    stage_estimates: Dict[str, int] = Field(default_factory=dict)


class GarmentSpecsCmInput(BaseModel):
    chestCm: Optional[float] = None
    waistCm: Optional[float] = None
    hipCm: Optional[float] = None
    shoulderCm: Optional[float] = None
    sleeveCm: Optional[float] = None
    bodyLengthCm: Optional[float] = None
    inseamCm: Optional[float] = None
    riseCm: Optional[float] = None
    loftMm: Optional[float] = None
    specTier: Optional[Literal[1, 2, 3]] = None
    confidence: Optional[float] = None


class GarmentDigitizeRequest(BaseModel):
    garment_id: Optional[str] = None
    subject_id: Optional[str] = None
    avatar_id: Optional[str] = None
    name: str = ""
    image_url: str
    slot: GarmentSlot
    size_label: str = "M"
    category: str = ""
    fabric_stretch: FabricStretch = "medium"
    specs_cm: Optional[Dict[str, float]] = None
    reference_card_px: Optional[float] = None
    garment_flat_px: Optional[Dict[str, float]] = None
    source: Optional[str] = "flat-lay"
    normalize_flatlay: bool = False


class GarmentDigitalTwin(BaseModel):
    garment_id: str
    name: str
    slot: GarmentSlot
    size_label: str
    category: str
    fabric_stretch: FabricStretch
    cutout_uri: str
    garment_photo_type: str = "flat-lay"
    original_image_uri: Optional[str] = None
    specs_cm: Dict[str, float]
    spec_tier: int
    confidence: float
    job_id: Optional[str] = None


class GarmentDigitizeAdmission(BaseModel):
    """Async admission response for POST /v2/garments/digitize (B2 / Spec §5).

    Returns immediately with `job_id`, `garment_id`, `estimated_sec`, and server-supplied
    `stage_estimates`. Carries additive backward-compatible metadata fields so existing
    callers inspecting `specs_cm` / `garment_photo_type` / `original_image_uri` remain intact.
    """

    job_id: str
    garment_id: str
    estimated_sec: int
    stage_estimates: Dict[str, int] = Field(default_factory=dict)
    status: str = "pending"
    stage: str = "queued"
    name: str = ""
    slot: GarmentSlot = "inner_top"
    size_label: str = "M"
    category: str = ""
    fabric_stretch: FabricStretch = "medium"
    cutout_uri: str = ""
    garment_photo_type: str = "flat-lay"
    original_image_uri: Optional[str] = None
    specs_cm: Dict[str, float] = Field(default_factory=dict)
    spec_tier: int = 3
    confidence: float = 0.60


class OutfitStylingInput(BaseModel):
    tuck_mode: TuckMode = "untucked"
    outerwear_closure: OuterwearClosure = "open"
    sleeve_style: SleeveStyle = "full"


class OutfitLayerInput(BaseModel):
    garment_id: str
    slot: GarmentSlot
    z_index: int = 20
    size: str = "M"
    image_uri: Optional[str] = None
    category: Optional[str] = None
    garment_photo_type: Optional[str] = None
    garment_source_image_uri: Optional[str] = None
    garment: Optional[Dict[str, Any]] = None


class OutfitCreateRequest(BaseModel):
    outfit_id: Optional[str] = None
    avatar_id: str
    pose_id: str = "neutral_standing"
    styling: OutfitStylingInput = Field(default_factory=OutfitStylingInput)
    layers: List[OutfitLayerInput]
    accessories: List[OutfitLayerInput] = Field(default_factory=list)
    body_measurements_cm: Optional[Dict[str, float]] = None


class LayerFitDeltaResponse(BaseModel):
    garment_id: str
    name: str
    slot: GarmentSlot
    z_index: int
    size: str
    verdict: str
    primary_ease_cm: Optional[float] = None
    inner_loft_added_cm: float = 0.0
    upper_arm_loft_added_cm: float = 0.0
    dimension_deltas_cm: Dict[str, float] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)


class StackedFitReportResponse(BaseModel):
    outfit_id: str
    overall_verdict: str
    layers: List[LayerFitDeltaResponse]
    cross_layer_warnings: List[str] = Field(default_factory=list)


class OutfitSpecResponse(BaseModel):
    outfit_id: str
    avatar_id: str
    cache_key: str
    styling: OutfitStylingInput
    layers: List[OutfitLayerInput]
    accessories: List[OutfitLayerInput] = Field(default_factory=list)
    compiled_plan: Dict[str, Any]
    fit_report: StackedFitReportResponse
    cached_renders: List[Dict[str, Any]] = Field(default_factory=list)


class OutfitRenderRequest(BaseModel):
    engine: EngineTrack = "track1_qwen"
    pose_id: Optional[str] = None
    force_rerender: bool = False
    seed: int = 42


class OutfitRenderResponse(BaseModel):
    outfit_id: str
    cache_key: str
    engine: str
    cache_hit: bool
    render_uri: Optional[str] = None
    job_id: Optional[str] = None
    inter_pass_qa: Optional[Dict[str, Any]] = None


class JobStatusResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    stage: str
    engine: Optional[str] = None
    render_uri: Optional[str] = None
    cutout_uri: Optional[str] = None
    inter_pass_qa: Dict[str, Any] = Field(default_factory=dict)
    result: Dict[str, Any] = Field(default_factory=dict)
    stage_history: List[Dict[str, Any]] = Field(default_factory=list)
    stage_estimates: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None


LayerAssetVariant = Literal["plain", "context"]


class AvatarLayerAsset(BaseModel):
    garment_id: str
    slot: str
    z_index: int
    uri: str
    pose_id: str = "neutral_standing"
    variant: LayerAssetVariant = "plain"
    rendered_over: List[str] = Field(default_factory=list)
    cache_key: Optional[str] = None
    avatar_hash: Optional[str] = None
    source_combo_key: Optional[str] = None
    created_at: Optional[str] = None


class AvatarLayersResponse(BaseModel):
    avatar_id: str
    avatar_hash: str
    pose_id: str = "neutral_standing"
    layers: List[AvatarLayerAsset] = Field(default_factory=list)


class PoseCatalogItem(BaseModel):
    pose_id: str
    label: str
    description: str
    active: bool
    is_neutral: bool
    rollout: str
    arcface_min_cosine: float


class PoseCatalogResponse(BaseModel):
    poses: List[PoseCatalogItem] = Field(default_factory=list)


class AvatarPoseItem(BaseModel):
    avatar_id: str
    pose_id: str
    label: str
    status: str
    image_uri: Optional[str] = None
    job_id: Optional[str] = None
    arcface_cosine: Optional[float] = None
    body_height_px: Optional[float] = None
    error: Optional[str] = None


class AvatarPosesResponse(BaseModel):
    avatar_id: str
    poses: List[AvatarPoseItem] = Field(default_factory=list)


class AvatarPoseEnqueueResponse(BaseModel):
    avatar_id: str
    pose_id: str
    status: str
    cache_hit: bool = False
    image_uri: Optional[str] = None
    job_id: Optional[str] = None


class SubjectJobItem(BaseModel):
    id: str
    job_type: str
    title: str
    status: str
    stage: str
    pose_id: Optional[str] = None
    garment_id: Optional[str] = None
    engine: Optional[str] = None
    render_uri: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    error: Optional[str] = None


class SubjectJobsResponse(BaseModel):
    subject_id: str
    jobs: List[SubjectJobItem] = Field(default_factory=list)


# --- Hair v1.2 (2026-12-25): plate segmentation + head render admission ---


class PlateSegmentationRequest(BaseModel):
    """POST /v2/avatar/{avatar_id}/plates body (hairSegmentation.ts contract)."""

    user_ref: str = ""
    avatar_id: str = ""
    subject_id: Optional[str] = None
    source_image_uri: str
    outputs: Optional[Dict[str, Any]] = None


class PlateSegmentationAdmission(BaseModel):
    avatar_id: str
    job_id: str
    status: str = "pending"
    estimated_sec: int = 90


class HeadRenderRequest(BaseModel):
    """POST /v2/avatar/{avatar_id}/head body (hairJobs.ts runForRequest contract).
    Headshot-only conditioning (exemplar style references removed)."""

    user_ref: str = ""
    avatar_id: str = ""
    base_head_plate_uri: str
    body_plate_uri: Optional[str] = None
    hairstyle_id: str
    hair_color: str = "black"
    seam_check: bool = True


class HeadRenderAdmission(BaseModel):
    avatar_id: str
    job_id: str
    status: str = "pending"
    hairstyle_id: str
    hair_color: str
    estimated_sec: int = 90


# --- Watches v1 ---

WatchWristSide = Literal["left", "right"]


class WatchPlateSegmentationRequest(BaseModel):
    """POST /v2/avatar/{avatar_id}/watches/plate body (watchSegmentation.ts contract)."""

    user_ref: str = ""
    avatar_id: str = ""
    subject_id: Optional[str] = None
    watch_id: str
    source_image_uri: str
    watch_style_id: Optional[str] = "custom_upload"
    case_mm: float = Field(default=40.0, ge=26.0, le=52.0)
    outputs: Optional[Dict[str, Any]] = None


class WatchPlateSegmentationAdmission(BaseModel):
    avatar_id: str
    watch_id: str
    job_id: str
    status: str = "pending"
    estimated_sec: int = 90


class WatchRenderRequest(BaseModel):
    """POST /v2/avatar/{avatar_id}/watches/render body (watchJobs.ts contract)."""

    user_ref: str = ""
    avatar_id: str = ""
    subject_id: Optional[str] = None
    watch_id: str
    watch_plate_uri: str
    base_avatar_uri: str
    pose_id: str = "wrist_show"
    wrist: WatchWristSide = "left"
    watch_style_id: Optional[str] = "custom_upload"
    case_mm: float = Field(default=40.0, ge=26.0, le=52.0)
    seam_check: bool = True
    seed: int = 42


class WatchRenderAdmission(BaseModel):
    avatar_id: str
    watch_id: str
    pose_id: str
    wrist: WatchWristSide
    job_id: str
    status: str = "pending"
    estimated_sec: int = 90
