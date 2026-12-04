"""Track 2 Backup — Deterministic Occlusion-Aware Multi-Pass VTON DAG (V2 §1, §2, §3B + v34).

Compiles any 1–4 garment OutfitSpec via `zindex_compiler.py`, builds deterministic
metric & occlusion masks via `metric_fit_guide.py` (including tuck-aware pass-order
inversion with waistband-override pixel-lock AND split-lapel hollow-center open-jacket
masks), runs selectable single-pass open-weight VTON models (`fashn-AI/fashn-vton-1.5`,
`zhengchong/CatVTON`, or `BoyuanJiang/FitDiT`), applies TASK 1 45px mask clamp +
neck-aware pixel-lock, and enforces ALL current Inter-Pass QA gates (IP-1, IP-2, IP-3,
IP-4 vertical proportions, and IP-5 geometric garment fit) so Track 1 and Track 2 are
measured by the exact same standard.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label

from .config import DEFAULT_RENDER_HEIGHT, DEFAULT_RENDER_WIDTH, MODEL_IDS
from .inter_pass_qa import (
    IP4Result,
    IP5Result,
    InnerLayerPreservationResult,
    InterPassQAReport,
    cosine_similarity,
    evaluate_inner_layer_preservation,
    evaluate_inter_pass_gates,
    evaluate_ip1_identity_anatomy,
    evaluate_ip2_occlusion_preservation,
    evaluate_ip3_boundary_coherence,
    evaluate_ip4_vertical_proportions,
    evaluate_ip5_garment_fit,
)
from .metric_fit_guide import (
    BodyLandmarksPx,
    GeneratedPassMask,
    build_mask_for_pass,
    derive_keyed_fit_deltas,
    landmarks_from_keypoints,
)
from .perception import (
    SEGFORMER_DRESS,
    SEGFORMER_PANTS,
    SEGFORMER_SKIRT,
    SEGFORMER_UPPER_CLOTHES,
    PerceptionBundle,
    PerceptionSuite,
)
from .pixel_lock import apply_pixel_lock
from .track1_synth import (
    Track1QwenEngine,
    _clamp_garment_mask_to_avatar,
    _pillarbox_avatar,
    _unpad_keypoints_to_source,
)
from .vram_manager import VRAMResidencyManager
from .zindex_compiler import CompiledOutfitPlan, CompiledPass, compile_outfit_plan

Track2BackendName = str  # 'fitdit' | 'catvton' | 'fashn15'

_MODEL_PHOTO_ALIASES = frozenset({"model", "worn", "on-model", "on_model", "person"})
_FLATLAY_PHOTO_ALIASES = frozenset({"flat-lay", "flat_lay", "flatlay", "flat"})


def normalize_garment_photo_type(raw: Any) -> str:
    """Sanitize garment photo type to FASHN v1.5's Literal['model', 'flat-lay'].

    Accepts 'model'/'worn' aliases -> 'model'; defaults missing/unknown to 'flat-lay'
    so flat-lay renders stay bit-identical to pre-v36 behavior.
    """
    val = str(raw or "").strip().lower()
    if val in _MODEL_PHOTO_ALIASES:
        return "model"
    if val in _FLATLAY_PHOTO_ALIASES:
        return "flat-lay"
    return "flat-lay"


def resolve_layer_garment_photo_type(layer: Optional[Dict[str, Any]]) -> str:
    """Resolve per-layer garment_photo_type from top-level or nested garment dict."""
    if not isinstance(layer, dict):
        return "flat-lay"
    garment = layer.get("garment")
    garment_dict = garment if isinstance(garment, dict) else {}
    for candidate in (
        layer.get("garment_photo_type"),
        layer.get("source"),
        garment_dict.get("garment_photo_type"),
        garment_dict.get("source"),
    ):
        if candidate is not None and str(candidate).strip():
            return normalize_garment_photo_type(candidate)
    return "flat-lay"


def resolve_layer_source_image_uri(layer: Optional[Dict[str, Any]]) -> Optional[str]:
    """Resolve original pre-cutout garment photo URI from layer or nested garment dict."""
    if not isinstance(layer, dict):
        return None
    garment = layer.get("garment")
    garment_dict = garment if isinstance(garment, dict) else {}
    for candidate in (
        layer.get("garment_source_image_uri"),
        layer.get("original_image_uri"),
        garment_dict.get("garment_source_image_uri"),
        garment_dict.get("original_image_uri"),
        garment_dict.get("originalImageUri"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


@dataclass
class Track2DAGResult:
    render_rgb: np.ndarray
    engine_used: str
    backend: str
    compiled_plan: Dict[str, Any]
    pass_telemetry: List[Dict[str, Any]] = field(default_factory=list)
    inter_pass_qa: Dict[str, Any] = field(default_factory=dict)
    retried: bool = False
    escalated_to_track1: bool = False
    latency_sec: float = 0.0
    debug_frames: Dict[str, np.ndarray] = field(default_factory=dict)


def _has_nonempty_file(path: str) -> bool:
    """Return True only when `path` exists as a regular file with size > 0."""
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _extract_slot_garment_mask(
    perc: PerceptionBundle,
    slot: str,
    clamped_garment_mask: np.ndarray,
    fallback_edit_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract the applied garment mask for a specific slot from a completed/candidate pass.

    Restricts SegFormer-Clothes parsing to the classes belonging to `slot` intersected
    with the 45px-clamped avatar garment mask so multi-pass masks stay cleanly separated
    (e.g., pass-2 tee mask excludes pass-1 jeans).
    """
    clamped_f = np.clip(clamped_garment_mask.astype(np.float32), 0.0, 1.0)
    parsing = getattr(perc, "parsing_map", None)
    if parsing is not None and parsing.shape[:2] == clamped_f.shape[:2]:
        if slot == "bottom":
            slot_classes = (SEGFORMER_PANTS, SEGFORMER_SKIRT)
        elif slot in ("inner_top", "mid_layer", "outerwear"):
            slot_classes = (SEGFORMER_UPPER_CLOTHES, SEGFORMER_DRESS)
        else:
            slot_classes = (
                SEGFORMER_UPPER_CLOTHES,
                SEGFORMER_DRESS,
                SEGFORMER_PANTS,
                SEGFORMER_SKIRT,
            )
        cls_mask = np.isin(parsing, slot_classes).astype(np.float32) * clamped_f
        if np.any(cls_mask > 0.5):
            return cls_mask

    if fallback_edit_mask is not None and fallback_edit_mask.shape[:2] == clamped_f.shape[:2]:
        fb = clamped_f * (fallback_edit_mask > 0.5).astype(np.float32)
        if np.any(fb > 0.5):
            return fb
    return clamped_f


def _cleanup_carried_garment_mask(
    mask: np.ndarray,
    slot: str,
    landmarks: BodyLandmarksPx,
    *,
    neck_mask: Optional[np.ndarray] = None,
    min_area_ratio: float = 0.15,
    neck_top_margin_px: int = 4,
) -> np.ndarray:
    """Clean a carried-forward garment mask (v42) before storing in `prior_pass_masks`.

    1. Clips the top at `neck_base_y - neck_top_margin_px` (using `neck_mask` bottom
       when present, else `landmarks.shoulder_y`) so tee/garment pixels never extend
       into the neck band.
    2. Connected-components the binary mask (8-connected) and retains only components
       whose area is >= `min_area_ratio` (default 15%) of the largest component AND
       whose centroid y falls within the slot's anatomical vertical band:
         - inner_top / mid_layer: `[shoulder_y, hip_y]`
         - bottom: `[waist_y, ankle_y]`
         - one_piece / outerwear / other: `[shoulder_y, ankle_y]`

    Deterministic (no RNG).
    """
    mask_f = np.clip(mask.astype(np.float32), 0.0, 1.0).copy()
    h, w = mask_f.shape[:2]
    if not np.any(mask_f > 0.5):
        return np.zeros((h, w), dtype=np.float32)

    if neck_mask is not None and neck_mask.shape[:2] == (h, w) and np.any(neck_mask > 0.5):
        neck_base_y = int(np.where(neck_mask > 0.5)[0].max())
    else:
        neck_base_y = int(landmarks.shoulder_y)
    clip_top_y = max(0, min(h, neck_base_y - max(0, int(neck_top_margin_px))))
    if clip_top_y > 0:
        mask_f[:clip_top_y, :] = 0.0

    binary = mask_f > 0.5
    if not np.any(binary):
        return np.zeros((h, w), dtype=np.float32)

    if slot == "bottom":
        band_min_y = float(min(landmarks.waist_y, landmarks.ankle_y))
        band_max_y = float(max(landmarks.waist_y, landmarks.ankle_y))
    elif slot in ("inner_top", "mid_layer"):
        band_min_y = float(min(landmarks.shoulder_y, landmarks.hip_y))
        band_max_y = float(max(landmarks.shoulder_y, landmarks.hip_y))
    else:
        band_min_y = float(min(landmarks.shoulder_y, landmarks.ankle_y))
        band_max_y = float(max(landmarks.shoulder_y, landmarks.ankle_y))

    labeled, num_features = cc_label(binary, structure=np.ones((3, 3), dtype=np.int32))
    if num_features == 0:
        return np.zeros((h, w), dtype=np.float32)

    comp_stats: List[Tuple[int, int, float]] = []
    max_area = 0
    for cid in range(1, num_features + 1):
        ys = np.where(labeled == cid)[0]
        area = int(ys.size)
        if area <= 0:
            continue
        if area > max_area:
            max_area = area
        comp_stats.append((cid, area, float(ys.mean())))

    if max_area <= 0:
        return np.zeros((h, w), dtype=np.float32)

    min_area = float(min_area_ratio) * float(max_area)
    kept = np.zeros((h, w), dtype=bool)
    for cid, area, centroid_y in comp_stats:
        if float(area) >= min_area and (band_min_y <= centroid_y <= band_max_y):
            kept |= labeled == cid

    if not np.any(kept):
        return np.zeros((h, w), dtype=np.float32)
    return np.where(kept, mask_f, 0.0).astype(np.float32)


def _build_open_outerwear_corridor_mask(
    pass_mask: GeneratedPassMask,
    height: int,
    width: int,
    *,
    include_center_neck_v: bool = True,
    prior_inner_top_mask: Optional[np.ndarray] = None,
    tee_dilate_px: int = 14,
    tee_feather_px: int = 6,
    neck_mask: Optional[np.ndarray] = None,
    neck_dilate_px: int = 6,
    parsed_coat_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Build float32 [H, W] central hollow corridor protection mask (1.0 = preserve inner layer).

    Reuses the deterministic split-lapel corridor bounds already computed by
    `build_split_lapel_open_outerwear_mask`. When `prior_inner_top_mask` is supplied (v42),
    intersects the geometric corridor with a feathered dilation (`tee_dilate_px`,
    `tee_feather_px`) of the ACTUAL rendered inner-top mask so non-tee corridor gaps can
    be painted by the coat/lapels instead of freezing stale lining/background pixels.
    When `neck_mask` is supplied (v42), strictly subtracts the dilated neck band
    (`neck_dilate_px`) so coat collars paint cleanly over neck edges and nothing is frozen
    inside the neck. Returns None for closed (zipped/buttoned) outerwear strategies.
    """
    meta = pass_mask.metadata or {}
    if meta.get("strategy") != "split_lapel_hollow_center":
        return None

    corridor_left = int(meta.get("corridor_left", 0))
    corridor_right = int(meta.get("corridor_right", 0))
    core_left = int(meta.get("core_left", corridor_left))
    core_right = int(meta.get("core_right", corridor_right))
    collar_top_y = int(meta.get("collar_top_y", pass_mask.target_bounds.top_y))
    feather_px = int(meta.get("feather_px", 18))
    top_y = max(0, int(pass_mask.target_bounds.top_y))
    bottom_y = min(height - 1, int(pass_mask.target_bounds.bottom_y))

    if corridor_right <= corridor_left or bottom_y <= top_y:
        return None

    corridor_w = corridor_right - corridor_left
    # Cap lapel feather relative to corridor width so small canvases / narrow torsos
    # never collapse the protected inner-tee core.
    eff_feather = min(max(0, feather_px), max(2, corridor_w // 3))

    raw = np.zeros((height, width), dtype=np.float32)
    raw[collar_top_y : bottom_y + 1, corridor_left:corridor_right] = 1.0

    # Taper center-neck V opening above collar_top_y so an open coat collar sits
    # on the left/right sides of the neck instead of hallucinating a high sweater collar.
    if include_center_neck_v and collar_top_y > top_y:
        cx = 0.5 * (corridor_left + corridor_right)
        neck_half_w = max(4, int(round(corridor_w * 0.375)))
        nl = max(0, int(round(cx - neck_half_w)))
        nr = min(width, int(round(cx + neck_half_w)))
        if nr > nl:
            raw[top_y:collar_top_y, nl:nr] = 1.0

    if eff_feather > 0:
        sigma = max(0.5, min(eff_feather, 24) / 3.0)
        corridor = np.clip(gaussian_filter(raw, sigma=sigma), 0.0, 1.0).astype(np.float32)
    else:
        corridor = raw

    # Pin the hard inner core strictly to 1.0 (matches build_split_lapel_open_outerwear_mask,
    # scaled safely when eff_feather < feather_px).
    inset = min(max(1, eff_feather // 2), max(1, corridor_w // 4))
    pin_left = min(core_left, corridor_left + inset)
    pin_right = max(core_right, corridor_right - inset)
    if pin_right > pin_left and bottom_y >= collar_top_y:
        corridor[collar_top_y : bottom_y + 1, pin_left:pin_right] = 1.0

    # v42 Fix 1: Corridor protection must follow the ACTUAL rendered tee (+ small margin),
    # not the full geometric corridor, so coat/lapels can fill any non-tee gap.
    if prior_inner_top_mask is not None and prior_inner_top_mask.shape[:2] == (height, width):
        tee_bool = prior_inner_top_mask > 0.5
        if np.any(tee_bool):
            eff_dil = max(0, int(tee_dilate_px))
            if eff_dil > 0:
                tee_dil = (distance_transform_edt(~tee_bool) <= float(eff_dil)).astype(np.float32)
            else:
                tee_dil = tee_bool.astype(np.float32)
            eff_tee_feather = max(0, int(tee_feather_px))
            if eff_tee_feather > 0:
                tee_sigma = max(0.5, min(eff_tee_feather, 24) / 3.0)
                tee_prot = np.clip(gaussian_filter(tee_dil, sigma=tee_sigma), 0.0, 1.0).astype(
                    np.float32
                )
                # Keep actual tee pixels pinned to 1.0 so feathering never weakens real tee area
                tee_prot = np.where(tee_bool, 1.0, tee_prot).astype(np.float32)
            else:
                tee_prot = tee_dil
            corridor = np.clip(corridor * tee_prot, 0.0, 1.0).astype(np.float32)
        else:
            corridor = np.zeros((height, width), dtype=np.float32)

    # v42 Fix 3: Coat collar owns the neck — strictly exclude dilated neck band (and any
    # candidate coat collar overlapping the neck band) so nothing is frozen inside the neck.
    if neck_mask is not None and neck_mask.shape[:2] == (height, width):
        neck_bool = neck_mask > 0.5
        if np.any(neck_bool):
            eff_neck_dil = max(0, int(neck_dilate_px))
            if eff_neck_dil > 0:
                neck_band_dilated = distance_transform_edt(~neck_bool) <= float(eff_neck_dil)
            else:
                neck_band_dilated = neck_bool
            corridor = np.where(neck_band_dilated, 0.0, corridor).astype(np.float32)
            if parsed_coat_mask is not None and parsed_coat_mask.shape[:2] == (height, width):
                coat_neck_overlap = (parsed_coat_mask > 0.5) & neck_band_dilated
                corridor = np.where(coat_neck_overlap, 0.0, corridor).astype(np.float32)

    return corridor


def composite_outerwear_preserving_inner(
    current_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    parsed_coat_mask: np.ndarray,
    preservation_mask: np.ndarray,
    *,
    open_corridor_mask: Optional[np.ndarray] = None,
    coat_dilate_px: int = 10,
    feather_px: int = 10,
    stronger_clamp: bool = False,
    neck_exclusion_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backend-agnostic post-pass composite for outerwear over existing inner layers (v38/v42).

    Composites `candidate_rgb` ONLY within the coat region (dilated `coat_dilate_px` outside
    preserved inner layers so outer sleeves/cuffs are never clipped), while keeping
    `current_rgb` everywhere else — and specifically preserving `preservation_mask` minus
    the coat region (plus the central open-lapel corridor when `open_corridor_mask` is set).

    When `stronger_clamp=True` (used on inner-layer presence gate retry), disables coat
    dilation, tightens feathering, and expands the open-corridor freeze by +6px so the
    inner garment is guaranteed to survive (while still respecting `neck_exclusion_mask`).

    Returns `(composited_rgb_uint8, coat_alpha_float32)`.
    """
    if current_rgb.shape != candidate_rgb.shape:
        raise ValueError(
            f"Shape mismatch: current {current_rgb.shape} vs candidate {candidate_rgb.shape}"
        )

    coat_f = np.clip(parsed_coat_mask.astype(np.float32), 0.0, 1.0)
    pres_f = np.clip(preservation_mask.astype(np.float32), 0.0, 1.0)

    eff_dilate = 0 if stronger_clamp else max(0, int(coat_dilate_px))
    coat_bool = coat_f > 0.5
    if eff_dilate > 0 and np.any(coat_bool):
        coat_dilated = (distance_transform_edt(~coat_bool) <= float(eff_dilate)).astype(np.float32)
    else:
        coat_dilated = coat_f

    # Dilate coat freely outside preserved inner layers (sleeves/cuffs/shoulders), but do
    # not allow dilation to encroach into preserved inner garment pixels.
    eff_coat = np.where(pres_f > 0.5, coat_f, np.maximum(coat_f, coat_dilated)).astype(np.float32)

    # Feather the coat silhouette ONCE before applying the already-feathered open corridor,
    # so lapel transitions stay smooth without blurring candidate pixels back into the tee.
    eff_feather = min(max(0, int(feather_px)), 4) if stronger_clamp else max(0, int(feather_px))
    if eff_feather > 0:
        sigma = max(0.5, min(eff_feather, 24) / 3.0)
        coat_alpha = gaussian_filter(eff_coat, sigma=sigma)
        # Prevent candidate bleed back over strictly preserved inner-garment pixels
        strictly_preserved = (pres_f > 0.5) & (eff_coat < 0.05)
        coat_alpha = np.where(strictly_preserved, 0.0, coat_alpha)
        coat_alpha = np.clip(coat_alpha, 0.0, 1.0).astype(np.float32)
    else:
        coat_alpha = np.clip(eff_coat, 0.0, 1.0).astype(np.float32)

    if open_corridor_mask is not None:
        corridor_f = np.clip(open_corridor_mask.astype(np.float32), 0.0, 1.0)
        if stronger_clamp and np.any(corridor_f > 0.5):
            expanded = (distance_transform_edt(~(corridor_f > 0.5)) <= 6.0).astype(np.float32)
            corridor_f = np.maximum(corridor_f, expanded)
        if neck_exclusion_mask is not None and neck_exclusion_mask.shape[:2] == corridor_f.shape[:2]:
            corridor_f = np.where(neck_exclusion_mask > 0.5, 0.0, corridor_f).astype(np.float32)
        coat_alpha = np.clip(coat_alpha * (1.0 - corridor_f), 0.0, 1.0).astype(np.float32)
        if stronger_clamp:
            coat_alpha = np.where(corridor_f > 0.5, 0.0, coat_alpha).astype(np.float32)

    alpha_3 = coat_alpha[:, :, None]
    blended = (
        current_rgb.astype(np.float32) * (1.0 - alpha_3)
        + candidate_rgb.astype(np.float32) * alpha_3
    )
    composited = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return composited, coat_alpha


def _ensure_fashn15_weights(weights_dir: str) -> str:
    """Download FASHN VTON v1.5 weights (model.safetensors + DWPose ONNX) if missing or empty.

    Skips all downloads (and avoids importing huggingface_hub) when bootstrap pre-fetch
    has already populated non-empty files at the expected layout.
    """
    os.makedirs(weights_dir, exist_ok=True)
    dwpose_dir = os.path.join(weights_dir, "dwpose")
    os.makedirs(dwpose_dir, exist_ok=True)

    model_path = os.path.join(weights_dir, "model.safetensors")
    dwpose_files = ("yolox_l.onnx", "dw-ll_ucoco_384.onnx")
    missing_model = not _has_nonempty_file(model_path)
    missing_dwpose = [
        fname for fname in dwpose_files if not _has_nonempty_file(os.path.join(dwpose_dir, fname))
    ]

    if not missing_model and not missing_dwpose:
        model_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(
            f"[track2] FASHN v1.5 weights already present in {weights_dir} "
            f"(model.safetensors={model_mb:.1f}MB) — skipping download"
        )
        return weights_dir

    # Defense in depth: never let hf-xet chunk reconstruction trip RunPod mfs quota
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
    from huggingface_hub import hf_hub_download  # type: ignore

    if missing_model:
        print(f"[track2] downloading fashn-ai/fashn-vton-1.5 model.safetensors -> {weights_dir}")
        hf_hub_download(
            repo_id="fashn-ai/fashn-vton-1.5",
            filename="model.safetensors",
            local_dir=weights_dir,
        )

    for fname in missing_dwpose:
        print(f"[track2] downloading fashn-ai/DWPose {fname} -> {dwpose_dir}")
        hf_hub_download(
            repo_id="fashn-ai/DWPose",
            filename=fname,
            local_dir=dwpose_dir,
        )
    return weights_dir


class SinglePassVTONAdapter:
    """Uniform single-garment masked inpainting interface over FASHN v1.5 / CatVTON / FitDiT."""

    BACKEND_TO_GROUP: Dict[str, str] = {
        "fitdit": "track2_fitdit",
        "catvton": "track2_catvton",
        "fashn15": "track2_fashn15",
    }
    BACKEND_TO_MODEL: Dict[str, str] = {
        "fitdit": MODEL_IDS["track2_fitdit"],
        "catvton": MODEL_IDS["track2_catvton"],
        "fashn15": MODEL_IDS["track2_fashn15"],
    }

    def __init__(
        self,
        backend: Track2BackendName,
        vram: VRAMResidencyManager,
        *,
        synthetic_mode: bool = False,
    ) -> None:
        if backend not in self.BACKEND_TO_GROUP:
            raise ValueError(f"Unsupported Track 2 backend: {backend}")
        self.backend = backend
        self.group_name = self.BACKEND_TO_GROUP[backend]
        self.model_id = self.BACKEND_TO_MODEL[backend]
        self.vram = vram
        self.synthetic_mode = synthetic_mode

    def _load_backend(self) -> Any:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        if self.backend == "fashn15":
            # Apache-2.0 open-weight FASHN VTON v1.5 (972M pixel-space MMDiT)
            from fashn_vton import TryOnPipeline  # type: ignore

            cache_root = os.environ.get("APPROACH2_CACHE_DIR", "/workspace/a2-cache")
            weights_dir = _ensure_fashn15_weights(os.path.join(cache_root, "fashn_vton_15"))
            print(f"[track2] loading FASHN VTON v1.5 TryOnPipeline from {weights_dir} (device={device})")
            return TryOnPipeline(weights_dir=weights_dir, device=device)

        if self.backend == "fitdit":
            # BoyuanJiang/FitDiT (SD3/DiT VTON w/ dilated-relaxed masks)
            from diffusers import DiffusionPipeline  # type: ignore

            pipe = DiffusionPipeline.from_pretrained(
                self.model_id, torch_dtype=dtype, trust_remote_code=True
            )
            if device == "cuda":
                pipe.to("cuda")
            return pipe

        # zhengchong/CatVTON (lightweight UNet spatial concat)
        from diffusers import DiffusionPipeline  # type: ignore

        pipe = DiffusionPipeline.from_pretrained(
            self.model_id, torch_dtype=dtype, trust_remote_code=True
        )
        if device == "cuda":
            pipe.to("cuda")
        return pipe

    def infer_single_pass(
        self,
        person_rgb: np.ndarray,
        garment_rgb: np.ndarray,
        mask_f: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
        apply_box_mask: bool = False,
        garment_photo_type: str = "flat-lay",
        garment_image_kind: str = "cutout",
    ) -> np.ndarray:
        """Synthesize one garment onto `person_rgb` via selected Track 2 VTON backend."""
        h, w = person_rgb.shape[:2]
        if self.synthetic_mode:
            g_resized = np.array(
                Image.fromarray(garment_rgb).convert("RGB").resize((w, h), Image.LANCZOS),
                dtype=np.float32,
            )
            alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
            blended = person_rgb.astype(np.float32) * (1.0 - alpha) + g_resized * alpha
            return np.clip(np.round(blended), 0, 255).astype(np.uint8)

        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        pipe = self.vram.acquire(self.group_name, self._load_backend)
        person_pil = Image.fromarray(person_rgb).convert("RGB")
        garm_pil = Image.fromarray(garment_rgb).convert("RGB")
        mask_pil = Image.fromarray(np.clip(np.round(mask_f * 255), 0, 255).astype(np.uint8))
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

        if self.backend == "fashn15":
            resolved_photo_type = normalize_garment_photo_type(garment_photo_type)
            cat = "bottoms" if slot == "bottom" else ("one-pieces" if slot == "one_piece" else "tops")
            if slot == "outerwear":
                print(
                    "[track2] FASHN15 CATEGORY: slot=outerwear mapped to category=tops "
                    "(fashn_vton/fashn-human-parser has no outerwear class; "
                    "post-pass occlusion composite preserves inner layers)"
                )
            print(
                f"[track2] FASHN15 CALL: category={cat} garment_photo_type={resolved_photo_type} "
                f"source_image={garment_image_kind} steps=30 cfg=1.5 seed={seed} res={w}x{h}"
            )
            raw_out = pipe(
                person_image=person_pil,
                garment_image=garm_pil,
                category=cat,
                garment_photo_type=resolved_photo_type,
                num_timesteps=30,
                guidance_scale=1.5,
                seed=seed,
                segmentation_free=True,
            ).images[0]
            cand = np.array(raw_out.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
            peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
            print(
                f"[track2] FASHN15 OUT: shape={cand.shape} "
                f"cuda_peak_alloc={peak_alloc_gb:.2f}GB cuda_peak_reserved={peak_res_gb:.2f}GB"
            )
            if apply_box_mask:
                alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
                return np.clip(
                    np.round(person_rgb.astype(np.float32) * (1.0 - alpha) + cand * alpha), 0, 255
                ).astype(np.uint8)
            return np.clip(np.round(cand), 0, 255).astype(np.uint8)

        out = pipe(
            image=person_pil,
            garment_image=garm_pil,
            mask_image=mask_pil,
            num_inference_steps=25,
            generator=gen,
        ).images[0]
        cand = np.array(out.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
        alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
        return np.clip(
            np.round(person_rgb.astype(np.float32) * (1.0 - alpha) + cand * alpha), 0, 255
        ).astype(np.uint8)


class Track2OcclusionDAG:
    """Executes compiled multi-pass VTON DAG with IP-1/IP-2/IP-3/IP-4/IP-5 gates & 45px mask clamp."""

    def __init__(
        self,
        vram: VRAMResidencyManager,
        perception: PerceptionSuite,
        *,
        backend: Track2BackendName = "fashn15",
        track1_fallback: Optional[Track1QwenEngine] = None,
        synthetic_mode: bool = False,
    ) -> None:
        self.vram = vram
        self.perception = perception
        self.backend = backend
        self.adapter = SinglePassVTONAdapter(backend, vram, synthetic_mode=synthetic_mode)
        self.track1_fallback = track1_fallback or Track1QwenEngine(
            vram, perception, synthetic_mode=synthetic_mode
        )
        self.synthetic_mode = synthetic_mode

    def render_outfit(
        self,
        avatar_rgb: np.ndarray,
        garment_images_by_id: Dict[str, np.ndarray],
        raw_layers: List[Dict[str, Any]],
        raw_styling: Dict[str, Any],
        *,
        garment_source_images_by_id: Optional[Dict[str, np.ndarray]] = None,
        px_per_cm: float = 4.8,
        fit_deltas: Optional[List[Dict[str, Any]]] = None,
        seed: int = 42,
        width: int = DEFAULT_RENDER_WIDTH,
        height: int = DEFAULT_RENDER_HEIGHT,
        aspect_fix: bool = True,
        allow_track1_escalation: bool = False,
        upload_debug_images: bool = False,
        progress_cb: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Track2DAGResult:
        t0 = time.time()
        avatar_meta: Optional[Dict[str, Any]] = None
        if aspect_fix:
            av_pil, avatar_meta = _pillarbox_avatar(avatar_rgb, width, height)
            avatar_resized = np.array(av_pil, dtype=np.uint8)
            print(
                f"[track2] ASPECT_FIX=True src={avatar_meta['src_w']}x{avatar_meta['src_h']} "
                f"-> canvas={width}x{height} scale={avatar_meta['scale']:.4f} "
                f"pad=({avatar_meta['pad_x']},{avatar_meta['pad_y']}) bg={avatar_meta['bg_rgb']}"
            )
        else:
            avatar_resized = np.array(
                Image.fromarray(avatar_rgb).convert("RGB").resize((width, height), Image.LANCZOS),
                dtype=np.uint8,
            )

        ref_perc: PerceptionBundle = self.perception.analyze_person(avatar_resized)
        landmarks = landmarks_from_keypoints(ref_perc.keypoints, width, height, px_per_cm)

        # Derive keyed fit deltas identically to Track 1 so IP-5 targets are 1:1 comparable
        effective_fit_deltas = list(fit_deltas) if fit_deltas else []
        if not effective_fit_deltas and raw_layers:
            ref_fg_ys = (
                np.where(ref_perc.foreground_matte > 0.5)[0]
                if ref_perc.foreground_matte is not None and np.any(ref_perc.foreground_matte > 0.5)
                else np.array([], dtype=np.int64)
            )
            c_top = float(ref_fg_ys.min()) if len(ref_fg_ys) > 0 else None
            c_h = float(ref_fg_ys.max() - ref_fg_ys.min()) if len(ref_fg_ys) > 10 else float(ref_perc.body_height_px)
            if avatar_meta is not None:
                src_kps = _unpad_keypoints_to_source(ref_perc.keypoints, avatar_meta)
                av_s = max(float(avatar_meta["scale"]), 1e-6)
                effective_fit_deltas = derive_keyed_fit_deltas(
                    raw_layers,
                    src_kps,
                    int(avatar_meta["src_w"]),
                    int(avatar_meta["src_h"]),
                    float(px_per_cm) / av_s,
                    None,
                    body_top_y=((c_top - float(avatar_meta["pad_y"])) / av_s if c_top is not None else None),
                    body_height_px=(c_h / av_s if c_h > 10.0 else None),
                )
            else:
                effective_fit_deltas = derive_keyed_fit_deltas(
                    raw_layers,
                    ref_perc.keypoints,
                    width,
                    height,
                    px_per_cm,
                    ref_perc.silhouette_widths_px,
                    body_top_y=c_top,
                    body_height_px=c_h,
                )

        debug_frames: Dict[str, np.ndarray] = {"debug_avatar.png": avatar_resized}
        for gid, rgb in garment_images_by_id.items():
            debug_frames[f"debug_input_{gid}.png"] = rgb

        plan: CompiledOutfitPlan = compile_outfit_plan("track2_outfit", raw_layers, raw_styling)
        current_rgb = avatar_resized.copy()
        pass_telemetry: List[Dict[str, Any]] = []
        any_retried = False
        last_qa: Optional[InterPassQAReport] = None
        total_passes = len(plan.passes)

        def _score_attempt(ip1_r, ip4_r: IP4Result, ip5_r: IP5Result) -> float:
            ip5_fails = sum(1 for ok in (ip5_r.hem_ok, ip5_r.sleeve_ok, ip5_r.width_ok, ip5_r.pant_hem_ok) if not ok)
            ip5_excess = (
                ip5_r.hem_err_px
                + ip5_r.sleeve_err_px
                + ip5_r.pant_hem_err_px
                + max(0.0, ip5_r.chest_w_px - ip5_r.max_chest_w_px)
                + max(0.0, ip5_r.waist_w_px - ip5_r.max_waist_w_px)
            )
            return (
                (0.0 if ip4_r.passed else 100.0)
                + ip4_r.max_drift_pct
                + ip1_r.keypoint_drift_pct
                + ip5_fails * 25.0
                + ip5_excess * 0.20
            )

        raw_layers_by_id: Dict[str, Dict[str, Any]] = {}
        for idx, rl in enumerate(raw_layers or []):
            if isinstance(rl, dict):
                gid = str(rl.get("garment_id") or f"g_{idx}")
                raw_layers_by_id[gid] = rl

        # Carry each completed pass's applied garment mask forward so outerwear/layered
        # passes can preserve previously rendered inner garments (v38/v42).
        prior_pass_masks: List[Tuple[str, np.ndarray]] = []

        def _record_carried_mask(slot: str, raw_mask: Optional[np.ndarray], pass_index: int) -> None:
            if raw_mask is None:
                return
            cleaned = _cleanup_carried_garment_mask(
                raw_mask,
                slot,
                landmarks,
                neck_mask=ref_perc.neck_mask,
            )
            raw_px = int(np.sum(raw_mask > 0.5))
            kept_px = int(np.sum(cleaned > 0.5))
            print(
                f"[track2] CARRIED_MASK_CLEANUP (pass {pass_index} slot={slot}): "
                f"raw_px={raw_px} kept_px={kept_px} dropped_px={max(0, raw_px - kept_px)}"
            )
            prior_pass_masks.append((slot, cleaned))

        for cpass in plan.passes:
            g_cutout_rgb = garment_images_by_id.get(cpass.garment_id)
            if g_cutout_rgb is None:
                continue

            layer_dict = raw_layers_by_id.get(cpass.garment_id)
            photo_type = resolve_layer_garment_photo_type(layer_dict)
            g_rgb = g_cutout_rgb
            g_img_kind = "cutout"
            if photo_type == "model":
                src_rgb = (garment_source_images_by_id or {}).get(cpass.garment_id)
                if src_rgb is None:
                    src_uri = resolve_layer_source_image_uri(layer_dict)
                    if src_uri and os.path.exists(src_uri):
                        try:
                            src_rgb = np.array(Image.open(src_uri).convert("RGB"), dtype=np.uint8)
                        except Exception:
                            src_rgb = None
                if src_rgb is not None:
                    g_rgb = src_rgb
                    g_img_kind = "original"
                    debug_frames[f"debug_input_source_{cpass.garment_id}.png"] = src_rgb
                else:
                    g_img_kind = "cutout_fallback"

            # Keep single-garment and 2-garment (jeans+tee) inner passes bit-identical;
            # activate occlusion-preserving outerwear composite only when layering outerwear
            # (or a mid_layer over an existing inner_top) on top of prior rendered garments.
            has_prior_inner_top = any(
                s in ("inner_top", "mid_layer", "one_piece") for s, _ in prior_pass_masks
            )
            is_layered_outer_pass = (
                (cpass.slot == "outerwear" and len(prior_pass_masks) > 0)
                or (cpass.slot == "mid_layer" and has_prior_inner_top)
            )
            preservation_mask: Optional[np.ndarray] = None
            prior_inner_top_mask: Optional[np.ndarray] = None
            if is_layered_outer_pass:
                preservation_mask = np.maximum.reduce(
                    [m.astype(np.float32) for _, m in prior_pass_masks]
                )
                upper_masks = [
                    m.astype(np.float32)
                    for s, m in prior_pass_masks
                    if s in ("inner_top", "mid_layer", "one_piece")
                ]
                if upper_masks:
                    prior_inner_top_mask = np.maximum.reduce(upper_masks)

            pass_ok = False
            force_stronger_clamp = False
            best_attempt: Optional[tuple] = None  # (score, locked_rgb, cand_rgb, qa, slot_mask)
            chosen_slot_mask: Optional[np.ndarray] = None

            for attempt in (1, 2):
                feather = cpass.feather_px if attempt == 1 else max(4, cpass.feather_px + 4)
                pass_mask: GeneratedPassMask = build_mask_for_pass(
                    cpass, landmarks, feather_override_px=feather
                )
                cand_rgb = self.adapter.infer_single_pass(
                    current_rgb,
                    g_rgb,
                    pass_mask.edit_mask,
                    cpass.slot,
                    seed=seed + cpass.pass_index * 10 + (attempt - 1) * 101,
                    apply_box_mask=(self.backend != "fashn15"),
                    garment_photo_type=photo_type,
                    garment_image_kind=g_img_kind,
                )
                cand_perc = self.perception.analyze_person(cand_rgb)

                # TASK 1 (v33/v34): mandatory 45px dilated avatar-foreground garment mask clamp
                clamped_garm, dropped_offbody_px = _clamp_garment_mask_to_avatar(
                    cand_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )
                print(
                    f"[track2] TASK 1 GARMENT_MASK_CLAMP (pass {cpass.pass_index} attempt {attempt}, r=45px): "
                    f"dropped_offbody_px={dropped_offbody_px}"
                )

                open_corridor_mask: Optional[np.ndarray] = None
                coat_alpha: Optional[np.ndarray] = None
                stronger_clamp = (attempt > 1) and force_stronger_clamp

                if is_layered_outer_pass and preservation_mask is not None:
                    # v38 + v42: Backend-agnostic post-pass composite preserving prior inner layers
                    # with tee-driven corridor protection + dilated neck-band exclusion.
                    parsed_coat_mask = _extract_slot_garment_mask(
                        cand_perc,
                        cpass.slot,
                        clamped_garm,
                        fallback_edit_mask=pass_mask.edit_mask,
                    )
                    neck_band_dilated: Optional[np.ndarray] = None
                    if (
                        ref_perc.neck_mask is not None
                        and ref_perc.neck_mask.shape[:2] == (height, width)
                        and np.any(ref_perc.neck_mask > 0.5)
                    ):
                        neck_band_dilated = (
                            distance_transform_edt(~(ref_perc.neck_mask > 0.5)) <= 6.0
                        ).astype(np.float32)

                    open_corridor_mask = _build_open_outerwear_corridor_mask(
                        pass_mask,
                        height,
                        width,
                        prior_inner_top_mask=prior_inner_top_mask,
                        tee_dilate_px=14,
                        tee_feather_px=6,
                        neck_mask=ref_perc.neck_mask,
                        neck_dilate_px=6,
                        parsed_coat_mask=parsed_coat_mask,
                    )
                    render_for_lock, coat_alpha = composite_outerwear_preserving_inner(
                        current_rgb=current_rgb,
                        candidate_rgb=cand_rgb,
                        parsed_coat_mask=parsed_coat_mask,
                        preservation_mask=preservation_mask,
                        open_corridor_mask=open_corridor_mask,
                        coat_dilate_px=10,
                        feather_px=10,
                        stronger_clamp=stronger_clamp,
                        neck_exclusion_mask=neck_band_dilated,
                    )
                    raw_lock_garm = np.maximum(preservation_mask, coat_alpha)
                    if (
                        ref_perc.neck_mask is not None
                        and ref_perc.neck_mask.shape[:2] == (height, width)
                        and np.any(ref_perc.neck_mask > 0.5)
                    ):
                        # Inside the neck band, only genuine parsed coat collar pixels
                        # (not outward coat dilation or stray pass-2 bleed) may override
                        # the original neck pixel-lock.
                        in_neck = ref_perc.neck_mask > 0.5
                        raw_lock_garm = np.where(
                            in_neck, parsed_coat_mask, raw_lock_garm
                        ).astype(np.float32)
                    lock_garm, _ = _clamp_garment_mask_to_avatar(
                        raw_lock_garm,
                        ref_perc.foreground_matte,
                        radius_px=45,
                    )
                    debug_frames[f"debug_outerwear_comp_p{cpass.pass_index}_a{attempt}.png"] = (
                        render_for_lock
                    )
                else:
                    render_for_lock = cand_rgb
                    # For single-pass FASHN v1.5, lock using clamped parsed garment mask + neck-aware identity lock;
                    # for box-masked backends (catvton/fitdit), preserve edit_mask union within 45px avatar fg.
                    if self.backend == "fashn15":
                        lock_garm = clamped_garm
                    else:
                        clamped_edit, _ = _clamp_garment_mask_to_avatar(
                            pass_mask.edit_mask, ref_perc.foreground_matte, radius_px=45
                        )
                        lock_garm = np.maximum(clamped_garm, clamped_edit)

                locked = apply_pixel_lock(
                    original_rgb=avatar_resized,
                    rendered_rgb=render_for_lock,
                    original_identity_mask=ref_perc.identity_lock_mask,
                    rendered_garment_mask=lock_garm,
                    feather_px=8,
                    neck_band_mask=ref_perc.neck_mask,
                )
                lck_perc = self.perception.analyze_person(locked.composited)
                lck_garm_clamped, _ = _clamp_garment_mask_to_avatar(
                    lck_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )
                applied_slot_mask = _extract_slot_garment_mask(
                    lck_perc,
                    cpass.slot,
                    lck_garm_clamped,
                    fallback_edit_mask=pass_mask.edit_mask,
                )

                # v38 Section B: Inner-layer presence gate after outerwear/layered passes
                inner_qa: Optional[InnerLayerPreservationResult] = None
                if is_layered_outer_pass and prior_inner_top_mask is not None:
                    if open_corridor_mask is not None:
                        check_mask = (
                            (prior_inner_top_mask > 0.5) & (open_corridor_mask > 0.85)
                        ).astype(np.float32)
                        if not np.any(check_mask > 0.5):
                            check_mask = (
                                (prior_inner_top_mask > 0.5) & (open_corridor_mask > 0.5)
                            ).astype(np.float32)
                        if not np.any(check_mask > 0.5) and coat_alpha is not None:
                            check_mask = (
                                (prior_inner_top_mask > 0.5) & (coat_alpha < 0.5)
                            ).astype(np.float32)
                    elif coat_alpha is not None:
                        check_mask = (
                            (prior_inner_top_mask > 0.5) & (coat_alpha < 0.5)
                        ).astype(np.float32)
                    else:
                        check_mask = prior_inner_top_mask

                    inner_qa = evaluate_inner_layer_preservation(
                        current_rgb, locked.composited, check_mask
                    )
                    print(
                        f"[track2] INNER_LAYER_PRESERVATION pass {cpass.pass_index}: "
                        f"tee_pixels_preserved={inner_qa.preserved_pct:.1f}% "
                        f"(changed={inner_qa.changed_pct:.1f}%, mean_delta={inner_qa.mean_color_delta:.1f}, "
                        f"px={inner_qa.evaluated_pixels}, passed={inner_qa.passed}, "
                        f"stronger_clamp={stronger_clamp})"
                    )

                raw_arc = cosine_similarity(ref_perc.face_embedding, cand_perc.face_embedding)
                ip1 = evaluate_ip1_identity_anatomy(
                    ref_perc.face_embedding,
                    lck_perc.face_embedding,
                    ref_perc.keypoints,
                    cand_perc.keypoints,
                    ref_perc.body_height_px,
                )
                ip2 = evaluate_ip2_occlusion_preservation(
                    current_rgb,
                    locked.composited,
                    locked.lock_alpha > 0.9,
                )
                garm_eval_mask = (
                    (pass_mask.edit_mask > 0.5).astype(np.float32)
                    if self.synthetic_mode
                    else lck_garm_clamped
                )
                seam = (locked.lock_alpha > 0.08) & (locked.lock_alpha < 0.92)
                ip3 = evaluate_ip3_boundary_coherence(
                    locked.composited,
                    garm_eval_mask,
                    pass_mask.target_bounds,
                    seam,
                    ref_perc.body_height_px,
                )
                ip4 = evaluate_ip4_vertical_proportions(ref_perc, lck_perc, height)
                ip5 = evaluate_ip5_garment_fit(
                    ref_perc,
                    lck_perc,
                    height,
                    fit_deltas=effective_fit_deltas,
                    clamped_garment_mask=lck_garm_clamped,
                )
                print(
                    f"[track2] IP-4 VERTICAL QA (pass {cpass.pass_index} attempt {attempt}): "
                    f"head_ratio={ip4.cand.head_height_ratio_pct:.2f}%(ref={ip4.ref.head_height_ratio_pct:.2f}%,drift={ip4.head_drift_pct:.2f}%) "
                    f"neck_visible={ip4.cand.neck_visible_px:.1f}px(ref={ip4.ref.neck_visible_px:.1f}px,drift={ip4.neck_drift_pct:.2f}%) "
                    f"shoulder_line={ip4.cand.shoulder_line_pct:.2f}%(ref={ip4.ref.shoulder_line_pct:.2f}%,drift={ip4.shoulder_drift_pct:.2f}%) "
                    f"hip_split={ip4.cand.leg_vs_torso_split_pct:.2f}%(ref={ip4.ref.leg_vs_torso_split_pct:.2f}%,drift={ip4.hip_split_drift_pct:.2f}%) "
                    f"max_drift={ip4.max_drift_pct:.2f}% passed={ip4.passed} | "
                    f"locked_arcface={ip1.arcface_cosine:.4f} raw_arcface={raw_arc:.4f} kp_drift={ip1.keypoint_drift_pct:.3f}%"
                )
                print(
                    f"[track2] IP-5 GARMENT FIT QA (pass {cpass.pass_index} attempt {attempt}): "
                    f"jacket_hem_y={ip5.jacket_hem_y:.1f}(target={ip5.target_hem_y:.1f},err={ip5.hem_err_px:.1f}px,ok={ip5.hem_ok}) "
                    f"sleeve_end_y={ip5.sleeve_end_y:.1f}(wrist={ip5.wrist_y:.1f},err={ip5.sleeve_err_px:.1f}px,ok={ip5.sleeve_ok}) "
                    f"chest_w={ip5.chest_w_px:.1f}/{ip5.max_chest_w_px:.1f}px "
                    f"waist_w={ip5.waist_w_px:.1f}/{ip5.max_waist_w_px:.1f}px(ok={ip5.width_ok}) "
                    f"pant_hem_y={ip5.pant_hem_y:.1f}(ankle={ip5.ankle_y:.1f},err={ip5.pant_hem_err_px:.1f}px,ok={ip5.pant_hem_ok}) "
                    f"passed={ip5.passed}"
                )

                qa = evaluate_inter_pass_gates(
                    ip1=ip1,
                    ip2=ip2,
                    ip3=ip3,
                    ip4=ip4,
                    ip5=ip5,
                    ip1_arcface_raw=raw_arc,
                    attempt=attempt,
                )
                inner_ok = (inner_qa is None) or inner_qa.passed
                if not inner_ok and inner_qa is not None and inner_qa.reason:
                    qa.warnings.append(inner_qa.reason)

                sc = _score_attempt(ip1, ip4, ip5) + (0.0 if inner_ok else 150.0)
                if best_attempt is None or sc <= best_attempt[0]:
                    best_attempt = (sc, locked.composited, cand_rgb, qa, applied_slot_mask)

                telem = {
                    "pass_index": cpass.pass_index,
                    "total_passes": total_passes,
                    "garment_id": cpass.garment_id,
                    "slot": cpass.slot,
                    "garment_photo_type": photo_type,
                    "garment_image_kind": g_img_kind,
                    "mask_strategy": cpass.mask_strategy,
                    "attempt": attempt,
                    "score": round(sc, 2),
                    "qa": qa.to_metrics_dict(retried=(attempt > 1), pass_count=cpass.pass_index),
                }
                if inner_qa is not None:
                    telem["inner_layer_preservation"] = {
                        "tee_pixels_preserved_pct": inner_qa.preserved_pct,
                        "changed_pct": inner_qa.changed_pct,
                        "mean_color_delta": inner_qa.mean_color_delta,
                        "evaluated_pixels": inner_qa.evaluated_pixels,
                        "passed": inner_qa.passed,
                        "stronger_clamp": stronger_clamp,
                    }
                pass_telemetry.append(telem)
                if progress_cb is not None:
                    progress_cb(f"pass_{cpass.pass_index}_of_{total_passes}", telem["qa"])

                if inner_ok and (qa.recommended_action == "advance" or (ip4.passed and ip5.passed)):
                    current_rgb = locked.composited
                    chosen_slot_mask = applied_slot_mask
                    debug_frames["debug_track2_raw.png"] = cand_rgb
                    last_qa = qa
                    pass_ok = True
                    break
                if attempt == 1:
                    if not inner_ok:
                        force_stronger_clamp = True
                    any_retried = True
                    debug_frames["debug_attempt1_raw.png"] = cand_rgb
                    debug_frames["debug_attempt1_locked.png"] = locked.composited
                    continue
                break

            if not pass_ok:
                if best_attempt is not None and not allow_track1_escalation:
                    _, best_locked, best_raw, best_qa, best_slot_mask = best_attempt
                    current_rgb = best_locked
                    chosen_slot_mask = best_slot_mask
                    debug_frames["debug_track2_raw.png"] = best_raw
                    last_qa = best_qa
                    _record_carried_mask(cpass.slot, chosen_slot_mask, cpass.pass_index)
                    continue

                # Legacy Track 2 DAG escalation to Track 1 (when allow_track1_escalation=True)
                t1 = self.track1_fallback.render_outfit(
                    avatar_rgb=avatar_resized,
                    garment_images_by_id=garment_images_by_id,
                    raw_layers=raw_layers,
                    raw_styling=raw_styling,
                    px_per_cm=px_per_cm,
                    fit_deltas=effective_fit_deltas,
                    seed=seed + 100,
                    width=width,
                    height=height,
                )
                esc_qa = dict(t1.inter_pass_qa)
                esc_qa["retried"] = True
                esc_qa["escalated_to_track1"] = True
                esc_qa.setdefault("warnings", []).append(
                    f"Track 2 pass {cpass.pass_index} ({cpass.slot}) failed QA after retry; escalated to track1_qwen."
                )
                return Track2DAGResult(
                    render_rgb=t1.render_rgb,
                    engine_used="track1_qwen",
                    backend=self.backend,
                    compiled_plan=plan.to_summary_dict(),
                    pass_telemetry=pass_telemetry,
                    inter_pass_qa=esc_qa,
                    retried=True,
                    escalated_to_track1=True,
                    latency_sec=round(time.time() - t0, 2),
                    debug_frames=debug_frames if upload_debug_images else {},
                )

            _record_carried_mask(cpass.slot, chosen_slot_mask, cpass.pass_index)

        final_qa = (
            last_qa.to_metrics_dict(
                retried=any_retried,
                escalated_to_track1=False,
                pass_count=total_passes,
            )
            if last_qa is not None
            else {"passed": True, "pass_count": 0}
        )
        return Track2DAGResult(
            render_rgb=current_rgb,
            engine_used=f"track2_vton_{self.backend}",
            backend=self.backend,
            compiled_plan=plan.to_summary_dict(),
            pass_telemetry=pass_telemetry,
            inter_pass_qa=final_qa,
            retried=any_retried,
            escalated_to_track1=False,
            latency_sec=round(time.time() - t0, 2),
            debug_frames=debug_frames if upload_debug_images else {},
        )
