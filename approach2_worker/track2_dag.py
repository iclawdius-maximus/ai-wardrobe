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

import enum
import hashlib
import importlib
import inspect
import json
import os
import sys
import time
import typing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label

from .config import (
    DEFAULT_RENDER_HEIGHT,
    DEFAULT_RENDER_WIDTH,
    IP1_MIN_ARCFACE_COSINE,
    MODEL_IDS,
)
from .inter_pass_qa import (
    IP4Result,
    IP5Result,
    InnerLayerPreservationResult,
    InterPassQAReport,
    QA_SHOES_MISSING,
    ShoesQAResult,
    cosine_similarity,
    evaluate_inner_layer_preservation,
    evaluate_inter_pass_gates,
    evaluate_ip1_identity_anatomy,
    evaluate_ip2_occlusion_preservation,
    evaluate_ip3_boundary_coherence,
    evaluate_ip4_vertical_proportions,
    evaluate_ip5_garment_fit,
    evaluate_shoes_qa,
)
from .metric_fit_guide import (
    BodyLandmarksPx,
    GeneratedPassMask,
    build_mask_for_pass,
    derive_keyed_fit_deltas,
    filter_fit_deltas_for_layers,
    landmarks_from_keypoints,
)
from .perception import (
    SEGFORMER_DRESS,
    SEGFORMER_LEFT_LEG,
    SEGFORMER_LEFT_SHOE,
    SEGFORMER_PANTS,
    SEGFORMER_RIGHT_LEG,
    SEGFORMER_RIGHT_SHOE,
    SEGFORMER_SKIRT,
    SEGFORMER_UPPER_CLOTHES,
    PerceptionBundle,
    PerceptionSuite,
)
from .pixel_lock import apply_pixel_lock
from .poses import NEUTRAL_POSE_ID, is_neutral_pose, normalize_pose_id
from .track1_synth import (
    Track1QwenEngine,
    _clamp_garment_mask_to_avatar,
    _pillarbox_avatar,
    _unpad_keypoints_to_source,
)
from .vram_manager import VRAMResidencyManager
from .zindex_compiler import CompiledOutfitPlan, CompiledPass, compile_outfit_plan

Track2BackendName = str  # 'fitdit' | 'catvton' | 'fashn15'

ENGINE_FITDIT_UNSUPPORTED: str = "ENGINE_FITDIT_UNSUPPORTED"


class EngineFitDiTUnsupportedError(RuntimeError):
    """Structured error raised when FitDiT cannot load on the deployed `diffusers`
    version (e.g. `StableDiffusion3TryOnPipeline` removed from diffusers).
    """

    error_code: str = ENGINE_FITDIT_UNSUPPORTED

    def __init__(self, detail: str = "") -> None:
        msg = (
            f"{ENGINE_FITDIT_UNSUPPORTED}: {detail}"
            if detail
            else ENGINE_FITDIT_UNSUPPORTED
        )
        super().__init__(msg)
        self.detail = detail

DEFAULT_ENGINE_VERSION: str = "a2-v2.0"
LAYER_ASSET_ENGINE: str = "track2_vton"
_PASS_CACHE_HEAD_NOT_DETECTED_MAX_PX: float = 2.0


def compute_garment_pass_seed(
    base_seed: int,
    garment_id: str,
    attempt: int = 1,
) -> int:
    """Compute a deterministic per-garment VTON pass seed (v46).

    Formula:
        base_seed + (stable_hash(garment_id) % 100000) + (max(1, attempt) - 1)

    Derived from garment identity rather than combo position (`pass_index`), so
    the same garment always synthesizes with the same seed across any outfit
    combination or re-render. Retry attempts add a small fixed +1 offset per
    retry so genuine QA retries still sample a distinct candidate.
    """
    digest = hashlib.sha256(str(garment_id).encode("utf-8")).digest()
    stable_hash = int.from_bytes(digest[:8], "big")
    retry_offset = max(0, int(attempt) - 1)
    return int(base_seed) + (stable_hash % 100000) + retry_offset


def compute_avatar_hash(avatar_id: str) -> str:
    """Compute canonical 16-hex-char avatar hash matching `compute_outfit_cache_key`."""
    return hashlib.sha256(str(avatar_id).encode("utf-8")).hexdigest()[:16]


def compute_avatar_pose_cache_key(avatar_id: str, pose_id: str) -> str:
    """Compute deterministic cache key for a posed avatar twin (matches engine)."""
    avatar_hash = compute_avatar_hash(avatar_id)
    clean_pose = normalize_pose_id(pose_id)
    digest = hashlib.sha256(f"{avatar_hash}:{clean_pose}".encode("utf-8")).hexdigest()
    return f"{digest}-avatar-pose"


def compute_layer_asset_cache_key(
    avatar_id: str,
    garment_id: str,
    z_index: int,
    pose_id: str = NEUTRAL_POSE_ID,
) -> str:
    """Compute deterministic per-garment plain layer asset cache key (v45 + Addendum A).

    Neutral formula (unchanged):
        sha256(avatar_hash + ':' + garment_id + ':' + z_index) + '-layer'
    Non-neutral pose formula:
        sha256(avatar_hash + ':' + garment_id + ':' + pose_id + ':' + z_index) + '-layer'

    Matches `approach2_engine/cache_key.py:compute_layer_asset_cache_key` byte-for-byte.
    """
    avatar_hash = compute_avatar_hash(avatar_id)
    if is_neutral_pose(pose_id):
        raw = f"{avatar_hash}:{str(garment_id)}:{int(z_index)}"
    else:
        clean_pose = normalize_pose_id(pose_id)
        raw = f"{avatar_hash}:{str(garment_id)}:{clean_pose}:{int(z_index)}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{digest}-layer"


def normalize_rendered_over(context_garment_ids: Optional[Iterable[str]]) -> List[str]:
    """Return canonical sorted unique list of underlying garment_ids (v47)."""
    if not context_garment_ids:
        return []
    return sorted({str(gid).strip() for gid in context_garment_ids if str(gid).strip()})


def compute_context_hash(context_garment_ids: Optional[Iterable[str]]) -> str:
    """Compute canonical 16-hex-char hash of sorted underlying garment_ids (v47)."""
    normalized = normalize_rendered_over(context_garment_ids)
    joined = ",".join(normalized)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def compute_layer_context_cache_key(
    avatar_hash: str,
    garment_id: str,
    z_index: int,
    context_garment_ids: Optional[Iterable[str]] = None,
    pose_id: str = NEUTRAL_POSE_ID,
) -> str:
    """Compute deterministic context-pair draped layer asset cache key (v47 + Addendum A).

    Matches `approach2_engine/cache_key.py:compute_layer_context_cache_key` byte-for-byte.
    """
    av_hash = str(avatar_hash or "").strip()
    ctx_hash = compute_context_hash(context_garment_ids)
    if is_neutral_pose(pose_id):
        raw = f"{av_hash}:{str(garment_id)}:{int(z_index)}:{ctx_hash}"
    else:
        clean_pose = normalize_pose_id(pose_id)
        raw = f"{av_hash}:{str(garment_id)}:{clean_pose}:{int(z_index)}:{ctx_hash}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{digest}-layer"


def extract_layer_asset_rgba(
    composited_rgb: np.ndarray,
    applied_slot_mask: np.ndarray,
) -> Optional[np.ndarray]:
    """Extract a full-frame aligned RGBA layer asset from a completed pass image.

    Masks `composited_rgb` (H, W, 3) uint8 by `applied_slot_mask` (H, W) float32 in [0, 1].
    Zeroes RGB outside the active mask so transparent regions stay clean for client-side
    PNG stacking. Returns None if the mask has no active garment pixels.
    """
    if composited_rgb is None or applied_slot_mask is None:
        return None
    if composited_rgb.ndim != 3 or composited_rgb.shape[2] < 3:
        return None
    rgb = composited_rgb[:, :, :3].astype(np.uint8)
    h, w = rgb.shape[:2]
    mask_f = np.clip(applied_slot_mask.astype(np.float32), 0.0, 1.0)
    if mask_f.shape[:2] != (h, w):
        mask_pil = Image.fromarray(
            np.clip(np.round(mask_f * 255.0), 0, 255).astype(np.uint8),
            mode="L",
        ).resize((w, h), Image.BILINEAR)
        mask_f = np.array(mask_pil, dtype=np.float32) / 255.0
    if not np.any(mask_f > 0.05):
        return None
    alpha = np.clip(np.round(mask_f * 255.0), 0, 255).astype(np.uint8)
    cleaned_rgb = np.where(alpha[:, :, None] > 0, rgb, np.uint8(0))
    return np.dstack([cleaned_rgb, alpha]).astype(np.uint8)


def extract_context_layer_asset_rgba(
    combo_final_rgb: np.ndarray,
    applied_slot_mask: np.ndarray,
) -> Optional[np.ndarray]:
    """Extract a draped context-pair RGBA layer asset (`applied_slot_mask ∩ combo_final_rgb`, v47).

    Preserves the true VTON drape, folds, shadows, and overlap edges from the rendered
    combo pixels within `applied_slot_mask`, with strictly transparent (0, 0, 0, 0) pixels
    outside the mask for full-frame z-order client-side compositing.
    """
    return extract_layer_asset_rgba(combo_final_rgb, applied_slot_mask)


def compute_outfit_cache_key(
    avatar_id: str,
    layers: List[Dict[str, Any]],
    styling: Dict[str, Any],
    engine_version: str = DEFAULT_ENGINE_VERSION,
    pose_id: str = NEUTRAL_POSE_ID,
) -> str:
    """Compute a deterministic SHA-256 hex cache key invariant to input layer ordering.

    Matches `approach2_engine/cache_key.py:compute_outfit_cache_key` byte-for-byte so
    the standalone worker bundle never requires importing `approach2_engine`.
    """
    canonical_layers = sorted(
        [
            {
                "garment_id": str(l.get("garment_id", "")),
                "slot": str(l.get("slot", "")),
                "z_index": int(l.get("z_index", 20)),
                "size": str(l.get("size", "")),
            }
            for l in layers
        ],
        key=lambda x: (x["z_index"], x["slot"], x["garment_id"], x["size"]),
    )
    canonical_styling = {
        "tuck_mode": str(styling.get("tuck_mode") or styling.get("tuckMode") or "untucked"),
        "outerwear_closure": str(
            styling.get("outerwear_closure") or styling.get("outerwearClosure") or "open"
        ),
        "sleeve_style": str(styling.get("sleeve_style") or styling.get("sleeveStyle") or "full"),
    }
    payload: Dict[str, Any] = {
        "avatar_hash": compute_avatar_hash(avatar_id),
        "layers": canonical_layers,
        "styling": canonical_styling,
        "engine_version": engine_version,
    }
    if not is_neutral_pose(pose_id):
        payload["pose_id"] = normalize_pose_id(pose_id)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_pass_prefix_cache_key(
    avatar_id: str,
    prefix_layers: List[Dict[str, Any]],
    styling: Dict[str, Any],
    engine_version: str = DEFAULT_ENGINE_VERSION,
    pose_id: str = NEUTRAL_POSE_ID,
) -> str:
    """Compute deterministic pass-level prefix cache key (engine_version suffixed '-pass')."""
    base_ver = str(engine_version or DEFAULT_ENGINE_VERSION).strip() or DEFAULT_ENGINE_VERSION
    pass_ver = base_ver if base_ver.endswith("-pass") else f"{base_ver}-pass"
    return compute_outfit_cache_key(
        avatar_id=avatar_id,
        layers=prefix_layers,
        styling=styling,
        engine_version=pass_ver,
        pose_id=pose_id,
    )


def is_pass_qa_cacheable(qa: Optional[Dict[str, Any]]) -> bool:
    """Mirror final-cache QA policy: NEVER cache catastrophically failed passes.

    Rejects passes where face+head both fail (`ip1_arcface < 0.65` and
    `ip4_head_height_px <= 2.0`), or where `passed` is False with no soft warnings.
    """
    if not qa:
        return True
    arcface = qa.get("ip1_arcface")
    head_h = qa.get("ip4_head_height_px")
    warnings = [str(w) for w in (qa.get("warnings") or []) if w]

    face_failed = isinstance(arcface, (int, float)) and float(arcface) < IP1_MIN_ARCFACE_COSINE
    head_missing = (
        isinstance(head_h, (int, float)) and float(head_h) <= _PASS_CACHE_HEAD_NOT_DETECTED_MAX_PX
    )
    if face_failed and head_missing:
        return False
    if qa.get("passed") is False and not warnings:
        return False
    return True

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
    prefix_cache_hit: bool = False
    prefix_passes_skipped: int = 0
    prefix_cache_key: Optional[str] = None
    layer_assets_written: List[Dict[str, Any]] = field(default_factory=list)
    layer_assets: List[Dict[str, Any]] = field(default_factory=list)
    accessories_post_pass: Optional[Dict[str, Any]] = None
    pass_backends: Dict[str, str] = field(default_factory=dict)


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
        if slot == "shoes":
            slot_classes = (SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE)
        elif slot == "legwear":
            slot_classes = (SEGFORMER_PANTS, SEGFORMER_LEFT_LEG, SEGFORMER_RIGHT_LEG)
        elif slot == "bottom":
            slot_classes = (SEGFORMER_PANTS, SEGFORMER_SKIRT)
        elif slot in ("base_layer", "inner_top", "mid_layer", "outerwear"):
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

    if slot == "shoes":
        band_min_y = float(max(0, landmarks.ankle_y - max(20, int(round(0.12 * h)))))
        band_max_y = float(h)
    elif slot in ("bottom", "legwear"):
        band_min_y = float(min(landmarks.waist_y, landmarks.ankle_y))
        band_max_y = float(max(landmarks.waist_y, landmarks.ankle_y))
    elif slot in ("base_layer", "inner_top", "mid_layer"):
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


_FASHN_CATEGORY_ATTR_NAMES = (
    "SUPPORTED_CATEGORIES",
    "VALID_CATEGORIES",
    "ACCEPTED_CATEGORIES",
    "CATEGORIES",
    "CATEGORY_MAP",
    "CATEGORY_TO_ID",
    "Category",
    "CategoryLiteral",
    "categories",
    "supported_categories",
    "valid_categories",
)


def _extract_category_strings(obj: Any) -> Set[str]:
    """Extract lowercase category string values from Literal annotations, Enums, dicts, or collections."""
    found: Set[str] = set()
    if obj is None:
        return found
    if isinstance(obj, str):
        val = obj.strip().lower()
        if val:
            found.add(val)
        return found
    args = typing.get_args(obj)
    if args:
        for arg in args:
            found.update(_extract_category_strings(arg))
        return found
    if isinstance(obj, type) and issubclass(obj, enum.Enum):
        for member in obj:
            if isinstance(member.value, str):
                found.add(member.value.strip().lower())
            found.add(member.name.strip().lower())
        return found
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                found.add(k.strip().lower())
            if isinstance(v, str):
                found.add(v.strip().lower())
        return found
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            found.update(_extract_category_strings(item))
        return found
    return found


def _inspect_callable_category_annotation(fn: Any) -> Set[str]:
    """Inspect a callable's `category` parameter type annotation for accepted string literals."""
    found: Set[str] = set()
    if fn is None or not callable(fn):
        return found
    target = fn if inspect.isfunction(fn) or inspect.ismethod(fn) else getattr(fn, "__call__", fn)
    try:
        hints = typing.get_type_hints(target)
        if "category" in hints:
            found.update(_extract_category_strings(hints["category"]))
    except Exception:
        pass
    try:
        sig = inspect.signature(target)
        param = sig.parameters.get("category")
        if param is not None and param.annotation is not inspect.Parameter.empty:
            ann = param.annotation
            if isinstance(ann, str):
                # Handle stringified annotations (`from __future__ import annotations`)
                # e.g. "Literal['tops', 'bottoms', 'one-pieces']"
                import re as _re

                for lit in _re.findall(r"""['"]([A-Za-z0-9_-]+)['"]""", ann):
                    found.add(lit.strip().lower())
            else:
                found.update(_extract_category_strings(ann))
    except Exception:
        pass
    return found


def inspect_fashn_supported_categories(pipe: Any = None) -> Set[str]:
    """At runtime, inspect the active FASHN pipe and/or installed `fashn_vton` package
    to discover which `category` string values are accepted (e.g. tops, bottoms, one-pieces, footwear).
    """
    categories: Set[str] = set()

    def _scan_object(obj: Any) -> None:
        if obj is None:
            return
        for attr in _FASHN_CATEGORY_ATTR_NAMES:
            val = getattr(obj, attr, None)
            if val is not None:
                categories.update(_extract_category_strings(val))
        categories.update(_inspect_callable_category_annotation(obj))
        cls = type(obj) if not isinstance(obj, type) else obj
        for attr in _FASHN_CATEGORY_ATTR_NAMES:
            val = getattr(cls, attr, None)
            if val is not None:
                categories.update(_extract_category_strings(val))

    if pipe is not None:
        _scan_object(pipe)

    # Also inspect the installed `fashn_vton` package / submodules if available in this runtime.
    for mod_name in ("fashn_vton", "fashn_vton.pipeline", "fashn_vton.types", "fashn_vton.utils"):
        mod = sys.modules.get(mod_name)
        if mod is None and mod_name == "fashn_vton":
            try:
                mod = importlib.import_module("fashn_vton")
            except Exception:
                mod = None
        if mod is None:
            continue
        _scan_object(mod)
        tryon_cls = getattr(mod, "TryOnPipeline", None)
        if tryon_cls is not None:
            _scan_object(tryon_cls)
            _scan_object(getattr(tryon_cls, "__call__", None))

    return categories


def resolve_fashn_footwear_category(pipe: Any = None) -> Optional[str]:
    """Return the accepted FASHN footwear category string if supported at runtime, else None.

    Checks `pipe` and the installed `fashn_vton` package without hardcoding support.
    """
    supported = inspect_fashn_supported_categories(pipe)
    if "footwear" in supported:
        return "footwear"
    if "shoes" in supported:
        return "shoes"
    return None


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
        track1_fallback: Optional[Track1QwenEngine] = None,
    ) -> None:
        if backend not in self.BACKEND_TO_GROUP:
            raise ValueError(f"Unsupported Track 2 backend: {backend}")
        self.backend = backend
        self.group_name = self.BACKEND_TO_GROUP[backend]
        self.model_id = self.BACKEND_TO_MODEL[backend]
        self.vram = vram
        self.synthetic_mode = synthetic_mode
        self.track1_fallback = track1_fallback
        self.last_pass_backend: str = backend
        self._pending_pass_context: Optional[Dict[str, Any]] = None

    def _infer_via_track1_qwen(
        self,
        person_rgb: np.ndarray,
        garment_rgb: np.ndarray,
        slot: str,
        *,
        seed: int = 42,
    ) -> np.ndarray:
        """Route an individual layer pass (e.g., unsupported footwear, legwear, base_layer) to Track-1 Qwen."""
        h, w = person_rgb.shape[:2]
        ctx = self._pending_pass_context or {}
        layer_dict = dict(ctx.get("layer_dict") or {})
        gid = str(layer_dict.get("garment_id") or f"qwen_{slot}")
        layer_dict.setdefault("garment_id", gid)
        layer_dict["slot"] = slot
        layer_dict.setdefault("size", str(ctx.get("size") or "M"))
        raw_styling = ctx.get("raw_styling") or {}
        px_per_cm = float(ctx.get("px_per_cm") or 4.8)
        fit_deltas = filter_fit_deltas_for_layers(ctx.get("fit_deltas"), [layer_dict])

        engine = self.track1_fallback
        if engine is None:
            engine = Track1QwenEngine(
                self.vram,
                PerceptionSuite(self.vram, synthetic_mode=self.synthetic_mode),
                synthetic_mode=self.synthetic_mode,
            )
            self.track1_fallback = engine

        self.last_pass_backend = "track1_qwen"
        res = engine.render_outfit(
            avatar_rgb=person_rgb,
            garment_images_by_id={gid: garment_rgb},
            raw_layers=[layer_dict],
            raw_styling=raw_styling,
            px_per_cm=px_per_cm,
            fit_deltas=fit_deltas,
            seed=seed,
            width=w,
            height=h,
            allow_shoes_retry=False,
        )
        out_rgb = res.render_rgb
        if out_rgb.shape[:2] != (h, w):
            out_rgb = np.array(
                Image.fromarray(out_rgb).convert("RGB").resize((w, h), Image.LANCZOS),
                dtype=np.uint8,
            )
        return out_rgb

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

            try:
                pipe = DiffusionPipeline.from_pretrained(
                    self.model_id, torch_dtype=dtype, trust_remote_code=True
                )
            except AttributeError as exc:
                raise EngineFitDiTUnsupportedError(
                    f"BoyuanJiang/FitDiT ({self.model_id}) requires a diffusers pipeline class "
                    f"missing from the deployed diffusers package ({exc}); use backend='fashn15' instead"
                ) from exc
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
        self.last_pass_backend = self.backend
        if self.synthetic_mode:
            if self.backend == "fashn15" and slot in ("legwear", "base_layer"):
                self.last_pass_backend = "track1_qwen"
            elif self.backend == "fashn15" and slot == "shoes":
                footwear_cat = resolve_fashn_footwear_category(None)
                if footwear_cat is None:
                    self.last_pass_backend = "track1_qwen"
            g_resized = np.array(
                Image.fromarray(garment_rgb).convert("RGB").resize((w, h), Image.LANCZOS),
                dtype=np.float32,
            )
            alpha = np.clip(mask_f, 0.0, 1.0)[:, :, None]
            blended = person_rgb.astype(np.float32) * (1.0 - alpha) + g_resized * alpha
            return np.clip(np.round(blended), 0, 255).astype(np.uint8)

        # P2 routing: skin-tight legwear and sheer/silhouette base_layer always route
        # through Track-1 Qwen (FASHN tops/bottoms categories misfit these slots).
        if self.backend == "fashn15" and slot in ("legwear", "base_layer"):
            print(
                f"[track2] SLOT ROUTE: slot={slot} routed directly to Track-1 Qwen pass "
                "(skin-tight/silhouette layer — FASHN category misfit)"
            )
            return self._infer_via_track1_qwen(person_rgb, garment_rgb, slot, seed=seed)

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
            if slot == "shoes":
                footwear_cat = resolve_fashn_footwear_category(pipe)
                if footwear_cat is None:
                    supported = sorted(inspect_fashn_supported_categories(pipe))
                    print(
                        f"[track2] FASHN15 FOOTWEAR CHECK: footwear unsupported by installed fashn_vton "
                        f"(detected categories={supported}) -> falling back to Track-1 Qwen pass"
                    )
                    return self._infer_via_track1_qwen(person_rgb, garment_rgb, slot, seed=seed)
                cat = footwear_cat
                print(
                    f"[track2] FASHN15 FOOTWEAR CHECK: runtime accepted category={cat} "
                    f"(garment_photo_type={resolved_photo_type})"
                )
            else:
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
            try:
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
            except (ValueError, KeyError, TypeError) as pipe_exc:
                if slot == "shoes":
                    print(
                        f"[track2] FASHN15 FOOTWEAR FALLBACK: pipe rejected category={cat!r} "
                        f"({pipe_exc}) -> falling back to Track-1 Qwen pass"
                    )
                    return self._infer_via_track1_qwen(person_rgb, garment_rgb, slot, seed=seed)
                raise
            self.last_pass_backend = "fashn15"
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
        self.track1_fallback = track1_fallback or Track1QwenEngine(
            vram, perception, synthetic_mode=synthetic_mode
        )
        self.adapter = SinglePassVTONAdapter(
            backend,
            vram,
            synthetic_mode=synthetic_mode,
            track1_fallback=self.track1_fallback,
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
        avatar_id: Optional[str] = None,
        engine_version: str = DEFAULT_ENGINE_VERSION,
        cache_engine: Optional[str] = None,
        prefix_cache_lookup: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        prefix_cache_load_image: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        prefix_cache_store: Optional[
            Callable[[int, str, str, np.ndarray, Dict[str, Any]], None]
        ] = None,
        layer_asset_lookup: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        layer_asset_store: Optional[
            Callable[[int, str, str, str, str, np.ndarray, Dict[str, Any]], Optional[str]]
        ] = None,
        source_combo_key: Optional[str] = None,
        raw_accessories: Optional[List[Dict[str, Any]]] = None,
        pose_id: str = NEUTRAL_POSE_ID,
    ) -> Track2DAGResult:
        eff_pose_id = normalize_pose_id(pose_id)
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
        effective_fit_deltas = filter_fit_deltas_for_layers(fit_deltas, raw_layers)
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

        plan: CompiledOutfitPlan = compile_outfit_plan(
            "track2_outfit",
            raw_layers,
            raw_styling,
            raw_accessories=raw_accessories,
        )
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

        executable_passes: List[CompiledPass] = [
            p for p in plan.passes if garment_images_by_id.get(p.garment_id) is not None
        ]
        eff_avatar_id = str(avatar_id or "").strip()
        eff_cache_engine = str(cache_engine or "track2_vton").strip() or "track2_vton"

        def _layer_dict_for_pass(cp: CompiledPass) -> Dict[str, Any]:
            rl = raw_layers_by_id.get(cp.garment_id) or {}
            return {
                "garment_id": cp.garment_id,
                "slot": cp.slot,
                "z_index": int(rl.get("z_index", cp.z_index)),
                "size": str(rl.get("size") if rl.get("size") is not None else cp.size),
            }

        def _extract_cached_prefix_gids(row: Dict[str, Any]) -> Optional[List[str]]:
            for field_name in ("inter_pass_qa", "result", "payload"):
                container = row.get(field_name)
                if isinstance(container, dict):
                    raw_gids = container.get("pass_prefix")
                    if not isinstance(raw_gids, list):
                        raw_gids = container.get("garment_ids")
                    if isinstance(raw_gids, list):
                        return [str(x) for x in raw_gids]
            return None

        def _normalize_loaded_rgb(arr: np.ndarray) -> np.ndarray:
            if arr.ndim == 3 and arr.shape[2] == 4:
                a = arr[:, :, 3:4].astype(np.float32) / 255.0
                rgb_f = arr[:, :, :3].astype(np.float32)
                arr = np.clip(rgb_f * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
            elif arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
            if arr.shape[:2] != (height, width):
                arr = np.array(
                    Image.fromarray(arr).convert("RGB").resize((width, height), Image.LANCZOS),
                    dtype=np.uint8,
                )
            return arr

        # Pass-level incremental prefix cache (v44):
        # IMPORTANT v1 correctness semantics — prefix identity is a z-ordered subset
        # (layers[0..k-1] in compiled pass order). If the user swaps an outer layer
        # (e.g. outerwear z=30 when bottom+inner_top are cached), prefix k=2 hits and
        # only pass 3 runs. If the user swaps an inner/earlier layer (e.g. bottom z=10
        # when tee+coat were cached at z=10,20,30), pass 1 prefix {bottom'} misses and
        # all passes re-run from pass 1 because later passes depend on the earlier image.
        # Accepted for v1; later optimization = layer-tree DAG.
        prefix_cache_hit = False
        prefix_passes_skipped = 0
        matched_prefix_key: Optional[str] = None
        cached_prefix_qa: Optional[Dict[str, Any]] = None
        start_pass_pos = 0
        layer_assets_written: List[Dict[str, Any]] = []
        layer_assets: List[Dict[str, Any]] = []
        seen_layer_asset_keys: set[Tuple[str, str, Tuple[str, ...]]] = set()

        def _record_layer_asset(
            garment_id: str,
            slot: str,
            z_idx: int,
            uri: Optional[str],
            *,
            variant: str = "plain",
            rendered_over: Optional[List[str]] = None,
            cache_key: Optional[str] = None,
        ) -> None:
            clean_uri = str(uri or "").strip()
            norm_over = normalize_rendered_over(rendered_over)
            dedup_key = (garment_id, variant, tuple(norm_over))
            if not clean_uri or dedup_key in seen_layer_asset_keys:
                return
            seen_layer_asset_keys.add(dedup_key)
            entry: Dict[str, Any] = {
                "garment_id": garment_id,
                "slot": slot,
                "z_index": int(z_idx),
                "uri": clean_uri,
                "variant": variant,
                "rendered_over": norm_over,
            }
            if cache_key:
                entry["cache_key"] = cache_key
            layer_assets.append(entry)

        def _store_layer_asset_for_skipped_pass(
            *,
            garment_id: str,
            slot: str,
            pass_index: int,
            z_idx: int,
            rgb_frame: np.ndarray,
            pass_mask: Optional[np.ndarray],
            rendered_over: List[str],
        ) -> None:
            """v49 fix (J 2026-12-04): extract per-garment layer assets for passes
            skipped via the prefix cache. Previously the skip path returned before
            _store_completed_pass_layer_asset, so garments whose passes only ever
            executed inside cached prefixes (bottom/outerwear rendered pre-v44, or
            under warm prefixes) never got draped RGBA assets and Mirror fell back
            to raw cutout paste for exactly those slots."""
            if layer_asset_store is None or pass_mask is None:
                return
            avatar_hash = compute_avatar_hash(eff_avatar_id)
            ctx_hash = compute_context_hash(rendered_over)
            now_iso = datetime.now(timezone.utc).isoformat()

            # --- plain variant (idempotent) ---
            plain_key = compute_layer_asset_cache_key(
                avatar_id=eff_avatar_id,
                garment_id=garment_id,
                z_index=z_idx,
                pose_id=eff_pose_id,
            )
            plain_existing_uri = ""
            if layer_asset_lookup is not None:
                try:
                    existing = layer_asset_lookup(plain_key, LAYER_ASSET_ENGINE)
                    plain_existing_uri = (
                        str(existing.get("render_uri") or "").strip()
                        if isinstance(existing, dict)
                        else ""
                    )
                except Exception as lookup_exc:
                    print(f"[track2] WARN layer asset lookup failed ({garment_id}): {lookup_exc}")
            if plain_existing_uri:
                _record_layer_asset(
                    garment_id, slot, z_idx, plain_existing_uri,
                    variant="plain", rendered_over=[], cache_key=plain_key,
                )
            else:
                plain_rgba = extract_layer_asset_rgba(rgb_frame, pass_mask)
                if plain_rgba is not None:
                    plain_meta: Dict[str, Any] = {
                        "asset_kind": "layer",
                        "variant": "plain",
                        "pose_id": eff_pose_id,
                        "avatar_hash": avatar_hash,
                        "avatar_id": eff_avatar_id,
                        "garment_id": garment_id,
                        "slot": slot,
                        "z_index": z_idx,
                        "rendered_over": [],
                        "source_combo_key": eff_source_combo_key,
                        "created_at": now_iso,
                        "extracted_via": "prefix_cache_skip",
                    }
                    try:
                        plain_uri = layer_asset_store(
                            z_idx, slot, garment_id, plain_key, LAYER_ASSET_ENGINE,
                            plain_rgba, plain_meta,
                        )
                        layer_assets_written.append({
                            "cache_key": plain_key,
                            "garment_id": garment_id,
                            "slot": slot,
                            "z_index": z_idx,
                            "variant": "plain",
                            "rendered_over": [],
                            "uri": plain_uri,
                        })
                        _record_layer_asset(
                            garment_id, slot, z_idx, plain_uri,
                            variant="plain", rendered_over=[], cache_key=plain_key,
                        )
                        print(
                            f"[track2] LAYER ASSET WRITTEN (prefix-skip) variant=plain "
                            f"garment={garment_id} z={z_idx} key={plain_key[:12]}"
                        )
                    except Exception as store_exc:
                        print(f"[track2] WARN plain layer asset store failed ({garment_id}): {store_exc}")

            # --- context variant (idempotent) ---
            ctx_key = compute_layer_context_cache_key(
                avatar_hash=avatar_hash,
                garment_id=garment_id,
                z_index=z_idx,
                context_garment_ids=rendered_over,
                pose_id=eff_pose_id,
            )
            ctx_existing_uri = ""
            if layer_asset_lookup is not None:
                try:
                    existing_ctx = layer_asset_lookup(ctx_key, LAYER_ASSET_ENGINE)
                    ctx_existing_uri = (
                        str(existing_ctx.get("render_uri") or "").strip()
                        if isinstance(existing_ctx, dict)
                        else ""
                    )
                except Exception as lookup_exc:
                    print(f"[track2] WARN context layer asset lookup failed ({garment_id}): {lookup_exc}")
            if ctx_existing_uri:
                _record_layer_asset(
                    garment_id, slot, z_idx, ctx_existing_uri,
                    variant="context", rendered_over=rendered_over, cache_key=ctx_key,
                )
            else:
                ctx_rgba = extract_context_layer_asset_rgba(rgb_frame, pass_mask)
                if ctx_rgba is not None:
                    ctx_meta: Dict[str, Any] = {
                        "asset_kind": "layer",
                        "variant": "context",
                        "pose_id": eff_pose_id,
                        "avatar_hash": avatar_hash,
                        "avatar_id": eff_avatar_id,
                        "garment_id": garment_id,
                        "slot": slot,
                        "z_index": z_idx,
                        "rendered_over": rendered_over,
                        "context_hash": ctx_hash,
                        "source_combo_key": eff_source_combo_key,
                        "created_at": now_iso,
                        "extracted_via": "prefix_cache_skip",
                    }
                    try:
                        ctx_uri = layer_asset_store(
                            z_idx, slot, garment_id, ctx_key, LAYER_ASSET_ENGINE,
                            ctx_rgba, ctx_meta,
                        )
                        layer_assets_written.append({
                            "cache_key": ctx_key,
                            "garment_id": garment_id,
                            "slot": slot,
                            "z_index": z_idx,
                            "variant": "context",
                            "rendered_over": rendered_over,
                            "uri": ctx_uri,
                        })
                        _record_layer_asset(
                            garment_id, slot, z_idx, ctx_uri,
                            variant="context", rendered_over=rendered_over, cache_key=ctx_key,
                        )
                        print(
                            f"[track2] CONTEXT LAYER ASSET WRITTEN (prefix-skip) garment={garment_id} "
                            f"rendered_over={rendered_over} key={ctx_key[:12]}"
                        )
                    except Exception as store_exc:
                        print(f"[track2] WARN context layer asset store failed ({garment_id}): {store_exc}")

        eff_source_combo_key = str(source_combo_key or "").strip() or (
            compute_outfit_cache_key(
                avatar_id=eff_avatar_id,
                layers=[_layer_dict_for_pass(p) for p in executable_passes],
                styling=raw_styling,
                engine_version=engine_version,
                pose_id=eff_pose_id,
            )
            if eff_avatar_id and executable_passes
            else ""
        )

        if (
            eff_avatar_id
            and prefix_cache_lookup is not None
            and prefix_cache_load_image is not None
            and executable_passes
        ):
            for prefix_len in range(len(executable_passes), 0, -1):
                prefix_passes = executable_passes[:prefix_len]
                expected_gids = [p.garment_id for p in prefix_passes]
                prefix_layers = [_layer_dict_for_pass(p) for p in prefix_passes]
                pkey = compute_pass_prefix_cache_key(
                    avatar_id=eff_avatar_id,
                    prefix_layers=prefix_layers,
                    styling=raw_styling,
                    engine_version=engine_version,
                    pose_id=eff_pose_id,
                )
                try:
                    cached_row = prefix_cache_lookup(pkey, eff_cache_engine)
                except Exception as lookup_exc:
                    print(f"[track2] WARN prefix cache lookup failed (k={prefix_len}): {lookup_exc}")
                    cached_row = None

                if not isinstance(cached_row, dict):
                    continue
                cached_uri = str(cached_row.get("render_uri") or "").strip()
                if not cached_uri:
                    continue
                stored_gids = _extract_cached_prefix_gids(cached_row)
                if stored_gids != expected_gids:
                    print(
                        f"[track2] WARN prefix cache payload mismatch for key={pkey[:12]}: "
                        f"stored={stored_gids} expected={expected_gids} — ignoring row"
                    )
                    continue

                try:
                    loaded_img = prefix_cache_load_image(cached_uri)
                except Exception as load_exc:
                    print(
                        f"[track2] WARN prefix cache image load failed ({cached_uri}): "
                        f"{load_exc} — treating as miss"
                    )
                    loaded_img = None
                if loaded_img is None:
                    continue

                current_rgb = _normalize_loaded_rgb(loaded_img)
                # Re-run perception on the cached intermediate image (CPU ~seconds) to
                # rebuild landmarks and carried prior garment masks needed by later passes.
                loaded_perc = self.perception.analyze_person(current_rgb)
                if getattr(loaded_perc, "keypoints", None):
                    landmarks = landmarks_from_keypoints(
                        loaded_perc.keypoints, width, height, px_per_cm
                    )
                loaded_garm_clamped, _ = _clamp_garment_mask_to_avatar(
                    loaded_perc.garment_mask, ref_perc.foreground_matte, radius_px=45
                )
                for idx_sp, sp in enumerate(prefix_passes):
                    rebuilt_mask = _extract_slot_garment_mask(
                        loaded_perc,
                        sp.slot,
                        loaded_garm_clamped,
                    )
                    _record_carried_mask(sp.slot, rebuilt_mask, sp.pass_index)
                    # v49 fix: layer assets for prefix-skipped passes (see helper docstring)
                    sp_layer_info = _layer_dict_for_pass(sp)
                    sp_rendered_over = normalize_rendered_over(
                        p.garment_id
                        for idx_p, p in enumerate(prefix_passes)
                        if p.garment_id != sp.garment_id
                        and (
                            int(_layer_dict_for_pass(p)["z_index"]) < int(sp_layer_info["z_index"])
                            or (
                                int(_layer_dict_for_pass(p)["z_index"]) == int(sp_layer_info["z_index"])
                                and idx_p < idx_sp
                            )
                        )
                    )
                    _store_layer_asset_for_skipped_pass(
                        garment_id=sp.garment_id,
                        slot=sp.slot,
                        pass_index=sp.pass_index,
                        z_idx=int(sp_layer_info["z_index"]),
                        rgb_frame=current_rgb,
                        pass_mask=rebuilt_mask,
                        rendered_over=sp_rendered_over,
                    )
                    pass_telemetry.append(
                        {
                            "pass_index": sp.pass_index,
                            "total_passes": total_passes,
                            "garment_id": sp.garment_id,
                            "slot": sp.slot,
                            "mask_strategy": sp.mask_strategy,
                            "skipped_via_prefix_cache": True,
                            "prefix_cache_key": pkey,
                        }
                    )

                gids_str = ",".join(expected_gids)
                print(
                    f"[track2] PREFIX CACHE HIT layers={prefix_len} ({gids_str}) "
                    f"— skipping {prefix_len} passes"
                )
                prefix_cache_hit = True
                prefix_passes_skipped = prefix_len
                matched_prefix_key = pkey
                raw_qa = cached_row.get("inter_pass_qa")
                cached_prefix_qa = dict(raw_qa) if isinstance(raw_qa, dict) else {"passed": True}
                start_pass_pos = prefix_len
                break

        def _store_completed_pass_prefix(
            pass_pos: int,
            cp: CompiledPass,
            pass_qa_obj: Optional[InterPassQAReport],
            retried_flag: bool,
        ) -> None:
            if not eff_avatar_id or prefix_cache_store is None:
                return
            qa_metrics = (
                pass_qa_obj.to_metrics_dict(retried=retried_flag, pass_count=cp.pass_index)
                if pass_qa_obj is not None
                else {"passed": True, "pass_count": cp.pass_index}
            )
            if not is_pass_qa_cacheable(qa_metrics):
                print(
                    f"[track2] PREFIX CACHE SKIP WRITE pass={cp.pass_index} ({cp.garment_id}): "
                    "pass failed QA cache policy"
                )
                return
            prefix_passes = executable_passes[: pass_pos + 1]
            prefix_gids = [p.garment_id for p in prefix_passes]
            prefix_layers = [_layer_dict_for_pass(p) for p in prefix_passes]
            pkey = compute_pass_prefix_cache_key(
                avatar_id=eff_avatar_id,
                prefix_layers=prefix_layers,
                styling=raw_styling,
                engine_version=engine_version,
                pose_id=eff_pose_id,
            )
            z_order_str = "->".join(f"{p.slot}:{p.z_index}:{p.garment_id}" for p in prefix_passes)
            prefix_meta: Dict[str, Any] = {
                **qa_metrics,
                "pass_index": cp.pass_index,
                "pass_prefix": prefix_gids,
                "garment_ids": prefix_gids,
                "z_order": z_order_str,
            }
            try:
                prefix_cache_store(
                    cp.pass_index,
                    pkey,
                    eff_cache_engine,
                    current_rgb,
                    prefix_meta,
                )
            except Exception as store_exc:
                print(
                    f"[track2] WARN prefix cache store failed pass={cp.pass_index}: {store_exc}"
                )

        def _store_completed_pass_layer_asset(
            pass_pos: int,
            cp: CompiledPass,
            pass_qa_obj: Optional[InterPassQAReport],
            retried_flag: bool,
            pass_layer_mask: Optional[np.ndarray],
        ) -> None:
            if not eff_avatar_id or layer_asset_store is None or pass_layer_mask is None:
                return
            qa_metrics = (
                pass_qa_obj.to_metrics_dict(retried=retried_flag, pass_count=cp.pass_index)
                if pass_qa_obj is not None
                else {"passed": True, "pass_count": cp.pass_index}
            )
            if not is_pass_qa_cacheable(qa_metrics):
                print(
                    f"[track2] LAYER ASSET SKIP WRITE pass={cp.pass_index} ({cp.garment_id}): "
                    "pass failed QA cache policy"
                )
                return
            layer_info = _layer_dict_for_pass(cp)
            z_idx = int(layer_info["z_index"])
            avatar_hash = compute_avatar_hash(eff_avatar_id)
            rendered_over = normalize_rendered_over(
                p.garment_id
                for idx_p, p in enumerate(executable_passes)
                if p.garment_id != cp.garment_id
                and (
                    int(_layer_dict_for_pass(p)["z_index"]) < z_idx
                    or (int(_layer_dict_for_pass(p)["z_index"]) == z_idx and idx_p < pass_pos)
                )
            )
            ctx_hash = compute_context_hash(rendered_over)
            now_iso = datetime.now(timezone.utc).isoformat()

            # --- Variant A: plain (v45 back-compat) ---
            plain_key = compute_layer_asset_cache_key(
                avatar_id=eff_avatar_id,
                garment_id=cp.garment_id,
                z_index=z_idx,
                pose_id=eff_pose_id,
            )
            plain_existing_uri = ""
            if layer_asset_lookup is not None:
                try:
                    existing = layer_asset_lookup(plain_key, LAYER_ASSET_ENGINE)
                    plain_existing_uri = (
                        str(existing.get("render_uri") or "").strip()
                        if isinstance(existing, dict)
                        else ""
                    )
                except Exception as lookup_exc:
                    print(
                        f"[track2] WARN layer asset lookup failed ({cp.garment_id}): {lookup_exc}"
                    )

            if plain_existing_uri:
                print(
                    f"[track2] LAYER ASSET EXISTS (idempotent skip) "
                    f"variant=plain garment={cp.garment_id} z={z_idx} key={plain_key[:12]}"
                )
                _record_layer_asset(
                    cp.garment_id,
                    cp.slot,
                    z_idx,
                    plain_existing_uri,
                    variant="plain",
                    rendered_over=[],
                    cache_key=plain_key,
                )
            else:
                plain_rgba = extract_layer_asset_rgba(current_rgb, pass_layer_mask)
                if plain_rgba is None:
                    print(
                        f"[track2] LAYER ASSET SKIP WRITE pass={cp.pass_index} ({cp.garment_id}): "
                        "empty slot mask"
                    )
                    return
                plain_meta: Dict[str, Any] = {
                    "asset_kind": "layer",
                    "variant": "plain",
                    "pose_id": eff_pose_id,
                    "avatar_hash": avatar_hash,
                    "avatar_id": eff_avatar_id,
                    "garment_id": cp.garment_id,
                    "slot": cp.slot,
                    "z_index": z_idx,
                    "rendered_over": [],
                    "source_combo_key": eff_source_combo_key,
                    "created_at": now_iso,
                }
                try:
                    plain_uri = layer_asset_store(
                        z_idx,
                        cp.slot,
                        cp.garment_id,
                        plain_key,
                        LAYER_ASSET_ENGINE,
                        plain_rgba,
                        plain_meta,
                    )
                    layer_assets_written.append(
                        {
                            "cache_key": plain_key,
                            "garment_id": cp.garment_id,
                            "slot": cp.slot,
                            "z_index": z_idx,
                            "variant": "plain",
                            "rendered_over": [],
                            "uri": plain_uri,
                        }
                    )
                    _record_layer_asset(
                        cp.garment_id,
                        cp.slot,
                        z_idx,
                        plain_uri,
                        variant="plain",
                        rendered_over=[],
                        cache_key=plain_key,
                    )
                except Exception as store_exc:
                    print(
                        f"[track2] WARN plain layer asset store failed pass={cp.pass_index} "
                        f"({cp.garment_id}): {store_exc}"
                    )

            # --- Variant B: context-pair draped region (v47) ---
            ctx_key = compute_layer_context_cache_key(
                avatar_hash=avatar_hash,
                garment_id=cp.garment_id,
                z_index=z_idx,
                context_garment_ids=rendered_over,
                pose_id=eff_pose_id,
            )
            ctx_existing_uri = ""
            if layer_asset_lookup is not None:
                try:
                    existing_ctx = layer_asset_lookup(ctx_key, LAYER_ASSET_ENGINE)
                    ctx_existing_uri = (
                        str(existing_ctx.get("render_uri") or "").strip()
                        if isinstance(existing_ctx, dict)
                        else ""
                    )
                except Exception as lookup_exc:
                    print(
                        f"[track2] WARN context layer asset lookup failed ({cp.garment_id}): {lookup_exc}"
                    )

            if ctx_existing_uri:
                print(
                    f"[track2] LAYER ASSET EXISTS (idempotent skip) "
                    f"variant=context garment={cp.garment_id} z={z_idx} "
                    f"rendered_over={rendered_over} key={ctx_key[:12]}"
                )
                _record_layer_asset(
                    cp.garment_id,
                    cp.slot,
                    z_idx,
                    ctx_existing_uri,
                    variant="context",
                    rendered_over=rendered_over,
                    cache_key=ctx_key,
                )
            else:
                ctx_rgba = extract_context_layer_asset_rgba(current_rgb, pass_layer_mask)
                if ctx_rgba is None:
                    print(
                        f"[track2] CONTEXT LAYER ASSET SKIP WRITE pass={cp.pass_index} ({cp.garment_id}): "
                        "empty slot mask"
                    )
                    return
                ctx_meta: Dict[str, Any] = {
                    "asset_kind": "layer",
                    "variant": "context",
                    "pose_id": eff_pose_id,
                    "avatar_hash": avatar_hash,
                    "avatar_id": eff_avatar_id,
                    "garment_id": cp.garment_id,
                    "slot": cp.slot,
                    "z_index": z_idx,
                    "rendered_over": rendered_over,
                    "context_hash": ctx_hash,
                    "source_combo_key": eff_source_combo_key,
                    "created_at": now_iso,
                }
                try:
                    ctx_uri = layer_asset_store(
                        z_idx,
                        cp.slot,
                        cp.garment_id,
                        ctx_key,
                        LAYER_ASSET_ENGINE,
                        ctx_rgba,
                        ctx_meta,
                    )
                    layer_assets_written.append(
                        {
                            "cache_key": ctx_key,
                            "garment_id": cp.garment_id,
                            "slot": cp.slot,
                            "z_index": z_idx,
                            "variant": "context",
                            "rendered_over": rendered_over,
                            "uri": ctx_uri,
                        }
                    )
                    _record_layer_asset(
                        cp.garment_id,
                        cp.slot,
                        z_idx,
                        ctx_uri,
                        variant="context",
                        rendered_over=rendered_over,
                        cache_key=ctx_key,
                    )
                except Exception as store_exc:
                    print(
                        f"[track2] WARN context layer asset store failed pass={cp.pass_index} "
                        f"({cp.garment_id}): {store_exc}"
                    )

        pass_backends: Dict[str, str] = {}
        last_shoes_qa: Optional[ShoesQAResult] = None
        shoes_fallback_meta: Optional[Dict[str, Any]] = None

        for pass_pos in range(start_pass_pos, len(executable_passes)):
            cpass = executable_passes[pass_pos]
            g_cutout_rgb = garment_images_by_id[cpass.garment_id]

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
            pass_retried = False
            force_stronger_clamp = False
            best_attempt: Optional[tuple] = None  # (score, locked_rgb, cand_rgb, qa, slot_mask, layer_mask, backend_used, shoes_qa)
            chosen_slot_mask: Optional[np.ndarray] = None
            chosen_layer_mask: Optional[np.ndarray] = None
            chosen_backend_used: str = self.backend
            last_attempt_shoes_qa: Optional[ShoesQAResult] = None
            last_attempt_backend: str = self.backend
            last_attempt_pass_mask: Optional[GeneratedPassMask] = None

            for attempt in (1, 2):
                feather = cpass.feather_px if attempt == 1 else max(4, cpass.feather_px + 4)
                pass_mask: GeneratedPassMask = build_mask_for_pass(
                    cpass, landmarks, feather_override_px=feather
                )
                pass_seed = compute_garment_pass_seed(seed, cpass.garment_id, attempt=attempt)
                self.adapter._pending_pass_context = {
                    "layer_dict": layer_dict,
                    "size": cpass.size,
                    "raw_styling": raw_styling,
                    "px_per_cm": px_per_cm,
                    "fit_deltas": effective_fit_deltas,
                }
                try:
                    cand_rgb = self.adapter.infer_single_pass(
                        current_rgb,
                        g_rgb,
                        pass_mask.edit_mask,
                        cpass.slot,
                        seed=pass_seed,
                        apply_box_mask=(self.backend != "fashn15"),
                        garment_photo_type=photo_type,
                        garment_image_kind=g_img_kind,
                    )
                finally:
                    self.adapter._pending_pass_context = None
                pass_backend_used = getattr(self.adapter, "last_pass_backend", self.backend)
                cand_perc = self.perception.analyze_person(cand_rgb)

                # TASK 1 (v33/v34): mandatory 45px dilated avatar-foreground garment mask clamp
                cand_garm_for_clamp = cand_perc.garment_mask
                if cpass.slot == "shoes":
                    shoe_slot_m = _extract_slot_garment_mask(
                        cand_perc,
                        "shoes",
                        np.ones_like(cand_perc.garment_mask, dtype=np.float32),
                        fallback_edit_mask=pass_mask.edit_mask,
                    )
                    cand_garm_for_clamp = np.maximum(cand_garm_for_clamp, shoe_slot_m)
                clamped_garm, dropped_offbody_px = _clamp_garment_mask_to_avatar(
                    cand_garm_for_clamp, ref_perc.foreground_matte, radius_px=45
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
                lck_garm_for_clamp = lck_perc.garment_mask
                if cpass.slot == "shoes":
                    lck_shoe_slot_m = _extract_slot_garment_mask(
                        lck_perc,
                        "shoes",
                        np.ones_like(lck_perc.garment_mask, dtype=np.float32),
                        fallback_edit_mask=pass_mask.edit_mask,
                    )
                    lck_garm_for_clamp = np.maximum(lck_garm_for_clamp, lck_shoe_slot_m)
                lck_garm_clamped, _ = _clamp_garment_mask_to_avatar(
                    lck_garm_for_clamp, ref_perc.foreground_matte, radius_px=45
                )
                applied_slot_mask = _extract_slot_garment_mask(
                    lck_perc,
                    cpass.slot,
                    lck_garm_clamped,
                    fallback_edit_mask=pass_mask.edit_mask,
                )
                # For layered open-outerwear passes, modulate the extracted layer mask
                # by coat_alpha so the central open corridor stays transparent when
                # client-side compositing stacks this coat over any inner shirt.
                if is_layered_outer_pass and coat_alpha is not None:
                    outer_only_mask = applied_slot_mask * np.clip(
                        coat_alpha.astype(np.float32), 0.0, 1.0
                    )
                    candidate_layer_mask = (
                        outer_only_mask
                        if np.any(outer_only_mask > 0.5)
                        else applied_slot_mask
                    )
                else:
                    candidate_layer_mask = applied_slot_mask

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
                rendered_pass_slots = {p.slot for p in executable_passes[: pass_pos + 1]}
                ip5 = evaluate_ip5_garment_fit(
                    ref_perc,
                    lck_perc,
                    height,
                    fit_deltas=effective_fit_deltas,
                    clamped_garment_mask=lck_garm_clamped,
                    active_slots=rendered_pass_slots,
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
                    f"upper_checked={ip5.upper_checked} lower_checked={ip5.lower_checked} "
                    f"passed={ip5.passed}"
                )

                shoes_qa: Optional[ShoesQAResult] = None
                if cpass.slot == "shoes" and not self.synthetic_mode:
                    shoes_qa = evaluate_shoes_qa(lck_perc, ref_perc, img_h=height)
                    print(
                        f"[track2] SHOES QA (pass {cpass.pass_index} attempt {attempt} backend={pass_backend_used}): "
                        f"passed={shoes_qa.passed} error_code={shoes_qa.error_code} "
                        f"classes={shoes_qa.shoe_classes_detected} px={shoes_qa.shoe_pixel_count} "
                        f"shoe_bottom_y={shoes_qa.shoe_bottom_y} person_lowest_y={shoes_qa.person_lowest_y} "
                        f"delta_px={shoes_qa.floor_delta_px} tol_px={shoes_qa.floor_tolerance_px:.1f}"
                    )
                last_attempt_shoes_qa = shoes_qa
                last_attempt_backend = pass_backend_used
                last_attempt_pass_mask = pass_mask

                qa = evaluate_inter_pass_gates(
                    ip1=ip1,
                    ip2=ip2,
                    ip3=ip3,
                    ip4=ip4,
                    ip5=ip5,
                    ip1_arcface_raw=raw_arc,
                    shoes_qa=shoes_qa,
                    attempt=attempt,
                )
                inner_ok = (inner_qa is None) or inner_qa.passed
                if not inner_ok and inner_qa is not None and inner_qa.reason:
                    qa.warnings.append(inner_qa.reason)
                shoes_ok = (shoes_qa is None) or shoes_qa.passed

                sc = (
                    _score_attempt(ip1, ip4, ip5)
                    + (0.0 if inner_ok else 150.0)
                    + (0.0 if shoes_ok else 200.0)
                )
                if best_attempt is None or sc <= best_attempt[0]:
                    best_attempt = (
                        sc,
                        locked.composited,
                        cand_rgb,
                        qa,
                        applied_slot_mask,
                        candidate_layer_mask,
                        pass_backend_used,
                        shoes_qa,
                    )

                telem = {
                    "pass_index": cpass.pass_index,
                    "total_passes": total_passes,
                    "garment_id": cpass.garment_id,
                    "slot": cpass.slot,
                    "backend_used": pass_backend_used,
                    "garment_photo_type": photo_type,
                    "garment_image_kind": g_img_kind,
                    "mask_strategy": cpass.mask_strategy,
                    "attempt": attempt,
                    "seed": pass_seed,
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

                if (
                    inner_ok
                    and shoes_ok
                    and (qa.recommended_action == "advance" or (ip4.passed and ip5.passed))
                ):
                    current_rgb = locked.composited
                    chosen_slot_mask = applied_slot_mask
                    chosen_layer_mask = candidate_layer_mask
                    chosen_backend_used = pass_backend_used
                    if shoes_qa is not None:
                        last_shoes_qa = shoes_qa
                    debug_frames["debug_track2_raw.png"] = cand_rgb
                    last_qa = qa
                    pass_ok = True
                    break
                if attempt == 1:
                    if not inner_ok:
                        force_stronger_clamp = True
                    if not shoes_ok and shoes_qa is not None:
                        print(
                            f"[track2] SHOES QA RETRY (pass {cpass.pass_index} attempt 1 -> 2): "
                            f"error_code={shoes_qa.error_code} seed={pass_seed}->{pass_seed + 1}"
                        )
                    any_retried = True
                    pass_retried = True
                    debug_frames["debug_attempt1_raw.png"] = cand_rgb
                    debug_frames["debug_attempt1_locked.png"] = locked.composited
                    continue
                break

            # P2 Shoes QA fallback (docs/SHOE-LAYER-SPEC.md §4):
            # If the shoes pass failed Shoes QA even after the seed+1 retry on a non-Qwen
            # backend (e.g. fashn15), fall back to the Track-1 Qwen single-pass path and
            # record which backend produced the final result.
            if (
                not pass_ok
                and cpass.slot == "shoes"
                and not self.synthetic_mode
                and last_attempt_shoes_qa is not None
                and not last_attempt_shoes_qa.passed
                and last_attempt_backend != "track1_qwen"
            ):
                fb_reason = last_attempt_shoes_qa.error_code or QA_SHOES_MISSING
                fallback_seed = compute_garment_pass_seed(seed, cpass.garment_id, attempt=3)
                print(
                    f"[track2] SHOES QA FALLBACK (pass {cpass.pass_index}): "
                    f"backend={last_attempt_backend} failed after retry ({fb_reason}); "
                    f"falling back to track1_qwen (seed={fallback_seed})"
                )
                fb_pass_mask = last_attempt_pass_mask or build_mask_for_pass(
                    cpass, landmarks, feather_override_px=cpass.feather_px
                )
                self.adapter._pending_pass_context = {
                    "layer_dict": layer_dict,
                    "size": cpass.size,
                    "raw_styling": raw_styling,
                    "px_per_cm": px_per_cm,
                    "fit_deltas": effective_fit_deltas,
                }
                try:
                    fb_cand_rgb = self.adapter._infer_via_track1_qwen(
                        current_rgb, g_rgb, cpass.slot, seed=fallback_seed
                    )
                finally:
                    self.adapter._pending_pass_context = None

                fb_backend_used = getattr(self.adapter, "last_pass_backend", "track1_qwen")
                fb_cand_perc = self.perception.analyze_person(fb_cand_rgb)
                fb_shoe_slot_m = _extract_slot_garment_mask(
                    fb_cand_perc,
                    "shoes",
                    np.ones_like(fb_cand_perc.garment_mask, dtype=np.float32),
                    fallback_edit_mask=fb_pass_mask.edit_mask,
                )
                fb_garm_for_clamp = np.maximum(fb_cand_perc.garment_mask, fb_shoe_slot_m)
                fb_clamped_garm, _ = _clamp_garment_mask_to_avatar(
                    fb_garm_for_clamp, ref_perc.foreground_matte, radius_px=45
                )
                fb_locked = apply_pixel_lock(
                    original_rgb=avatar_resized,
                    rendered_rgb=fb_cand_rgb,
                    original_identity_mask=ref_perc.identity_lock_mask,
                    rendered_garment_mask=fb_clamped_garm,
                    feather_px=8,
                    neck_band_mask=ref_perc.neck_mask,
                )
                fb_lck_perc = self.perception.analyze_person(fb_locked.composited)
                fb_lck_shoe_m = _extract_slot_garment_mask(
                    fb_lck_perc,
                    "shoes",
                    np.ones_like(fb_lck_perc.garment_mask, dtype=np.float32),
                    fallback_edit_mask=fb_pass_mask.edit_mask,
                )
                fb_lck_garm_clamped, _ = _clamp_garment_mask_to_avatar(
                    np.maximum(fb_lck_perc.garment_mask, fb_lck_shoe_m),
                    ref_perc.foreground_matte,
                    radius_px=45,
                )
                fb_slot_mask = _extract_slot_garment_mask(
                    fb_lck_perc,
                    cpass.slot,
                    fb_lck_garm_clamped,
                    fallback_edit_mask=fb_pass_mask.edit_mask,
                )
                fb_raw_arc = cosine_similarity(ref_perc.face_embedding, fb_cand_perc.face_embedding)
                fb_ip1 = evaluate_ip1_identity_anatomy(
                    ref_perc.face_embedding,
                    fb_lck_perc.face_embedding,
                    ref_perc.keypoints,
                    fb_cand_perc.keypoints,
                    ref_perc.body_height_px,
                )
                fb_ip2 = evaluate_ip2_occlusion_preservation(
                    current_rgb,
                    fb_locked.composited,
                    fb_locked.lock_alpha > 0.9,
                )
                fb_seam = (fb_locked.lock_alpha > 0.08) & (fb_locked.lock_alpha < 0.92)
                fb_ip3 = evaluate_ip3_boundary_coherence(
                    fb_locked.composited,
                    fb_lck_garm_clamped,
                    fb_pass_mask.target_bounds,
                    fb_seam,
                    ref_perc.body_height_px,
                )
                fb_ip4 = evaluate_ip4_vertical_proportions(ref_perc, fb_lck_perc, height)
                fb_rendered_slots = {p.slot for p in executable_passes[: pass_pos + 1]}
                fb_ip5 = evaluate_ip5_garment_fit(
                    ref_perc,
                    fb_lck_perc,
                    height,
                    fit_deltas=effective_fit_deltas,
                    clamped_garment_mask=fb_lck_garm_clamped,
                    active_slots=fb_rendered_slots,
                )
                fb_shoes_qa = evaluate_shoes_qa(fb_lck_perc, ref_perc, img_h=height)
                print(
                    f"[track2] SHOES QA FALLBACK RESULT (pass {cpass.pass_index} backend={fb_backend_used}): "
                    f"passed={fb_shoes_qa.passed} error_code={fb_shoes_qa.error_code} "
                    f"classes={fb_shoes_qa.shoe_classes_detected} px={fb_shoes_qa.shoe_pixel_count} "
                    f"shoe_bottom_y={fb_shoes_qa.shoe_bottom_y} person_lowest_y={fb_shoes_qa.person_lowest_y} "
                    f"delta_px={fb_shoes_qa.floor_delta_px} tol_px={fb_shoes_qa.floor_tolerance_px:.1f}"
                )
                fb_qa = evaluate_inter_pass_gates(
                    ip1=fb_ip1,
                    ip2=fb_ip2,
                    ip3=fb_ip3,
                    ip4=fb_ip4,
                    ip5=fb_ip5,
                    ip1_arcface_raw=fb_raw_arc,
                    shoes_qa=fb_shoes_qa,
                    attempt=2,
                )
                fb_sc = _score_attempt(fb_ip1, fb_ip4, fb_ip5) + (0.0 if fb_shoes_qa.passed else 200.0)
                fb_telem = {
                    "pass_index": cpass.pass_index,
                    "total_passes": total_passes,
                    "garment_id": cpass.garment_id,
                    "slot": cpass.slot,
                    "backend_used": fb_backend_used,
                    "fallback_from_backend": last_attempt_backend,
                    "fallback_reason": fb_reason,
                    "garment_photo_type": photo_type,
                    "garment_image_kind": g_img_kind,
                    "mask_strategy": cpass.mask_strategy,
                    "attempt": 3,
                    "seed": fallback_seed,
                    "score": round(fb_sc, 2),
                    "qa": fb_qa.to_metrics_dict(
                        retried=True,
                        escalated_to_track1=True,
                        pass_count=cpass.pass_index,
                    ),
                }
                pass_telemetry.append(fb_telem)
                if progress_cb is not None:
                    progress_cb(f"pass_{cpass.pass_index}_of_{total_passes}", fb_telem["qa"])

                current_rgb = fb_locked.composited
                chosen_slot_mask = fb_slot_mask
                chosen_layer_mask = fb_slot_mask
                chosen_backend_used = fb_backend_used
                last_shoes_qa = fb_shoes_qa
                last_qa = fb_qa
                shoes_fallback_meta = {
                    "triggered": True,
                    "from_backend": last_attempt_backend,
                    "to_backend": fb_backend_used,
                    "reason": fb_reason,
                }
                any_retried = True
                pass_retried = True
                pass_ok = True
                debug_frames["debug_track2_raw.png"] = fb_cand_rgb

            if not pass_ok:
                if best_attempt is not None and not allow_track1_escalation:
                    (
                        _,
                        best_locked,
                        best_raw,
                        best_qa,
                        best_slot_mask,
                        best_layer_mask,
                        best_backend,
                        best_shoes_qa,
                    ) = best_attempt
                    current_rgb = best_locked
                    chosen_slot_mask = best_slot_mask
                    chosen_layer_mask = best_layer_mask
                    chosen_backend_used = best_backend
                    if best_shoes_qa is not None:
                        last_shoes_qa = best_shoes_qa
                    pass_backends[cpass.slot] = chosen_backend_used
                    debug_frames["debug_track2_raw.png"] = best_raw
                    last_qa = best_qa
                    _record_carried_mask(cpass.slot, chosen_slot_mask, cpass.pass_index)
                    _store_completed_pass_prefix(pass_pos, cpass, best_qa, retried_flag=True)
                    # Extract layer assets when a soft-failed pass still satisfies the
                    # cacheable QA policy (face/head intact with soft warnings, e.g.
                    # non-neutral poses failing standing IP-3/IP-5 checks). Catastrophic
                    # QA failures are rejected inside _store_completed_pass_layer_asset()
                    # via is_pass_qa_cacheable().
                    _store_completed_pass_layer_asset(
                        pass_pos,
                        cpass,
                        best_qa,
                        retried_flag=True,
                        pass_layer_mask=chosen_layer_mask,
                    )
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
                pass_backends[cpass.slot] = "track1_qwen"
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
                    prefix_cache_hit=prefix_cache_hit,
                    prefix_passes_skipped=prefix_passes_skipped,
                    prefix_cache_key=matched_prefix_key,
                    layer_assets_written=layer_assets_written,
                    layer_assets=layer_assets,
                    pass_backends=dict(pass_backends),
                )

            pass_backends[cpass.slot] = chosen_backend_used
            _record_carried_mask(cpass.slot, chosen_slot_mask, cpass.pass_index)
            _store_completed_pass_prefix(
                pass_pos,
                cpass,
                last_qa,
                retried_flag=pass_retried,
            )
            _store_completed_pass_layer_asset(
                pass_pos,
                cpass,
                last_qa,
                retried_flag=pass_retried,
                pass_layer_mask=chosen_layer_mask,
            )

        # P4 accessories post-pass hook: run ONE combined Qwen edit pass on the
        # final compiled render when accessory items are provided (not individual layers).
        accessories_post_pass_meta: Optional[Dict[str, Any]] = None
        if plan.accessories_post_pass and plan.accessories_post_pass.items:
            acc_dicts = [
                {
                    "garment_id": it.garment_id,
                    "slot": "accessories",
                    "category": it.category,
                    "size": it.size,
                }
                for it in plan.accessories_post_pass.items
            ]
            current_rgb, accessories_post_pass_meta = self.track1_fallback.apply_accessories_post_pass(
                current_rgb,
                garment_images_by_id,
                acc_dicts,
                seed=seed + 777,
                width=width,
                height=height,
            )
            if accessories_post_pass_meta.get("ran"):
                pass_telemetry.append(
                    {
                        "pass_type": "accessories_post_pass",
                        "slot": "accessories",
                        "backend_used": accessories_post_pass_meta.get("backend", "track1_qwen"),
                        "garment_ids": accessories_post_pass_meta.get("garment_ids", []),
                        "item_count": accessories_post_pass_meta.get("item_count", 0),
                        "pass_count": 1,
                    }
                )
                if progress_cb is not None:
                    progress_cb("accessories_post_pass", {"passed": True, "pass_count": 1})

        if last_qa is not None:
            final_qa = last_qa.to_metrics_dict(
                retried=any_retried,
                escalated_to_track1=bool(shoes_fallback_meta is not None),
                pass_count=total_passes,
            )
        elif cached_prefix_qa is not None:
            final_qa = {
                **cached_prefix_qa,
                "passed": bool(cached_prefix_qa.get("passed", True)),
                "pass_count": total_passes,
                "prefix_cache_hit": True,
                "prefix_passes_skipped": prefix_passes_skipped,
            }
        else:
            final_qa = {"passed": True, "pass_count": 0}
        if pass_backends:
            final_qa["pass_backends"] = dict(pass_backends)
            if "shoes" in pass_backends:
                final_qa["shoes_backend_used"] = pass_backends["shoes"]
        if shoes_fallback_meta is not None:
            final_qa["shoes_fallback"] = dict(shoes_fallback_meta)
        if last_shoes_qa is not None and "shoes_qa_passed" not in final_qa:
            final_qa.update(
                {
                    "shoes_qa_passed": last_shoes_qa.passed,
                    "shoes_qa_error_code": last_shoes_qa.error_code,
                    "shoes_qa_shoe_classes": list(last_shoes_qa.shoe_classes_detected),
                    "shoes_qa_shoe_pixel_count": last_shoes_qa.shoe_pixel_count,
                    "shoes_qa_shoe_bottom_y": (
                        round(last_shoes_qa.shoe_bottom_y, 1)
                        if last_shoes_qa.shoe_bottom_y is not None
                        else None
                    ),
                    "shoes_qa_person_lowest_y": (
                        round(last_shoes_qa.person_lowest_y, 1)
                        if last_shoes_qa.person_lowest_y is not None
                        else None
                    ),
                    "shoes_qa_floor_delta_px": (
                        round(last_shoes_qa.floor_delta_px, 1)
                        if last_shoes_qa.floor_delta_px is not None
                        else None
                    ),
                    "shoes_qa_floor_tolerance_px": round(last_shoes_qa.floor_tolerance_px, 1),
                }
            )
        return Track2DAGResult(
            render_rgb=current_rgb,
            engine_used=f"track2_vton_{self.backend}",
            backend=self.backend,
            compiled_plan=plan.to_summary_dict(),
            pass_telemetry=pass_telemetry,
            inter_pass_qa=final_qa,
            retried=any_retried,
            escalated_to_track1=bool(shoes_fallback_meta is not None),
            latency_sec=round(time.time() - t0, 2),
            debug_frames=debug_frames if upload_debug_images else {},
            prefix_cache_hit=prefix_cache_hit,
            prefix_passes_skipped=prefix_passes_skipped,
            prefix_cache_key=matched_prefix_key,
            layer_assets_written=layer_assets_written,
            layer_assets=layer_assets,
            accessories_post_pass=accessories_post_pass_meta,
            pass_backends=dict(pass_backends),
        )
