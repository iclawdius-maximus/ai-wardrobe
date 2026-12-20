"""Metric Fit Guide Projector & Deterministic Multi-Garment Mask Generators (V2 §3A & §3B).

Projects real physical garment dimensions (`specs_cm`) onto avatar pixel coordinates
using Stage 2 `px_per_cm` calibration + `DWPose` keypoints, and builds deterministic
float32 `[0.0, 1.0]` inpainting/occlusion masks:
  - `full_bottom` and `waistband_override` (tucked shirt pixel-lock above waist_row - 12px)
  - `full_torso` (inner_top with pixel-lock below top_hem_row + 12px)
  - `split_lapel_hollow_center` (open outerwear freezing central ~36% corridor + 16–20px feather)
  - `closed_outerwear_dilated` (zipped/buttoned outerwear dilated by stacked ease)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from .zindex_compiler import (
    CompiledPass,
    StylingFlags,
    build_shoes_prompt_clause,
    format_ankle_break_phrase,
)


@dataclass(frozen=True)
class BodyLandmarksPx:
    """Canonical avatar pixel landmarks derived from DWPose + SegFormer."""

    width: int
    height: int
    px_per_cm: float
    center_x: int
    shoulder_y: int
    shoulder_left_x: int
    shoulder_right_x: int
    waist_y: int
    hip_y: int
    hip_left_x: int
    hip_right_x: int
    wrist_left_y: int
    wrist_right_y: int
    ankle_y: int


@dataclass(frozen=True)
class GarmentMetricBoundsPx:
    """Projected pixel bounding box for one garment pass (used by mask gen & IP-3 QA)."""

    slot: str
    top_y: int
    bottom_y: int
    left_x: int
    right_x: int
    sleeve_end_y: Optional[int] = None


@dataclass(frozen=True)
class GeneratedPassMask:
    """Output mask bundle for one Track 2 DAG pass."""

    edit_mask: np.ndarray  # float32 [H, W] in [0, 1]; 1 = synthesize, 0 = freeze
    protected_mask: np.ndarray  # bool [H, W]; strict pixel-lock verification region for IP-2
    seam_band_mask: np.ndarray  # bool [H, W]; boundary strip for IP-3 Sobel halo check
    target_bounds: GarmentMetricBoundsPx
    metadata: Dict[str, Any]


def landmarks_from_keypoints(
    keypoints: Dict[str, Tuple[float, float]],
    width: int,
    height: int,
    px_per_cm: float,
) -> BodyLandmarksPx:
    """Convert DWPose/RTMPose named keypoints dict into BodyLandmarksPx with safe defaults."""

    def kp(name: str, fallback_x: float, fallback_y: float) -> Tuple[int, int]:
        pt = keypoints.get(name)
        if pt is None:
            return int(round(fallback_x)), int(round(fallback_y))
        return int(round(pt[0])), int(round(pt[1]))

    ls_x, ls_y = kp("left_shoulder", width * 0.36, height * 0.23)
    rs_x, rs_y = kp("right_shoulder", width * 0.64, height * 0.23)
    lh_x, lh_y = kp("left_hip", width * 0.40, height * 0.50)
    rh_x, rh_y = kp("right_hip", width * 0.60, height * 0.50)
    _, lw_y = kp("left_wrist", width * 0.28, height * 0.52)
    _, rw_y = kp("right_wrist", width * 0.72, height * 0.52)
    _, la_y = kp("left_ankle", width * 0.43, height * 0.88)
    _, ra_y = kp("right_ankle", width * 0.57, height * 0.88)

    shoulder_left = min(ls_x, rs_x)
    shoulder_right = max(ls_x, rs_x)
    hip_left = min(lh_x, rh_x)
    hip_right = max(lh_x, rh_x)
    shoulder_y = int(round((ls_y + rs_y) * 0.5))
    hip_y = int(round((lh_y + rh_y) * 0.5))
    waist_y = int(round(shoulder_y + (hip_y - shoulder_y) * 0.68))
    center_x = int(round((shoulder_left + shoulder_right + hip_left + hip_right) * 0.25))
    ankle_y = int(round((la_y + ra_y) * 0.5))

    return BodyLandmarksPx(
        width=width,
        height=height,
        px_per_cm=max(px_per_cm, 1.0),
        center_x=center_x,
        shoulder_y=shoulder_y,
        shoulder_left_x=shoulder_left,
        shoulder_right_x=shoulder_right,
        waist_y=waist_y,
        hip_y=hip_y,
        hip_left_x=hip_left,
        hip_right_x=hip_right,
        wrist_left_y=lw_y,
        wrist_right_y=rw_y,
        ankle_y=ankle_y,
    )


def _clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def project_garment_metric_bounds(
    landmarks: BodyLandmarksPx,
    slot: str,
    specs_cm: Optional[Dict[str, float]] = None,
    dilation_cm: float = 0.0,
) -> GarmentMetricBoundsPx:
    """Project real garment cm specs to avatar pixel rows/columns via `px_per_cm`."""
    specs = specs_cm or {}
    ppc = landmarks.px_per_cm
    w, h = landmarks.width, landmarks.height
    dil_px = int(round(dilation_cm * ppc))

    if slot == "shoes":
        top_y = _clamp_int(landmarks.ankle_y - int(round(6.0 * ppc)), landmarks.hip_y + 20, h - 1)
        bottom_y = h - 1
        half_foot_w = max(
            int(round((landmarks.hip_right_x - landmarks.hip_left_x) * 0.80)),
            int(round(16.0 * ppc)),
        )
        left_x = _clamp_int(landmarks.center_x - half_foot_w - dil_px, 0, w - 1)
        right_x = _clamp_int(landmarks.center_x + half_foot_w + dil_px, 0, w - 1)
        return GarmentMetricBoundsPx(slot=slot, top_y=top_y, bottom_y=bottom_y, left_x=left_x, right_x=right_x)

    if slot == "bottom":
        rise_cm = specs.get("riseCm", specs.get("rise_cm", 27.0))
        inseam_cm = specs.get("inseamCm", specs.get("inseam_cm", 76.0))
        crotch_y = landmarks.hip_y + int(round(6.0 * ppc))
        top_y = _clamp_int(crotch_y - rise_cm * ppc, landmarks.waist_y - int(4 * ppc), landmarks.hip_y)
        bottom_y = _clamp_int(crotch_y + inseam_cm * ppc, landmarks.hip_y + 20, h - 1)
        half_hip_w = max(
            int(round((landmarks.hip_right_x - landmarks.hip_left_x) * 0.72)),
            int(round(specs.get("hipCm", specs.get("hip_cm", 100.0)) * ppc * 0.19)),
        )
        left_x = _clamp_int(landmarks.center_x - half_hip_w - dil_px, 0, w - 1)
        right_x = _clamp_int(landmarks.center_x + half_hip_w + dil_px, 0, w - 1)
        return GarmentMetricBoundsPx(slot=slot, top_y=top_y, bottom_y=bottom_y, left_x=left_x, right_x=right_x)

    if slot == "legwear":
        rise_cm = specs.get("riseCm", specs.get("rise_cm", 25.0))
        crotch_y = landmarks.hip_y + int(round(5.0 * ppc))
        top_y = _clamp_int(crotch_y - rise_cm * ppc, landmarks.waist_y - int(3 * ppc), landmarks.hip_y)
        bottom_y = _clamp_int(landmarks.ankle_y + int(round(3.0 * ppc)), landmarks.hip_y + 20, h - 1)
        half_leg_w = max(
            int(round((landmarks.hip_right_x - landmarks.hip_left_x) * 0.64)),
            int(round(specs.get("hipCm", specs.get("hip_cm", 94.0)) * ppc * 0.17)),
        )
        left_x = _clamp_int(landmarks.center_x - half_leg_w - dil_px, 0, w - 1)
        right_x = _clamp_int(landmarks.center_x + half_leg_w + dil_px, 0, w - 1)
        return GarmentMetricBoundsPx(slot=slot, top_y=top_y, bottom_y=bottom_y, left_x=left_x, right_x=right_x)

    if slot == "base_layer":
        body_len_cm = specs.get("bodyLengthCm", specs.get("body_length_cm", 60.0))
        top_y = _clamp_int(landmarks.shoulder_y - int(2.0 * ppc), 0, h - 1)
        bottom_y = _clamp_int(landmarks.shoulder_y + body_len_cm * ppc, landmarks.waist_y, h - 1)
        shoulder_span = landmarks.shoulder_right_x - landmarks.shoulder_left_x
        half_w = max(12, int(round(shoulder_span * 0.62)))
        left_x = _clamp_int(landmarks.center_x - half_w - dil_px, 0, w - 1)
        right_x = _clamp_int(landmarks.center_x + half_w + dil_px, 0, w - 1)
        return GarmentMetricBoundsPx(slot=slot, top_y=top_y, bottom_y=bottom_y, left_x=left_x, right_x=right_x)

    if slot == "one_piece":
        body_len_cm = specs.get("bodyLengthCm", specs.get("body_length_cm", 115.0))
        top_y = _clamp_int(landmarks.shoulder_y - int(2.5 * ppc), 0, h - 1)
        bottom_y = _clamp_int(landmarks.shoulder_y + body_len_cm * ppc, landmarks.hip_y, h - 1)
        half_w = int(round((landmarks.shoulder_right_x - landmarks.shoulder_left_x) * 0.78))
        left_x = _clamp_int(landmarks.center_x - half_w - dil_px, 0, w - 1)
        right_x = _clamp_int(landmarks.center_x + half_w + dil_px, 0, w - 1)
        return GarmentMetricBoundsPx(slot=slot, top_y=top_y, bottom_y=bottom_y, left_x=left_x, right_x=right_x)

    # inner_top | mid_layer | outerwear
    default_len = 68.0 if slot == "inner_top" else (72.0 if slot == "mid_layer" else 74.0)
    body_len_cm = specs.get("bodyLengthCm", specs.get("body_length_cm", default_len))
    sleeve_cm = specs.get("sleeveCm", specs.get("sleeve_cm", 23.0 if slot == "inner_top" else 63.0))

    top_y = _clamp_int(landmarks.shoulder_y - int(3.0 * ppc), 0, h - 1)
    bottom_y = _clamp_int(landmarks.shoulder_y + body_len_cm * ppc, landmarks.waist_y - 10, h - 1)
    sleeve_end_y = _clamp_int(landmarks.shoulder_y + sleeve_cm * ppc * 0.88, landmarks.shoulder_y + 15, h - 1)

    shoulder_span = landmarks.shoulder_right_x - landmarks.shoulder_left_x
    arm_pad_px = int(round(shoulder_span * (0.42 if sleeve_cm > 35 else 0.30)))
    left_x = _clamp_int(landmarks.shoulder_left_x - arm_pad_px - dil_px, 0, w - 1)
    right_x = _clamp_int(landmarks.shoulder_right_x + arm_pad_px + dil_px, 0, w - 1)

    return GarmentMetricBoundsPx(
        slot=slot,
        top_y=top_y,
        bottom_y=bottom_y,
        left_x=left_x,
        right_x=right_x,
        sleeve_end_y=sleeve_end_y,
    )


def _feather_mask(binary_mask: np.ndarray, feather_px: int) -> np.ndarray:
    mask_f = binary_mask.astype(np.float32)
    if feather_px <= 0:
        return np.clip(mask_f, 0.0, 1.0)
    sigma = max(0.5, feather_px / 3.0)
    blurred = gaussian_filter(mask_f, sigma=sigma)
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def _extract_seam_band(mask_f: np.ndarray) -> np.ndarray:
    """Boolean band along mask transition edge (0.08 < m < 0.92) for IP-3 Sobel check."""
    band = (mask_f > 0.08) & (mask_f < 0.92)
    if not np.any(band):
        gx = np.abs(np.diff(mask_f, axis=1, prepend=mask_f[:, :1]))
        gy = np.abs(np.diff(mask_f, axis=0, prepend=mask_f[:1, :]))
        band = (gx + gy) > 0.1
    return band


def build_bottom_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    waistband_override: bool = False,
    tuck_transition_band_px: int = 12,
    feather_px: int = 8,
) -> GeneratedPassMask:
    """Build full bottom mask or tucked waistband-override mask with upper pixel-lock."""
    bounds = project_garment_metric_bounds(landmarks, "bottom", specs_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)

    waist_row = bounds.top_y
    raw[waist_row : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0
    edit_mask = _feather_mask(raw, feather_px)

    if waistband_override:
        # V2 §3B Case 2: +12px soft tuck-blousing transition band above waist_row;
        # EVERYTHING above waist_row - tuck_transition_band_px is strictly pixel-locked (0.0)!
        lock_cutoff_y = max(0, waist_row - tuck_transition_band_px)
        edit_mask[:lock_cutoff_y, :] = 0.0
        if waist_row > lock_cutoff_y:
            ramp = np.linspace(0.0, 1.0, waist_row - lock_cutoff_y, dtype=np.float32)[:, None]
            edit_mask[lock_cutoff_y:waist_row, bounds.left_x : bounds.right_x + 1] = ramp

    protected = edit_mask < 0.02
    if waistband_override:
        lock_cutoff_y = max(0, waist_row - tuck_transition_band_px)
        protected[:lock_cutoff_y, :] = True

    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={
            "strategy": "waistband_override" if waistband_override else "full_bottom",
            "waist_row": waist_row,
            "lock_cutoff_y": max(0, waist_row - tuck_transition_band_px) if waistband_override else None,
        },
    )


def build_inner_top_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    freeze_below_hem_pad_px: int = 12,
    feather_px: int = 8,
) -> GeneratedPassMask:
    """Build metric-scaled inner top mask with lower-leg pixel-lock below hem + 12px."""
    bounds = project_garment_metric_bounds(landmarks, "inner_top", specs_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)
    raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0

    edit_mask = _feather_mask(raw, feather_px)
    lower_lock_y = min(h, bounds.bottom_y + freeze_below_hem_pad_px)
    edit_mask[lower_lock_y:, :] = 0.0

    protected = edit_mask < 0.02
    protected[lower_lock_y:, :] = True

    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={
            "strategy": "full_torso",
            "lower_lock_y": lower_lock_y,
        },
    )


def build_split_lapel_open_outerwear_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    corridor_freeze_ratio: float = 0.36,
    feather_px: int = 18,
    dilation_cm: float = 2.5,
) -> GeneratedPassMask:
    """Build Split-Lapel Hollow-Center Occlusion Mask for open jackets/cardigans (V2 §3B).

    - Covers shoulders, sleeves, and outer left/right front jacket panels + coat drop.
    - Explicitly freezes (edit_mask == 0.0) the central chest/waistband corridor
      (`corridor_freeze_ratio` of torso width, default 36%) so inner tee graphics
      and tucked waistbands remain verbatim.
    - Applies a 16–20 px soft feather along the inner lapel edge for realistic cast shadow.
    """
    bounds = project_garment_metric_bounds(landmarks, "outerwear", specs_cm, dilation_cm=dilation_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)

    # Full outerwear silhouette
    raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0

    # Carve out hollow central chest/waistband corridor below collar neckline
    torso_width = max(1, landmarks.shoulder_right_x - landmarks.shoulder_left_x)
    corridor_half_w = int(round(torso_width * corridor_freeze_ratio * 0.5))
    corridor_left = max(0, landmarks.center_x - corridor_half_w)
    corridor_right = min(w, landmarks.center_x + corridor_half_w)
    collar_top_y = min(bounds.bottom_y, landmarks.shoulder_y + int(round(4.0 * landmarks.px_per_cm)))

    raw[collar_top_y : bounds.bottom_y + 1, corridor_left:corridor_right] = 0.0

    edit_mask = _feather_mask(raw, feather_px)

    # Guarantee hard inner core of central corridor stays strictly frozen (0.0)
    core_inset = max(2, feather_px // 2)
    core_left = min(landmarks.center_x, corridor_left + core_inset)
    core_right = max(landmarks.center_x + 1, corridor_right - core_inset)
    if core_right > core_left:
        edit_mask[collar_top_y : bounds.bottom_y + 1, core_left:core_right] = 0.0

    # Freeze lower legs below coat hem + 12px
    lower_lock_y = min(h, bounds.bottom_y + 12)
    edit_mask[lower_lock_y:, :] = 0.0

    protected = edit_mask < 0.02
    if core_right > core_left:
        protected[collar_top_y : bounds.bottom_y + 1, core_left:core_right] = True
    protected[lower_lock_y:, :] = True

    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={
            "strategy": "split_lapel_hollow_center",
            "corridor_left": corridor_left,
            "corridor_right": corridor_right,
            "core_left": core_left,
            "core_right": core_right,
            "collar_top_y": collar_top_y,
            "feather_px": feather_px,
        },
    )


def build_closed_outerwear_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    dilation_cm: float = 4.0,
    feather_px: int = 10,
) -> GeneratedPassMask:
    """Build closed (zipped/buttoned) outerwear mask dilated by stacked inner ease (+3–5 cm)."""
    bounds = project_garment_metric_bounds(landmarks, "outerwear", specs_cm, dilation_cm=dilation_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)
    raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0

    # Preserve small collar peek at top center neck
    neck_half_w = max(8, int(round((landmarks.shoulder_right_x - landmarks.shoulder_left_x) * 0.14)))
    neck_bottom = min(h, landmarks.shoulder_y + int(round(3.5 * landmarks.px_per_cm)))
    raw[
        bounds.top_y : neck_bottom,
        max(0, landmarks.center_x - neck_half_w) : min(w, landmarks.center_x + neck_half_w),
    ] = 0.0

    edit_mask = _feather_mask(raw, feather_px)
    lower_lock_y = min(h, bounds.bottom_y + 12)
    edit_mask[lower_lock_y:, :] = 0.0

    protected = edit_mask < 0.02
    protected[lower_lock_y:, :] = True

    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={
            "strategy": "closed_outerwear_dilated",
            "dilation_cm": dilation_cm,
            "lower_lock_y": lower_lock_y,
        },
    )


def build_shoes_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    feather_px: int = 6,
) -> GeneratedPassMask:
    """Build footwear region mask anchored at ankle-to-floor plane."""
    bounds = project_garment_metric_bounds(landmarks, "shoes", specs_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)
    raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0
    edit_mask = _feather_mask(raw, feather_px)
    upper_lock_y = max(0, bounds.top_y - feather_px)
    edit_mask[:upper_lock_y, :] = 0.0
    protected = edit_mask < 0.02
    protected[:upper_lock_y, :] = True
    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={"strategy": "footwear_region", "upper_lock_y": upper_lock_y},
    )


def build_legwear_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    feather_px: int = 6,
) -> GeneratedPassMask:
    """Build skin-tight legwear mask from natural waist/rise to ankle."""
    bounds = project_garment_metric_bounds(landmarks, "legwear", specs_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)
    raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0
    edit_mask = _feather_mask(raw, feather_px)
    upper_lock_y = max(0, bounds.top_y - feather_px)
    edit_mask[:upper_lock_y, :] = 0.0
    protected = edit_mask < 0.02
    protected[:upper_lock_y, :] = True
    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={"strategy": "legwear_skintight", "upper_lock_y": upper_lock_y},
    )


def build_base_layer_mask(
    landmarks: BodyLandmarksPx,
    specs_cm: Optional[Dict[str, float]] = None,
    *,
    feather_px: int = 8,
) -> GeneratedPassMask:
    """Build close-fitting base_layer mask (slip/camisole/bodysuit) with clean neckline."""
    bounds = project_garment_metric_bounds(landmarks, "base_layer", specs_cm)
    h, w = landmarks.height, landmarks.width
    raw = np.zeros((h, w), dtype=np.float32)
    raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0
    edit_mask = _feather_mask(raw, feather_px)
    lower_lock_y = min(h, bounds.bottom_y + 12)
    edit_mask[lower_lock_y:, :] = 0.0
    protected = edit_mask < 0.02
    protected[lower_lock_y:, :] = True
    return GeneratedPassMask(
        edit_mask=edit_mask,
        protected_mask=protected,
        seam_band_mask=_extract_seam_band(edit_mask),
        target_bounds=bounds,
        metadata={"strategy": "base_layer_fitted", "lower_lock_y": lower_lock_y},
    )


def build_mask_for_pass(
    compiled_pass: CompiledPass,
    landmarks: BodyLandmarksPx,
    *,
    feather_override_px: Optional[int] = None,
) -> GeneratedPassMask:
    """Dispatch deterministic mask builder for any CompiledPass."""
    specs = compiled_pass.layer.specs_cm if compiled_pass.layer else {}
    feather = feather_override_px if feather_override_px is not None else compiled_pass.feather_px
    strat = compiled_pass.mask_strategy

    if strat == "footwear_region":
        return build_shoes_mask(landmarks, specs, feather_px=feather)
    if strat == "legwear_skintight":
        return build_legwear_mask(landmarks, specs, feather_px=feather)
    if strat == "base_layer_fitted":
        return build_base_layer_mask(landmarks, specs, feather_px=feather)
    if strat == "waistband_override":
        return build_bottom_mask(
            landmarks,
            specs,
            waistband_override=True,
            tuck_transition_band_px=compiled_pass.tuck_transition_band_px or 12,
            feather_px=feather,
        )
    if strat == "full_bottom":
        return build_bottom_mask(landmarks, specs, waistband_override=False, feather_px=feather)
    if strat == "split_lapel_hollow_center" or strat == "mid_layer_open":
        return build_split_lapel_open_outerwear_mask(
            landmarks,
            specs,
            corridor_freeze_ratio=compiled_pass.central_corridor_freeze_ratio or 0.36,
            feather_px=feather,
            dilation_cm=compiled_pass.dilation_cm,
        )
    if strat == "closed_outerwear_dilated" or strat == "mid_layer_closed":
        return build_closed_outerwear_mask(
            landmarks,
            specs,
            dilation_cm=compiled_pass.dilation_cm or 3.5,
            feather_px=feather,
        )
    if strat == "one_piece_full":
        bounds = project_garment_metric_bounds(landmarks, "one_piece", specs)
        raw = np.zeros((landmarks.height, landmarks.width), dtype=np.float32)
        raw[bounds.top_y : bounds.bottom_y + 1, bounds.left_x : bounds.right_x + 1] = 1.0
        edit_mask = _feather_mask(raw, feather)
        return GeneratedPassMask(
            edit_mask=edit_mask,
            protected_mask=edit_mask < 0.02,
            seam_band_mask=_extract_seam_band(edit_mask),
            target_bounds=bounds,
            metadata={"strategy": "one_piece_full"},
        )
    return build_inner_top_mask(landmarks, specs, feather_px=feather)


# Standard US garment spec table (cm) for deriving keyed fit deltas when a payload
# supplies only size labels (e.g. 'M', 'L', '32x30') without explicit specs_cm.
GARMENT_SIZE_CHART_CM: Dict[str, Dict[str, Dict[str, float]]] = {
    "inner_top": {
        "XS": {"shoulder_cm": 42.0, "chest_cm": 92.0, "length_cm": 66.0},
        "S": {"shoulder_cm": 44.0, "chest_cm": 97.0, "length_cm": 68.0},
        "M": {"shoulder_cm": 46.0, "chest_cm": 102.0, "length_cm": 70.0},
        "L": {"shoulder_cm": 48.5, "chest_cm": 108.0, "length_cm": 72.5},
        "XL": {"shoulder_cm": 51.0, "chest_cm": 115.0, "length_cm": 75.0},
        "XXL": {"shoulder_cm": 53.5, "chest_cm": 122.0, "length_cm": 77.0},
        "2XL": {"shoulder_cm": 53.5, "chest_cm": 122.0, "length_cm": 77.0},
    },
    "mid_layer": {
        "XS": {"shoulder_cm": 43.0, "chest_cm": 97.0, "length_cm": 67.0},
        "S": {"shoulder_cm": 45.0, "chest_cm": 102.0, "length_cm": 69.0},
        "M": {"shoulder_cm": 47.5, "chest_cm": 108.0, "length_cm": 71.0},
        "L": {"shoulder_cm": 50.0, "chest_cm": 115.0, "length_cm": 73.5},
        "XL": {"shoulder_cm": 52.5, "chest_cm": 122.0, "length_cm": 76.0},
        "XXL": {"shoulder_cm": 55.0, "chest_cm": 129.0, "length_cm": 78.0},
        "2XL": {"shoulder_cm": 55.0, "chest_cm": 129.0, "length_cm": 78.0},
    },
    "outerwear": {
        "XS": {"shoulder_cm": 44.0, "chest_cm": 102.0, "length_cm": 66.0},
        "S": {"shoulder_cm": 46.0, "chest_cm": 108.0, "length_cm": 68.0},
        "M": {"shoulder_cm": 48.0, "chest_cm": 112.0, "length_cm": 70.0},
        "L": {"shoulder_cm": 50.5, "chest_cm": 120.0, "length_cm": 72.5},
        "XL": {"shoulder_cm": 53.0, "chest_cm": 127.0, "length_cm": 75.0},
        "XXL": {"shoulder_cm": 55.5, "chest_cm": 134.0, "length_cm": 77.0},
        "2XL": {"shoulder_cm": 55.5, "chest_cm": 134.0, "length_cm": 77.0},
    },
    "bottom": {
        "XS": {"waist_cm": 73.5, "hip_cm": 91.5, "inseam_cm": 76.0},
        "S": {"waist_cm": 78.5, "hip_cm": 96.5, "inseam_cm": 76.0},
        "M": {"waist_cm": 84.0, "hip_cm": 102.0, "inseam_cm": 78.0},
        "L": {"waist_cm": 89.0, "hip_cm": 107.0, "inseam_cm": 80.0},
        "XL": {"waist_cm": 96.5, "hip_cm": 114.0, "inseam_cm": 81.0},
        "XXL": {"waist_cm": 104.0, "hip_cm": 121.0, "inseam_cm": 81.0},
        "2XL": {"waist_cm": 104.0, "hip_cm": 121.0, "inseam_cm": 81.0},
    },
}


def _lookup_garment_specs_cm(slot: str, size_label: str, explicit_specs: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """Resolve garment cm measurements from explicit specs_cm or size label (e.g. 'M', '32x30')."""
    import re

    specs: Dict[str, float] = {}
    slot_key = slot if slot in GARMENT_SIZE_CHART_CM else ("inner_top" if slot != "bottom" else "bottom")
    sz = (size_label or "M").strip().upper()

    if slot_key == "bottom":
        m = re.match(r"^\s*(\d{2})(?:\s*[xX/]\s*(\d{2}))?\s*$", sz)
        if m:
            waist_in = float(m.group(1))
            inseam_in = float(m.group(2)) if m.group(2) else 30.0
            waist_cm = round(waist_in * 2.54, 1)
            specs = {
                "waist_cm": waist_cm,
                "hip_cm": round(waist_cm + 18.0, 1),
                "inseam_cm": round(inseam_in * 2.54, 1),
            }
        else:
            specs = dict(GARMENT_SIZE_CHART_CM["bottom"].get(sz, GARMENT_SIZE_CHART_CM["bottom"]["M"]))
    else:
        chart = GARMENT_SIZE_CHART_CM.get(slot_key, GARMENT_SIZE_CHART_CM["inner_top"])
        specs = dict(chart.get(sz, chart["M"]))

    if explicit_specs:
        for dst, keys in (
            ("shoulder_cm", ("shoulder_cm", "shoulderCm")),
            ("chest_cm", ("chest_cm", "chestCm")),
            ("waist_cm", ("waist_cm", "waistCm")),
            ("hip_cm", ("hip_cm", "hipCm")),
            ("inseam_cm", ("inseam_cm", "inseamCm")),
            ("length_cm", ("length_cm", "bodyLengthCm", "body_length_cm")),
        ):
            for k in keys:
                val = explicit_specs.get(k)
                if isinstance(val, (int, float)):
                    specs[dst] = float(val)
                    break
    return specs


def _resolve_layer_category(layer: Optional[Dict[str, Any]]) -> str:
    """Resolve optional garment category hint (e.g. 'skirt', 'midi_skirt', 'jeans') from layer or nested garment dict."""
    if not isinstance(layer, dict):
        return ""
    garment = layer.get("garment")
    garment_dict = garment if isinstance(garment, dict) else {}
    for candidate in (layer.get("category"), garment_dict.get("category")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip().lower()
    return ""


def _is_skirt_category(category: str) -> bool:
    """Return True when a garment category hint denotes a skirt subtype."""
    return "skirt" in (category or "").strip().lower()


def _skirt_length_descriptor(category: str) -> str:
    """Map a skirt category hint (e.g. 'midi_skirt', 'pencil skirt') to concise natural phrasing."""
    c = (category or "").strip().lower()
    for token, label in (
        ("mini", "mini skirt"),
        ("midi", "midi skirt"),
        ("maxi", "maxi skirt"),
        ("pencil", "pencil skirt"),
        ("pleated", "pleated skirt"),
        ("a-line", "A-line skirt"),
        ("a_line", "A-line skirt"),
    ):
        if token in c:
            return label
    return "skirt"


def _classify_keyed_fit_verdict(ease_cm: float, slot: str, category: str = "") -> Tuple[str, str]:
    """Map net ease (cm) to (FitVerdict, concise drape cue) matching fit_engine.py thresholds."""
    if slot == "bottom":
        if _is_skirt_category(category):
            if ease_cm < 0.5:
                return "Fitted", "snug fitted waistband with smooth skirt fall and clean even skirt hem"
            if ease_cm < 3.5:
                return "Fitted", "close fitted waist with clean natural skirt drape"
            if ease_cm < 7.0:
                return "Tailored", "tailored waist with natural skirt sweep and even hem"
            if ease_cm < 12.0:
                return "Relaxed", "relaxed skirt drape with gentle volume"
            return "Oversized", "full flowing skirt drape"
        if ease_cm < 0.5:
            return "Fitted", "snug fitted cut through waist and thighs with clean straight leg, not baggy"
        if ease_cm < 3.5:
            return "Fitted", "close fitted waist and thigh silhouette matching natural leg width, not oversized"
        if ease_cm < 7.0:
            return "Tailored", "tailored straight-leg drape following natural leg contours"
        if ease_cm < 12.0:
            return "Relaxed", "relaxed straight-leg drape with modest room"
        return "Oversized", "loose relaxed drape"

    if slot == "outerwear":
        if ease_cm < 4.0:
            return "Fitted", "close fitted cut through shoulders and chest over inner layer"
        if ease_cm < 10.0:
            return "Tailored", "tailored fit through shoulders and chest, sits close without bulk"
        if ease_cm < 20.0:
            return "Relaxed", "relaxed fit through chest and shoulders over inner tee without bulky oversizing"
        return "Oversized", "generous oversized outer drape"

    # inner_top | mid_layer | one_piece
    if ease_cm < 1.5:
        return "Fitted", "close-fitting cut hugging torso contours, garment sits close"
    if ease_cm < 6.0:
        return "Fitted", "fitted silhouette sitting close to chest and shoulders with natural shoulder seam alignment, not oversized"
    if ease_cm < 11.5:
        return "Tailored", "tailored regular fit sitting smoothly over torso without excess drape"
    if ease_cm < 17.5:
        return "Relaxed", "relaxed fit through chest with light drape"
    return "Oversized", "oversized boxy drape"


def derive_keyed_fit_deltas(
    layers: List[Dict[str, Any]],
    keypoints: Dict[str, Tuple[float, float]],
    width: int,
    height: int,
    px_per_cm: float,
    silhouette_widths_px: Optional[Dict[str, float]] = None,
    *,
    body_top_y: Optional[float] = None,
    body_height_px: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Derive per-garment fit_deltas from payload size labels + avatar keypoints via px_per_cm.

    Fills the normal-path gap where payload layers carry `size` ('M', '32x30') but
    `fit_deltas` arrives empty. Uses anatomical keypoint spans (not full silhouette
    width, which includes hanging arms) to estimate body shoulder/chest/waist/hip cm
    and concrete body-height landmark percentages for spatial fit prompts (v33 TASK 3).
    """
    lm = landmarks_from_keypoints(keypoints or {}, width, height, px_per_cm)
    ppc = max(float(px_per_cm), 1.0)

    # Exact body-height landmark percentages for concrete geometric prompts (v33 TASK 3)
    if body_height_px is not None and body_height_px > 20.0 and body_top_y is not None:
        b_top = float(body_top_y)
        b_h = float(body_height_px)
    else:
        b_h = max(1.0, float(lm.ankle_y - lm.shoulder_y) / 0.72)
        b_top = float(lm.shoulder_y) - 0.19 * b_h

    wrist_y = 0.5 * (float(lm.wrist_left_y) + float(lm.wrist_right_y))
    shoulder_pct = int(round(max(12.0, min(28.0, ((float(lm.shoulder_y) - b_top) / b_h) * 100.0))))
    waist_pct = int(round(max(32.0, min(48.0, ((float(lm.waist_y) - b_top) / b_h) * 100.0))))
    hip_pct = int(round(max(42.0, min(58.0, ((float(lm.hip_y) - b_top) / b_h) * 100.0))))
    wrist_pct = int(round(max(42.0, min(60.0, ((wrist_y - b_top) / b_h) * 100.0))))
    ankle_pct = int(round(max(82.0, min(97.0, ((float(lm.ankle_y) - b_top) / b_h) * 100.0))))
    landmark_pcts = {
        "shoulder_pct": shoulder_pct,
        "waist_pct": waist_pct,
        "hip_pct": hip_pct,
        "wrist_pct": wrist_pct,
        "ankle_pct": ankle_pct,
    }

    shoulder_joint_px = max(1.0, float(lm.shoulder_right_x - lm.shoulder_left_x))
    hip_joint_px = max(1.0, float(lm.hip_right_x - lm.hip_left_x))

    # Biacromial joint span * 1.28 ~= bideltoid / garment shoulder seam width on undistorted captures.
    body_shoulder_cm = round(max(36.0, min(58.0, (shoulder_joint_px * 1.28) / ppc)), 1)
    body_chest_cm = round(max(82.0, min(132.0, body_shoulder_cm * 2.25)), 1)
    # Hip joint span * 1.80 ~= anatomical hip breadth; convert to circumference.
    hip_breadth_cm = (hip_joint_px * 1.80) / ppc
    body_waist_cm = round(max(66.0, min(122.0, hip_breadth_cm * 2.40)), 1)
    body_hip_cm = round(max(80.0, min(134.0, body_waist_cm * 1.16)), 1)
    body_inseam_cm = round(max(66.0, min(92.0, (max(1.0, float(lm.ankle_y - lm.hip_y)) * 0.88) / ppc)), 1)

    body_meas = {
        "shoulder_cm": body_shoulder_cm,
        "chest_cm": body_chest_cm,
        "waist_cm": body_waist_cm,
        "hip_cm": body_hip_cm,
        "inseam_cm": body_inseam_cm,
        "shoulder_px": round(shoulder_joint_px, 1),
        "hip_px": round(hip_joint_px, 1),
        "px_per_cm": round(ppc, 3),
    }

    sorted_layers = sorted(
        layers,
        key=lambda l: (int(l.get("z_index", 20)), str(l.get("garment_id", ""))),
    )

    cumulative_chest_loft = 0.0
    cumulative_shoulder_loft = 0.0
    results: List[Dict[str, Any]] = []

    for layer in sorted_layers:
        gid = str(layer.get("garment_id", "garment"))
        garment_dict = layer.get("garment") if isinstance(layer.get("garment"), dict) else {}
        slot = str(layer.get("slot") or garment_dict.get("slot") or "").strip().lower()
        size = str(layer.get("size", "M"))
        explicit_specs = layer.get("specs_cm") or garment_dict.get("specsCm") or {}

        # J render 2026-12-20 job 4078d605: shoes-only outfit burned retries on phantom jacket/sleeve fit checks
        # Guard slot dispatch strictly so non-upper slots (shoes/accessories/unknown) never fall
        # through to upper-body shoulder/chest/jacket/sleeve verdicts.
        if slot == "shoes":
            g_specs = (
                _lookup_garment_specs_cm(slot, size, explicit_specs)
                if explicit_specs
                else {}
            )
            category = _resolve_layer_category(layer)
            directive = (
                f"footwear anchored firmly to the floor plane at ankle/feet (~{ankle_pct}%), "
                "preserving exact feet stance, ground contact shadow, and natural ankle alignment"
            )
            shoe_delta: Dict[str, Any] = {
                "garment_id": gid,
                "slot": slot,
                "size": size,
                "verdict": "Fitted",
                "primary_ease_cm": 0.0,
                "fit_directive": directive,
                "landmark_pcts": landmark_pcts,
                "body_measurements_cm": body_meas,
                "garment_measurements_cm": g_specs,
            }
            if category:
                shoe_delta["category"] = category
            results.append(shoe_delta)
        elif slot == "legwear":
            g_specs = _lookup_garment_specs_cm("bottom", size, explicit_specs)
            directive = (
                f"skin-tight legwear contour with smooth waist rise (~{waist_pct}%) down to ankle (~{ankle_pct}%), "
                "hugging natural leg shape closely with zero fabric drape or loose folds"
            )
            results.append(
                {
                    "garment_id": gid,
                    "slot": slot,
                    "size": size,
                    "verdict": "Fitted",
                    "primary_ease_cm": 0.0,
                    "fit_directive": directive,
                    "landmark_pcts": landmark_pcts,
                    "body_measurements_cm": body_meas,
                    "garment_measurements_cm": g_specs,
                }
            )
        elif slot == "base_layer":
            g_specs = _lookup_garment_specs_cm("inner_top", size, explicit_specs)
            directive = (
                f"close-fitting base layer shaping a smooth torso silhouette (~{shoulder_pct}% to ~{hip_pct}%) "
                "with clean neckline and strap lines visible smoothly under sheer tops, zero added bulk"
            )
            results.append(
                {
                    "garment_id": gid,
                    "slot": slot,
                    "size": size,
                    "verdict": "Fitted",
                    "primary_ease_cm": 0.5,
                    "fit_directive": directive,
                    "landmark_pcts": landmark_pcts,
                    "body_measurements_cm": body_meas,
                    "garment_measurements_cm": g_specs,
                }
            )
            cumulative_chest_loft += 0.3
        elif slot == "bottom":
            g_specs = _lookup_garment_specs_cm(slot, size, explicit_specs)
            category = _resolve_layer_category(layer)
            g_waist = g_specs.get("waist_cm", 81.3)
            g_inseam = g_specs.get("inseam_cm", 76.2)
            waist_ease = round(g_waist - body_waist_cm, 1)
            verdict, drape_cue = _classify_keyed_fit_verdict(waist_ease, slot, category=category)
            if _is_skirt_category(category):
                skirt_desc = _skirt_length_descriptor(category)
                directive = (
                    f"waist {g_waist:.0f}cm vs {body_waist_cm:.0f}cm ({waist_ease:+.1f}cm ease), "
                    f"waistband at natural waist (~{waist_pct}%), natural {skirt_desc} drape "
                    "with a clean even skirt hem (no pant-cuff break or trouser stacking)"
                )
            else:
                directive = (
                    f"waist {g_waist:.0f}cm vs {body_waist_cm:.0f}cm ({waist_ease:+.1f}cm ease), "
                    f"waistband at natural waist (~{waist_pct}%), slim-straight thigh with zero bagging, "
                    f"{format_ankle_break_phrase(ankle_pct)}"
                )
            delta_row: Dict[str, Any] = {
                "garment_id": gid,
                "slot": slot,
                "size": size,
                "verdict": verdict,
                "primary_ease_cm": waist_ease,
                "fit_directive": directive,
                "landmark_pcts": landmark_pcts,
                "body_measurements_cm": body_meas,
                "garment_measurements_cm": g_specs,
            }
            if category:
                delta_row["category"] = category
            results.append(delta_row)
        elif slot in ("inner_top", "mid_layer", "outerwear", "one_piece"):
            g_specs = _lookup_garment_specs_cm(slot, size, explicit_specs)
            g_shoulder = g_specs.get("shoulder_cm", 46.0)
            g_chest = g_specs.get("chest_cm", 102.0)
            eff_shoulder = round(body_shoulder_cm + cumulative_shoulder_loft, 1)
            eff_chest = round(body_chest_cm + cumulative_chest_loft, 1)
            shoulder_ease = round(g_shoulder - eff_shoulder, 1)
            chest_ease = round(g_chest - eff_chest, 1)
            verdict, drape_cue = _classify_keyed_fit_verdict(chest_ease, slot)
            if slot == "outerwear":
                directive = (
                    f"flush shoulders (~{shoulder_pct}%), close chest/stomach <2cm air gap, "
                    f"cropped jacket hem at hip bone (~{hip_pct}%), sleeve cuffs at wrist bone (~{wrist_pct}%)"
                )
            else:
                directive = (
                    f"flush shoulders (~{shoulder_pct}%, {shoulder_ease:+.1f}cm), close torso <2cm air gap, "
                    f"hem at hip bone (~{hip_pct}%)"
                )
            results.append(
                {
                    "garment_id": gid,
                    "slot": slot,
                    "size": size,
                    "verdict": verdict,
                    "primary_ease_cm": chest_ease,
                    "shoulder_ease_cm": shoulder_ease,
                    "fit_directive": directive,
                    "landmark_pcts": landmark_pcts,
                    "body_measurements_cm": body_meas,
                    "garment_measurements_cm": g_specs,
                }
            )
            # Add inner layer loft for outer stacked garments
            if slot == "inner_top":
                cumulative_chest_loft += 1.0
                cumulative_shoulder_loft += 0.4
            elif slot == "mid_layer":
                cumulative_chest_loft += 3.0
                cumulative_shoulder_loft += 1.2
        else:
            # Non-apparel / accessories / unrecognized slot: do not emit phantom torso verdicts.
            continue

    return results


def filter_fit_deltas_for_layers(
    fit_deltas: Optional[List[Dict[str, Any]]],
    layers: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Filter incoming/derived `fit_deltas` so only verdicts for slots/garments present in `layers` survive.

    J render 2026-12-20 job 4078d605: shoes-only outfit burned retries on phantom jacket/sleeve fit checks.
    Prevents stale or mismatched upper-body/lower-body fit verdicts from polluting prompts or IP-5 QA
    when those garment slots do not exist in the outfit (or current single-layer pass).
    """
    if not fit_deltas:
        return []
    if layers is None:
        return [dict(d) for d in fit_deltas if isinstance(d, dict)]
    if not layers:
        return []

    present_slots = set()
    present_gids = set()
    slot_by_gid: Dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        garment = layer.get("garment")
        garment_dict = garment if isinstance(garment, dict) else {}
        slot = str(layer.get("slot") or garment_dict.get("slot") or "").strip().lower()
        gid = str(layer.get("garment_id") or garment_dict.get("id") or "").strip()
        if slot:
            present_slots.add(slot)
        if gid:
            present_gids.add(gid)
            if slot:
                slot_by_gid[gid] = slot

    kept: List[Dict[str, Any]] = []
    for fd in fit_deltas:
        if not isinstance(fd, dict):
            continue
        fd_slot = str(fd.get("slot") or "").strip().lower()
        fd_gid = str(fd.get("garment_id") or "").strip()

        if fd_slot and present_slots and fd_slot not in present_slots:
            continue
        if fd_gid and present_gids and fd_gid not in present_gids:
            continue
        if fd_gid and fd_gid in slot_by_gid and fd_slot and fd_slot != slot_by_gid[fd_gid]:
            continue
        if not fd_slot and fd_gid not in slot_by_gid:
            continue
        kept.append(fd)
    return kept


def build_spatial_drape_prompt(
    layers: List[Dict[str, Any]],
    styling: StylingFlags,
    fit_deltas: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Compile OutfitSpec + Fit Engine deltas into concise, concrete Track 1 spatial drape directives (V2 §3A + v33b TASK 3)."""
    scoped_deltas = filter_fit_deltas_for_layers(fit_deltas, layers)
    fit_by_id = {str(f.get("garment_id")): f for f in scoped_deltas}
    has_keyed_directives = any(bool(f.get("fit_directive")) for f in scoped_deltas)
    landmark_pcts: Optional[Dict[str, int]] = next(
        (f.get("landmark_pcts") for f in scoped_deltas if isinstance(f.get("landmark_pcts"), dict)),
        None,
    )
    parts: List[str] = [
        "Photorealistic full-body studio photograph of the exact same single person alone from Picture 1 "
        "against a plain empty light-grey studio backdrop (no other people, no furniture or background objects), "
        "preserving face, head size, visible neck length, chin-above-collar gap, hands, pose, and body proportions verbatim."
    ]
    for idx, layer in enumerate(layers, start=2):
        gid = str(layer.get("garment_id", f"garment_{idx}"))
        slot = str(layer.get("slot", "inner_top"))
        size = str(layer.get("size", "M"))
        finfo = fit_by_id.get(gid, {})
        verdict = finfo.get("verdict") or "Tailored"
        if str(verdict).strip().lower() == "unknown":
            verdict = "Fitted" if slot in ("shoes", "legwear", "base_layer") else "Tailored"
        fit_dir = finfo.get("fit_directive")
        fit_clause = f" ({verdict}: {fit_dir})" if fit_dir else f" ({verdict})"

        if slot == "shoes":
            category = _resolve_layer_category(layer) or str(finfo.get("category") or "")
            ankle_p = landmark_pcts.get("ankle_pct") if landmark_pcts else None
            shoes_clause = build_shoes_prompt_clause(category, size, ankle_pct=ankle_p)
            parts.append(
                f"Wearing footwear/shoes from Picture {idx} size {size}{fit_clause}: {shoes_clause}."
            )
        elif slot == "legwear":
            parts.append(
                f"Wearing skin-tight legwear from Picture {idx} size {size}{fit_clause}, "
                "hugging legs closely with zero fabric drape, wrinkles, or bagging."
            )
        elif slot == "base_layer":
            parts.append(
                f"Wearing fitted base layer from Picture {idx} size {size}{fit_clause}, "
                "providing a smooth close silhouette and clean neckline/straps under sheer tops with no bulk."
            )
        elif slot == "bottom":
            category = _resolve_layer_category(layer) or str(finfo.get("category") or "").strip().lower()
            if _is_skirt_category(category):
                skirt_desc = _skirt_length_descriptor(category)
                parts.append(
                    f"Wearing {skirt_desc} from Picture {idx} size {size}{fit_clause}, "
                    "draping naturally from waist to a clean even skirt hem (no trouser legs or ankle cuffs)."
                )
            else:
                parts.append(f"Wearing jeans/bottom from Picture {idx} size {size}{fit_clause}.")
        elif slot == "inner_top":
            tuck_txt = (
                "tucked into waistband"
                if styling.tuck_mode == "tucked"
                else ("French-tucked at front waistband" if styling.tuck_mode == "french_tuck" else "worn untucked over waistband")
            )
            parts.append(f"Wearing graphic tee/top from Picture {idx} size {size}{fit_clause}, {tuck_txt}, preserving exact graphic print.")
        elif slot == "mid_layer":
            parts.append(f"Layered with mid-layer from Picture {idx} size {size}{fit_clause}.")
        elif slot == "outerwear":
            closure_txt = "worn completely open down front revealing center tee graphic" if styling.outerwear_closure == "open" else f"worn {styling.outerwear_closure}"
            sleeve_txt = "sleeves rolled to forearm" if styling.sleeve_style == "rolled" else "tailored sleeves ending at wrist bone"
            parts.append(f"Wearing jacket from Picture {idx} size {size}{fit_clause}, {closure_txt}, collar low at shoulder line below visible neck, {sleeve_txt}.")
        else:
            parts.append(f"Wearing garment from Picture {idx} size {size}{fit_clause}.")

    present_slots = {str(layer.get("slot", "")) for layer in layers}
    has_outerwear = "outerwear" in present_slots
    has_mid_layer = "mid_layer" in present_slots
    has_inner_top = "inner_top" in present_slots
    has_one_piece = "one_piece" in present_slots
    has_bottom = "bottom" in present_slots
    bottom_layers = [l for l in layers if str(l.get("slot", "")) == "bottom"]
    has_skirt_bottom = any(
        _is_skirt_category(
            _resolve_layer_category(l)
            or str(fit_by_id.get(str(l.get("garment_id", "")), {}).get("category") or "")
        )
        for l in bottom_layers
    )
    has_non_skirt_bottom = any(
        not _is_skirt_category(
            _resolve_layer_category(l)
            or str(fit_by_id.get(str(l.get("garment_id", "")), {}).get("category") or "")
        )
        for l in bottom_layers
    )
    has_shoes = "shoes" in present_slots
    has_legwear = "legwear" in present_slots
    has_base_layer = "base_layer" in present_slots
    has_upper = has_outerwear or has_mid_layer or has_inner_top or has_one_piece

    if has_keyed_directives and landmark_pcts:
        hip_p = landmark_pcts.get("hip_pct", 48)
        wrist_p = landmark_pcts.get("wrist_pct", 44)
        waist_p = landmark_pcts.get("waist_pct", 39)
        ankle_p = landmark_pcts.get("ankle_pct", 88)
        anchor_clauses: List[str] = []
        repeat_clauses: List[str] = []
        if has_outerwear:
            anchor_clauses.append(f"jacket hem at hip bone (~{hip_p}% body height)")
            anchor_clauses.append(f"cuffs at wrist bone (~{wrist_p}%)")
            repeat_clauses.extend([f"hem ~{hip_p}%", f"cuffs ~{wrist_p}%"])
        elif has_mid_layer:
            anchor_clauses.append(f"top hem at hip bone (~{hip_p}% body height)")
            anchor_clauses.append(f"cuffs at wrist bone (~{wrist_p}%)")
            repeat_clauses.extend([f"hem ~{hip_p}%", f"cuffs ~{wrist_p}%"])
        elif has_inner_top:
            anchor_clauses.append(f"tee hem at hip bone (~{hip_p}% body height)")
            repeat_clauses.append(f"hem ~{hip_p}%")
        elif has_one_piece:
            anchor_clauses.append(f"natural waist (~{waist_p}% body height)")
            repeat_clauses.append(f"waist ~{waist_p}%")

        if has_upper:
            anchor_clauses.append("chest/stomach air gap <2cm (zero boxy bulk)")
            repeat_clauses.append("<2cm gap")

        if has_base_layer:
            anchor_clauses.append(
                "smooth close-fitting base layer silhouette with clean neckline/straps under sheer tops"
            )
            repeat_clauses.append("smooth base layer")

        if has_skirt_bottom:
            anchor_clauses.append(
                f"skirt waistband at natural waist (~{waist_p}%) with natural drape and clean even skirt hem (no trouser cuffs)"
            )
            repeat_clauses.extend([f"waist ~{waist_p}%", "even skirt hem"])
        if has_non_skirt_bottom:
            anchor_clauses.append(
                f"jeans at natural waist (~{waist_p}%) with zero thigh bagging and single-break ankle hems (~{ankle_p}%, no stacking)"
            )
            repeat_clauses.extend([f"waist ~{waist_p}%", f"ankle ~{ankle_p}%"])

        if has_legwear:
            anchor_clauses.append(
                f"skin-tight legwear from waist rise (~{waist_p}%) to ankle (~{ankle_p}%) with no fabric drape"
            )
            repeat_clauses.append("skin-tight legwear")

        if has_shoes:
            anchor_clauses.append(
                f"shoes grounded on floor plane at ankle (~{ankle_p}%) preserving feet pose"
            )
            repeat_clauses.append("grounded shoes")

        if anchor_clauses:
            parts.append(
                f"TAILORED FIT ANCHORS: {', '.join(anchor_clauses)}. "
                f"Repeat anchors: {', '.join(repeat_clauses)}. Soft studio lighting, crisp seams."
            )
        else:
            parts.append("Soft studio lighting, crisp seams.")
    else:
        fallback_clauses: List[str] = []
        if has_upper:
            fallback_clauses.append("<2cm chest air gap")
        if has_outerwear:
            fallback_clauses.append("jacket hem at hip bone")
            fallback_clauses.append("cuffs at wrist bone")
        elif has_mid_layer:
            fallback_clauses.append("top hem at hip bone")
            fallback_clauses.append("cuffs at wrist bone")
        elif has_inner_top:
            fallback_clauses.append("tee hem at hip bone")
        if has_base_layer:
            fallback_clauses.append("smooth base layer silhouette and neckline under sheer tops")
        if has_skirt_bottom:
            fallback_clauses.append("clean even skirt hem and natural skirt drape")
        if has_non_skirt_bottom:
            fallback_clauses.append("zero thigh bagging")
        if has_legwear:
            fallback_clauses.append("skin-tight legwear with no fabric drape")
        if has_shoes:
            fallback_clauses.append("shoes anchored to floor plane preserving feet pose")

        if fallback_clauses:
            parts.append(
                f"Tailored close fit with {', '.join(fallback_clauses)}. Soft studio lighting, crisp seams."
            )
        else:
            parts.append("Tailored close fit. Soft studio lighting, crisp seams.")
    return " ".join(parts)


def build_accessories_post_pass_prompt(
    accessory_items: List[Dict[str, Any]],
) -> str:
    """Build ONE combined non-destructive Qwen edit prompt for the P4 accessories post-pass.

    Picture 1 is the final compiled outfit render; Pictures 2..N+1 are the accessory
    references (scarf, hat, belt, jewelry, bag, etc.). All accessories are added together
    in a single pass without altering existing garments, identity, pose, or studio background.
    """
    parts: List[str] = [
        "Photorealistic full-body studio photograph of the exact same person from Picture 1 "
        "wearing the exact same outfit, keeping face, hair, hands, body proportions, pose, "
        "lighting, studio backdrop, and every already-worn clothing item from Picture 1 verbatim."
    ]
    for idx, item in enumerate(accessory_items, start=2):
        cat = _resolve_layer_category(item) or str(item.get("name") or "accessory").strip()
        parts.append(
            f"Non-destructively add the {cat} from Picture {idx} naturally positioned on the person "
            "with realistic scale, shadows, and contact without modifying underlying garments."
        )
    parts.append("Seamless non-destructive accessory additions only, crisp studio detail.")
    return " ".join(parts)
