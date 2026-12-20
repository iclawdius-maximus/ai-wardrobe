"""Mandatory Inter-Pass QA Gates: IP-1, IP-2, IP-3 + Retry / Escalation (V2 §3B).

Every Track 2 pass k -> k+1 (and 2-stage Track 1 handoff) must pass:
  - IP-1 (Identity & Anatomy Lock):
      ArcFace cosine similarity >= 0.65 AND keypoint L2 drift <= 1.5% of body height
      AND zero missing hands/extra limbs.
  - IP-2 (Occlusion Preservation):
      Protected non-mask region PSNR >= 38.0 dB AND L1 <= 0.015.
  - IP-3 (Layer Boundary & Metric Silhouette Coherence):
      Rendered garment mask bounding box matches Stage 4b metric target within <= 4.0%
      AND Sobel seam gradient halo discontinuity stays <= 0.35.

Failure Recovery (V2 §3B):
  - First failure -> single retry of that pass with adjusted seed + ±4 px mask feather.
  - Second failure -> escalate outfit to Track 1 (or emit explicit qa_warning).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import sobel

from .config import (
    IP1_MAX_KEYPOINT_DRIFT_PCT,
    IP1_MIN_ARCFACE_COSINE,
    IP2_MAX_PROTECTED_L1,
    IP2_MIN_PROTECTED_PSNR_DB,
    IP3_MAX_METRIC_BOUNDARY_ERR_PCT,
    IP3_MAX_SEAM_HALO_SCORE,
    SHOES_QA_BOTTOM_BAND_FRACTION,
    SHOES_QA_FLOOR_TOLERANCE_FRACTION,
)
from .metric_fit_guide import GarmentMetricBoundsPx
from .perception import SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE


@dataclass(frozen=True)
class IP1Result:
    arcface_cosine: float
    keypoint_drift_pct: float
    anatomy_ok: bool
    passed: bool
    reason: str = ""


@dataclass(frozen=True)
class IP2Result:
    psnr_db: float
    l1_error: float
    protected_pixel_count: int
    passed: bool
    reason: str = ""


@dataclass(frozen=True)
class IP3Result:
    metric_boundary_err_pct: float
    seam_halo_score: float
    passed: bool
    reason: str = ""


IP4_MAX_VERTICAL_DRIFT_PCT: float = 4.0
INNER_LAYER_MAX_CHANGED_RATIO: float = 0.60
INNER_LAYER_PIXEL_DELTA_THRESHOLD: float = 22.0

# Structured footwear QA outcome codes (docs/SHOE-LAYER-SPEC.md P2)
QA_SHOES_MISSING: str = "QA_SHOES_MISSING"
QA_SHOES_FLOOR_MISMATCH: str = "QA_SHOES_FLOOR_MISMATCH"
SHOES_QA_CLASSES: Tuple[int, int] = (SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE)


@dataclass(frozen=True)
class ShoesQAResult:
    """Post-pass footwear detection & floor-contact QA gate (docs/SHOE-LAYER-SPEC.md P2).

    Emits structured error codes (`QA_SHOES_MISSING`, `QA_SHOES_FLOOR_MISMATCH`) —
    never free-form user coaching copy.
    """

    shoe_classes_detected: Tuple[int, ...]
    shoe_pixel_count: int
    shoe_bottom_y: Optional[float]
    person_lowest_y: Optional[float]
    floor_delta_px: Optional[float]
    floor_tolerance_px: float
    bottom_band_start_y: int
    passed: bool
    error_code: Optional[str] = None
    reason: str = ""


@dataclass(frozen=True)
class InnerLayerPreservationResult:
    """Presence gate verifying inner-layer pixels survived an outerwear pass (v38)."""

    preserved_pct: float
    changed_pct: float
    mean_color_delta: float
    evaluated_pixels: int
    passed: bool
    reason: str = ""


def evaluate_inner_layer_preservation(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    inner_layer_mask: np.ndarray,
    *,
    max_changed_ratio: float = INNER_LAYER_MAX_CHANGED_RATIO,
    pixel_delta_threshold: float = INNER_LAYER_PIXEL_DELTA_THRESHOLD,
) -> InnerLayerPreservationResult:
    """Verify prior inner-layer garment pixels survived an outerwear pass.

    Compares `before_rgb` (frame entering the outerwear pass) against `after_rgb`
    inside `inner_layer_mask`. If > `max_changed_ratio` (default 60%) of masked
    pixels changed beyond `pixel_delta_threshold` (mean RGB abs diff out of 255),
    returns `passed=False` so the DAG retries the pass with a forced stronger clamp.
    """
    if before_rgb.shape != after_rgb.shape:
        raise ValueError(
            f"Shape mismatch: before {before_rgb.shape} vs after {after_rgb.shape}"
        )

    mask_bool = np.asarray(inner_layer_mask) > 0.5
    count = int(np.sum(mask_bool))
    if count == 0:
        return InnerLayerPreservationResult(
            preserved_pct=100.0,
            changed_pct=0.0,
            mean_color_delta=0.0,
            evaluated_pixels=0,
            passed=True,
            reason="",
        )

    before_px = before_rgb[mask_bool].astype(np.float32)
    after_px = after_rgb[mask_bool].astype(np.float32)
    pixel_deltas = np.mean(np.abs(after_px - before_px), axis=-1)
    preserved_ratio = float(np.mean(pixel_deltas <= float(pixel_delta_threshold)))
    changed_ratio = 1.0 - preserved_ratio
    mean_delta = float(np.mean(pixel_deltas))
    passed = changed_ratio <= float(max_changed_ratio)
    reason = (
        ""
        if passed
        else (
            f"inner layer wiped: {changed_ratio * 100.0:.1f}% pixels changed "
            f"(> {max_changed_ratio * 100.0:.0f}%, mean_delta={mean_delta:.1f})"
        )
    )
    return InnerLayerPreservationResult(
        preserved_pct=round(preserved_ratio * 100.0, 2),
        changed_pct=round(changed_ratio * 100.0, 2),
        mean_color_delta=round(mean_delta, 2),
        evaluated_pixels=count,
        passed=passed,
        reason=reason,
    )


@dataclass(frozen=True)
class VerticalProportions:
    body_height_px: float
    head_top_y: float
    chin_y: float
    shoulder_line_y: float
    hip_y: float
    head_height_px: float
    head_height_ratio_pct: float
    neck_visible_px: float
    neck_visible_pct: float
    shoulder_line_pct: float
    leg_vs_torso_split_pct: float


@dataclass(frozen=True)
class IP4Result:
    ref: VerticalProportions
    cand: VerticalProportions
    head_drift_pct: float
    neck_drift_pct: float
    shoulder_drift_pct: float
    hip_split_drift_pct: float
    max_drift_pct: float
    passed: bool
    reason: str = ""


@dataclass(frozen=True)
class IP5Result:
    jacket_hem_y: float
    target_hem_y: float
    hem_err_px: float
    hem_ok: bool
    sleeve_end_y: float
    wrist_y: float
    sleeve_err_px: float
    sleeve_ok: bool
    chest_w_px: float
    max_chest_w_px: float
    waist_w_px: float
    max_waist_w_px: float
    width_ok: bool
    pant_hem_y: float
    ankle_y: float
    pant_hem_err_px: float
    pant_hem_ok: bool
    passed: bool
    reason: str = ""
    upper_checked: bool = True
    lower_checked: bool = True


@dataclass(frozen=True)
class InterPassQAReport:
    ip1: IP1Result
    ip2: IP2Result
    ip3: IP3Result
    passed: bool
    warnings: List[str] = field(default_factory=list)
    recommended_action: str = "advance"  # 'advance' | 'retry_single_pass' | 'escalate_track1'
    ip4: Optional[IP4Result] = None
    ip5: Optional[IP5Result] = None
    ip1_arcface_raw: Optional[float] = None
    shoes_qa: Optional[ShoesQAResult] = None

    def to_metrics_dict(
        self,
        *,
        retried: bool = False,
        escalated_to_track1: bool = False,
        pass_count: int = 1,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ip1_arcface": round(self.ip1.arcface_cosine, 4),
            "ip1_keypoint_drift_pct": round(self.ip1.keypoint_drift_pct, 3),
            "ip2_psnr_db": round(self.ip2.psnr_db, 2),
            "ip2_l1": round(self.ip2.l1_error, 5),
            "ip3_metric_boundary_pct": round(self.ip3.metric_boundary_err_pct, 3),
            "ip3_seam_halo_score": round(self.ip3.seam_halo_score, 4),
            "passed": self.passed,
            "retried": retried,
            "escalated_to_track1": escalated_to_track1,
            "warnings": list(self.warnings),
            "pass_count": pass_count,
        }
        if self.ip1_arcface_raw is not None:
            out["ip1_arcface_raw"] = round(self.ip1_arcface_raw, 4)
        if self.ip4 is not None:
            out.update(
                {
                    "ip4_passed": self.ip4.passed,
                    "ip4_max_drift_pct": round(self.ip4.max_drift_pct, 3),
                    "ip4_head_height_px": round(self.ip4.cand.head_height_px, 1),
                    "ip4_ref_head_height_px": round(self.ip4.ref.head_height_px, 1),
                    "ip4_head_ratio_pct": round(self.ip4.cand.head_height_ratio_pct, 2),
                    "ip4_ref_head_ratio_pct": round(self.ip4.ref.head_height_ratio_pct, 2),
                    "ip4_head_drift_pct": round(self.ip4.head_drift_pct, 2),
                    "ip4_neck_visible_px": round(self.ip4.cand.neck_visible_px, 1),
                    "ip4_ref_neck_visible_px": round(self.ip4.ref.neck_visible_px, 1),
                    "ip4_neck_visible_pct": round(self.ip4.cand.neck_visible_pct, 2),
                    "ip4_ref_neck_visible_pct": round(self.ip4.ref.neck_visible_pct, 2),
                    "ip4_neck_drift_pct": round(self.ip4.neck_drift_pct, 2),
                    "ip4_shoulder_line_pct": round(self.ip4.cand.shoulder_line_pct, 2),
                    "ip4_ref_shoulder_line_pct": round(self.ip4.ref.shoulder_line_pct, 2),
                    "ip4_shoulder_drift_pct": round(self.ip4.shoulder_drift_pct, 2),
                    "ip4_hip_split_pct": round(self.ip4.cand.leg_vs_torso_split_pct, 2),
                    "ip4_ref_hip_split_pct": round(self.ip4.ref.leg_vs_torso_split_pct, 2),
                    "ip4_hip_split_drift_pct": round(self.ip4.hip_split_drift_pct, 2),
                }
            )
        if self.ip5 is not None:
            out.update(
                {
                    "ip5_passed": self.ip5.passed,
                    "ip5_jacket_hem_y": round(self.ip5.jacket_hem_y, 1),
                    "ip5_target_hem_y": round(self.ip5.target_hem_y, 1),
                    "ip5_hem_err_px": round(self.ip5.hem_err_px, 1),
                    "ip5_hem_ok": self.ip5.hem_ok,
                    "ip5_sleeve_end_y": round(self.ip5.sleeve_end_y, 1),
                    "ip5_wrist_y": round(self.ip5.wrist_y, 1),
                    "ip5_sleeve_err_px": round(self.ip5.sleeve_err_px, 1),
                    "ip5_sleeve_ok": self.ip5.sleeve_ok,
                    "ip5_chest_w_px": round(self.ip5.chest_w_px, 1),
                    "ip5_max_chest_w_px": round(self.ip5.max_chest_w_px, 1),
                    "ip5_waist_w_px": round(self.ip5.waist_w_px, 1),
                    "ip5_max_waist_w_px": round(self.ip5.max_waist_w_px, 1),
                    "ip5_width_ok": self.ip5.width_ok,
                    "ip5_pant_hem_y": round(self.ip5.pant_hem_y, 1),
                    "ip5_ankle_y": round(self.ip5.ankle_y, 1),
                    "ip5_pant_hem_err_px": round(self.ip5.pant_hem_err_px, 1),
                    "ip5_pant_hem_ok": self.ip5.pant_hem_ok,
                    "ip5_reason": self.ip5.reason,
                    "ip5_upper_checked": self.ip5.upper_checked,
                    "ip5_lower_checked": self.ip5.lower_checked,
                }
            )
        if self.shoes_qa is not None:
            out.update(
                {
                    "shoes_qa_passed": self.shoes_qa.passed,
                    "shoes_qa_error_code": self.shoes_qa.error_code,
                    "shoes_qa_shoe_classes": list(self.shoes_qa.shoe_classes_detected),
                    "shoes_qa_shoe_pixel_count": self.shoes_qa.shoe_pixel_count,
                    "shoes_qa_shoe_bottom_y": (
                        round(self.shoes_qa.shoe_bottom_y, 1)
                        if self.shoes_qa.shoe_bottom_y is not None
                        else None
                    ),
                    "shoes_qa_person_lowest_y": (
                        round(self.shoes_qa.person_lowest_y, 1)
                        if self.shoes_qa.person_lowest_y is not None
                        else None
                    ),
                    "shoes_qa_floor_delta_px": (
                        round(self.shoes_qa.floor_delta_px, 1)
                        if self.shoes_qa.floor_delta_px is not None
                        else None
                    ),
                    "shoes_qa_floor_tolerance_px": round(
                        self.shoes_qa.floor_tolerance_px, 1
                    ),
                }
            )
        return out


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = vec_a.astype(np.float64).ravel()
    b = vec_b.astype(np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def evaluate_ip1_identity_anatomy(
    ref_embedding: np.ndarray,
    cand_embedding: np.ndarray,
    ref_keypoints: Dict[str, Tuple[float, float]],
    cand_keypoints: Dict[str, Tuple[float, float]],
    body_height_px: float,
    *,
    required_joints: Tuple[str, ...] = ("nose", "left_wrist", "right_wrist"),
) -> IP1Result:
    """Gate IP-1: ArcFace >= 0.65, keypoint L2 drift <= 1.5% body height, hands/head intact."""
    arcface = cosine_similarity(ref_embedding, cand_embedding)
    missing = [j for j in required_joints if j in ref_keypoints and j not in cand_keypoints]
    anatomy_ok = len(missing) == 0

    drifts: List[float] = []
    denom = max(float(body_height_px), 1.0)
    for joint, ref_pt in ref_keypoints.items():
        cand_pt = cand_keypoints.get(joint)
        if cand_pt is None:
            continue
        dist = math.hypot(cand_pt[0] - ref_pt[0], cand_pt[1] - ref_pt[1])
        drifts.append((dist / denom) * 100.0)
    mean_drift_pct = float(np.mean(drifts)) if drifts else 0.0

    reasons: List[str] = []
    if arcface < IP1_MIN_ARCFACE_COSINE:
        reasons.append(f"ArcFace {arcface:.3f} < {IP1_MIN_ARCFACE_COSINE}")
    if mean_drift_pct > IP1_MAX_KEYPOINT_DRIFT_PCT:
        reasons.append(f"keypoint drift {mean_drift_pct:.2f}% > {IP1_MAX_KEYPOINT_DRIFT_PCT}%")
    if not anatomy_ok:
        reasons.append(f"missing anatomy joints: {missing}")

    return IP1Result(
        arcface_cosine=arcface,
        keypoint_drift_pct=mean_drift_pct,
        anatomy_ok=anatomy_ok,
        passed=len(reasons) == 0,
        reason="; ".join(reasons),
    )


def evaluate_ip2_occlusion_preservation(
    prev_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    protected_mask: np.ndarray,
) -> IP2Result:
    """Gate IP-2: Protected non-mask region PSNR >= 38.0 dB and L1 <= 0.015."""
    if prev_rgb.shape != cand_rgb.shape:
        raise ValueError(f"Shape mismatch: {prev_rgb.shape} vs {cand_rgb.shape}")

    prot = protected_mask.astype(bool)
    count = int(np.sum(prot))
    if count == 0:
        return IP2Result(
            psnr_db=60.0,
            l1_error=0.0,
            protected_pixel_count=0,
            passed=True,
            reason="",
        )

    a = prev_rgb[prot].astype(np.float64) / 255.0
    b = cand_rgb[prot].astype(np.float64) / 255.0
    diff = np.abs(a - b)
    l1_err = float(np.mean(diff))
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        psnr = 60.0
    else:
        psnr = float(10.0 * math.log10(1.0 / mse))

    reasons: List[str] = []
    if psnr < IP2_MIN_PROTECTED_PSNR_DB:
        reasons.append(f"PSNR {psnr:.2f} dB < {IP2_MIN_PROTECTED_PSNR_DB} dB")
    if l1_err > IP2_MAX_PROTECTED_L1:
        reasons.append(f"L1 {l1_err:.4f} > {IP2_MAX_PROTECTED_L1}")

    return IP2Result(
        psnr_db=psnr,
        l1_error=l1_err,
        protected_pixel_count=count,
        passed=len(reasons) == 0,
        reason="; ".join(reasons),
    )


def evaluate_ip3_boundary_coherence(
    cand_rgb: np.ndarray,
    rendered_garment_mask: np.ndarray,
    target_bounds: GarmentMetricBoundsPx,
    seam_band_mask: np.ndarray,
    body_height_px: float,
) -> IP3Result:
    """Gate IP-3: Metric boundary <= 4.0% AND seam Sobel halo check <= 0.35."""
    ys, xs = np.where(rendered_garment_mask > 0.5)
    denom_h = max(float(body_height_px), 1.0)
    denom_w = max(float(cand_rgb.shape[1]), 1.0)

    if len(ys) == 0:
        boundary_err_pct = 100.0
    else:
        top_err = abs(int(ys.min()) - target_bounds.top_y) / denom_h * 100.0
        bot_err = abs(int(ys.max()) - target_bounds.bottom_y) / denom_h * 100.0
        left_err = abs(int(xs.min()) - target_bounds.left_x) / denom_w * 100.0
        right_err = abs(int(xs.max()) - target_bounds.right_x) / denom_w * 100.0
        boundary_err_pct = float(max(top_err, bot_err, left_err, right_err))

    # Seam Sobel gradient discontinuity check (normalized 0..1)
    gray = np.mean(cand_rgb.astype(np.float32) / 255.0, axis=2)
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    grad_mag = np.hypot(gx, gy) / 4.0  # normalize standard 3x3 Sobel range

    seam_bool = seam_band_mask.astype(bool)
    if np.any(seam_bool):
        seam_grad = float(np.percentile(grad_mag[seam_bool], 90))
        interior_grad = float(np.percentile(grad_mag[~seam_bool], 90)) if np.any(~seam_bool) else 0.0
        # Excess gradient discontinuity specifically on the seam vs natural scene edges
        halo_score = max(0.0, seam_grad - interior_grad * 0.65)
    else:
        halo_score = 0.0

    reasons: List[str] = []
    if boundary_err_pct > IP3_MAX_METRIC_BOUNDARY_ERR_PCT:
        reasons.append(
            f"metric boundary err {boundary_err_pct:.2f}% > {IP3_MAX_METRIC_BOUNDARY_ERR_PCT}%"
        )
    if halo_score > IP3_MAX_SEAM_HALO_SCORE:
        reasons.append(f"seam Sobel halo {halo_score:.3f} > {IP3_MAX_SEAM_HALO_SCORE}")

    return IP3Result(
        metric_boundary_err_pct=boundary_err_pct,
        seam_halo_score=halo_score,
        passed=len(reasons) == 0,
        reason="; ".join(reasons),
    )


def extract_vertical_proportions(perc: Any, img_h: int) -> VerticalProportions:
    """Measure head_height ratio, neck_visible_px, shoulder_line %, and leg/torso split %
    from a PerceptionBundle (foreground_matte, parsing_map, keypoints, garment_mask).
    """
    fg = getattr(perc, "foreground_matte", None)
    parsing = getattr(perc, "parsing_map", None)
    kps = getattr(perc, "keypoints", None) or {}
    garm = getattr(perc, "garment_mask", None)
    face_bbox = getattr(perc, "face_bbox", None)

    if fg is not None and np.any(fg > 0.5):
        ys = np.where(fg > 0.5)[0]
        body_top_y = float(ys.min())
        body_bot_y = float(ys.max())
        bh = max(1.0, body_bot_y - body_top_y)
    else:
        bh = max(1.0, float(getattr(perc, "body_height_px", img_h * 0.85)))
        body_top_y = float(img_h) * 0.14
        body_bot_y = body_top_y + bh

    # Head top & chin y from SegFormer face/hair classes (fallback: face_bbox / keypoints)
    head_top_y = body_top_y
    chin_y: Optional[float] = None
    neck_x0, neck_x1 = 0, (fg.shape[1] if fg is not None else 768)
    if parsing is not None:
        head_ys = np.where(np.isin(parsing, (1, 2, 11)))[0]  # hat, hair, face
        if len(head_ys) > 20:
            head_top_y = float(head_ys.min())
        face_ys, face_xs = np.where(parsing == 11)  # SEGFORMER_FACE
        if len(face_ys) > 20:
            chin_y = float(face_ys.max())
            fcx = float(np.median(face_xs))
            half_w = max(18.0, (float(face_xs.max()) - float(face_xs.min())) * 0.55)
            neck_x0 = max(0, int(round(fcx - half_w)))
            neck_x1 = min(parsing.shape[1], int(round(fcx + half_w)))
    if face_bbox is not None and len(face_bbox) >= 4:
        bx1, _, bx2, by2 = face_bbox
        chin_y = float(by2) if chin_y is None else min(chin_y, float(by2))

    # Shoulder line y and hip y from keypoints
    ls, rs = kps.get("left_shoulder"), kps.get("right_shoulder")
    if ls is not None and rs is not None:
        shoulder_line_y = 0.5 * (float(ls[1]) + float(rs[1]))
    else:
        shoulder_line_y = body_top_y + bh * 0.19

    lh, rh = kps.get("left_hip"), kps.get("right_hip")
    if lh is not None and rh is not None:
        hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    else:
        hip_y = body_top_y + bh * 0.50

    if chin_y is None:
        nose = kps.get("nose")
        if nose is not None:
            chin_y = float(nose[1]) + max(8.0, (shoulder_line_y - float(nose[1])) * 0.42)
        else:
            chin_y = body_top_y + bh * 0.12

    # Visible neck gap: from chin down to shoulder_line_y, clipped by any upper-garment collar
    # encroaching into the central neck column (so high collars covering the neck drop neck_visible_px -> 0).
    effective_neck_bot_y = shoulder_line_y
    if garm is not None and neck_x1 > neck_x0:
        band_y0 = max(0, int(round(chin_y)) - 8)
        band_y1 = min(garm.shape[0], int(round(shoulder_line_y)) + 8)
        if band_y1 > band_y0:
            neck_strip = garm[band_y0:band_y1, neck_x0:neck_x1] > 0.5
            # Row counts as collar-covered if >= 35% of the central neck column has garment pixels
            row_cov = np.mean(neck_strip, axis=1)
            covered_rows = np.where(row_cov >= 0.35)[0]
            if len(covered_rows) > 0:
                collar_top_y = float(band_y0 + int(covered_rows.min()))
                effective_neck_bot_y = min(effective_neck_bot_y, collar_top_y)

    head_height_px = max(1.0, chin_y - head_top_y)
    neck_visible_px = max(0.0, effective_neck_bot_y - chin_y)
    return VerticalProportions(
        body_height_px=bh,
        head_top_y=head_top_y,
        chin_y=chin_y,
        shoulder_line_y=shoulder_line_y,
        hip_y=hip_y,
        head_height_px=head_height_px,
        head_height_ratio_pct=(head_height_px / bh) * 100.0,
        neck_visible_px=neck_visible_px,
        neck_visible_pct=(neck_visible_px / bh) * 100.0,
        shoulder_line_pct=((shoulder_line_y - body_top_y) / bh) * 100.0,
        leg_vs_torso_split_pct=((hip_y - body_top_y) / bh) * 100.0,
    )


def evaluate_ip4_vertical_proportions(
    ref_perc: Any,
    cand_perc: Any,
    img_h: int,
    *,
    max_drift_pct: float = IP4_MAX_VERTICAL_DRIFT_PCT,
) -> IP4Result:
    """Gate IP-4: Head ratio, visible neck %, shoulder line %, and leg/torso split %
    must each match the avatar within `max_drift_pct` (default 4.0% of body height).
    """
    ref_v = extract_vertical_proportions(ref_perc, img_h)
    cand_v = extract_vertical_proportions(cand_perc, img_h)

    head_drift = abs(cand_v.head_height_ratio_pct - ref_v.head_height_ratio_pct)
    neck_drift = abs(cand_v.neck_visible_pct - ref_v.neck_visible_pct)
    shoulder_drift = abs(cand_v.shoulder_line_pct - ref_v.shoulder_line_pct)
    hip_drift = abs(cand_v.leg_vs_torso_split_pct - ref_v.leg_vs_torso_split_pct)
    max_d = max(head_drift, neck_drift, shoulder_drift, hip_drift)

    reasons: List[str] = []
    if head_drift > max_drift_pct:
        reasons.append(f"head ratio drift {head_drift:.2f}% > {max_drift_pct}%")
    if neck_drift > max_drift_pct:
        reasons.append(
            f"neck visible drift {neck_drift:.2f}% > {max_drift_pct}% "
            f"({cand_v.neck_visible_px:.1f}px vs ref {ref_v.neck_visible_px:.1f}px)"
        )
    if shoulder_drift > max_drift_pct:
        reasons.append(f"shoulder line drift {shoulder_drift:.2f}% > {max_drift_pct}%")
    if hip_drift > max_drift_pct:
        reasons.append(f"leg/torso split drift {hip_drift:.2f}% > {max_drift_pct}%")

    return IP4Result(
        ref=ref_v,
        cand=cand_v,
        head_drift_pct=head_drift,
        neck_drift_pct=neck_drift,
        shoulder_drift_pct=shoulder_drift,
        hip_split_drift_pct=hip_drift,
        max_drift_pct=max_d,
        passed=len(reasons) == 0,
        reason="; ".join(reasons),
    )


IP5_UPPER_BODY_SLOTS = frozenset({"inner_top", "mid_layer", "outerwear", "one_piece"})
IP5_LOWER_BODY_SLOTS = frozenset({"bottom", "legwear"})


def _resolve_ip5_present_slots(
    *,
    layers: Optional[List[Dict[str, Any]]] = None,
    active_slots: Optional[Iterable[str]] = None,
) -> Optional[Set[str]]:
    """Extract normalized present outfit slot names for IP-5 applicability gating.

    Returns ``None`` when neither ``layers`` nor ``active_slots`` is supplied so
    legacy callers that omit outfit layer metadata preserve historical behavior.
    """
    if active_slots is not None:
        return {str(s).strip().lower() for s in active_slots if str(s or "").strip()}
    if layers is not None:
        out: Set[str] = set()
        for item in layers:
            if isinstance(item, dict):
                garment = item.get("garment")
                garment_dict = garment if isinstance(garment, dict) else {}
                raw_slot = item.get("slot") or garment_dict.get("slot") or ""
            else:
                raw_slot = getattr(item, "slot", "") or ""
            norm = str(raw_slot).strip().lower()
            if norm:
                out.add(norm)
        return out
    return None


def evaluate_ip5_garment_fit(
    ref_perc: Any,
    cand_perc: Any,
    img_h: int,
    *,
    fit_deltas: Optional[List[Dict[str, Any]]] = None,
    clamped_garment_mask: Optional[np.ndarray] = None,
    layers: Optional[List[Dict[str, Any]]] = None,
    active_slots: Optional[Iterable[str]] = None,
) -> IP5Result:
    """Gate IP-5 (v33): Measurable geometric garment-fit QA on candidate garment mask vs ref landmarks:
      (a) jacket/top hem y within 0.02*h of waist/hip-line target (only if upper-body layer present)
      (b) sleeve end y within 0.03*h of wrist y (only if upper-body layer present)
      (c) garment silhouette width at chest & waist <= body width * (1 + ease_cm/body_cm) + 8px (only if upper-body layer present)
      (d) pant hem within ankle band (0.035*h of ankle y) (only if bottom/legwear layer present)
    """
    # J render 2026-12-20 job 4078d605: shoes-only outfit burned retries on phantom jacket/sleeve fit checks
    present_slots = _resolve_ip5_present_slots(layers=layers, active_slots=active_slots)
    check_upper = True if present_slots is None else bool(present_slots & IP5_UPPER_BODY_SLOTS)
    check_lower = True if present_slots is None else bool(present_slots & IP5_LOWER_BODY_SLOTS)

    ref_fg = getattr(ref_perc, "foreground_matte", None)
    ref_kps = getattr(ref_perc, "keypoints", None) or {}
    cand_parsing = getattr(cand_perc, "parsing_map", None)
    cand_garm = clamped_garment_mask if clamped_garment_mask is not None else getattr(cand_perc, "garment_mask", None)

    h = int(cand_garm.shape[0]) if cand_garm is not None else int(img_h)
    w = int(cand_garm.shape[1]) if cand_garm is not None else 768

    if ref_fg is not None and np.any(ref_fg > 0.5):
        ref_ys = np.where(ref_fg > 0.5)[0]
        body_top_y = float(ref_ys.min())
        bh = max(1.0, float(ref_ys.max()) - body_top_y)
    else:
        body_top_y = float(h) * 0.14
        bh = max(1.0, float(getattr(ref_perc, "body_height_px", h * 0.77)))

    def _kp_y(k1: str, k2: str, fallback: float) -> float:
        p1, p2 = ref_kps.get(k1), ref_kps.get(k2)
        if p1 is not None and p2 is not None:
            return 0.5 * (float(p1[1]) + float(p2[1]))
        if p1 is not None:
            return float(p1[1])
        if p2 is not None:
            return float(p2[1])
        return fallback

    shoulder_y = _kp_y("left_shoulder", "right_shoulder", body_top_y + 0.19 * bh)
    hip_y = _kp_y("left_hip", "right_hip", body_top_y + 0.49 * bh)
    waist_y = shoulder_y + 0.68 * (hip_y - shoulder_y)
    wrist_y = _kp_y("left_wrist", "right_wrist", body_top_y + 0.50 * bh)
    ankle_y = _kp_y("left_ankle", "right_ankle", body_top_y + 0.90 * bh)

    ls, rs = ref_kps.get("left_shoulder"), ref_kps.get("right_shoulder")
    if ls is not None and rs is not None:
        sh_x0, sh_x1 = min(float(ls[0]), float(rs[0])), max(float(ls[0]), float(rs[0]))
    else:
        sh_x0, sh_x1 = w * 0.38, w * 0.62

    garm_b = (cand_garm > 0.5) if cand_garm is not None else np.zeros((h, w), dtype=bool)
    if cand_parsing is not None:
        upper_b = (cand_parsing == 4) & garm_b  # SEGFORMER_UPPER_CLOTHES
        lower_b = (cand_parsing == 6) & garm_b  # SEGFORMER_PANTS
    else:
        upper_b = np.zeros((h, w), dtype=bool)
        upper_b[: int(min(h, hip_y + 60)), :] = garm_b[: int(min(h, hip_y + 60)), :]
        lower_b = np.zeros((h, w), dtype=bool)
        lower_b[int(max(0, waist_y)) :, :] = garm_b[int(max(0, waist_y)) :, :]

    # (a) Jacket/top hem y vs hip/waist target (only when an upper-body layer exists)
    target_hem_y = hip_y - 0.015 * bh
    torso_x0, torso_x1 = max(0, int(round(sh_x0))), min(w, int(round(sh_x1)))
    hem_tol_px = 0.02 * float(h)
    if check_upper:
        upper_torso_ys = np.where(upper_b[:, torso_x0:torso_x1])[0] if torso_x1 > torso_x0 else np.where(upper_b)[0]
        if len(upper_torso_ys) > 20:
            jacket_hem_y = float(np.percentile(upper_torso_ys, 97))
        elif np.any(upper_b):
            jacket_hem_y = float(np.percentile(np.where(upper_b)[0], 95))
        else:
            jacket_hem_y = target_hem_y
        hem_err_px = abs(jacket_hem_y - target_hem_y)
        hem_ok = hem_err_px <= hem_tol_px
    else:
        jacket_hem_y = target_hem_y
        hem_err_px = 0.0
        hem_ok = True

    # (b) Sleeve end y vs wrist y (only when an upper-body layer exists)
    sleeve_tol_px = 0.03 * float(h)
    if check_upper:
        arm_mask = upper_b.copy()
        if torso_x1 > torso_x0:
            arm_mask[:, torso_x0:torso_x1] = False
        arm_ys = np.where(arm_mask)[0]
        if len(arm_ys) > 20:
            sleeve_end_y = float(np.percentile(arm_ys, 97))
        else:
            sleeve_end_y = jacket_hem_y
        sleeve_err_px = abs(sleeve_end_y - wrist_y)
        sleeve_ok = sleeve_err_px <= sleeve_tol_px
    else:
        sleeve_end_y = wrist_y
        sleeve_err_px = 0.0
        sleeve_ok = True

    # (c) Garment silhouette width at chest/waist <= body width * (1 + ease_cm/body_cm) + 8px
    #     (only when an upper-body layer exists)
    ease_ratio = 0.12
    if check_upper:
        for fd in fit_deltas or []:
            fd_slot = str(fd.get("slot") or "").strip().lower()
            if fd_slot in ("outerwear", "inner_top", "mid_layer", "one_piece") and (
                present_slots is None or fd_slot in present_slots
            ):
                pe = fd.get("primary_ease_cm")
                bm = (fd.get("body_measurements_cm") or {}).get("chest_cm")
                if isinstance(pe, (int, float)) and isinstance(bm, (int, float)) and bm > 20.0:
                    ease_ratio = max(0.05, min(0.22, float(pe) / float(bm)))

    def _band_width(mask_b: np.ndarray, y_center: float) -> float:
        yc = int(round(y_center))
        y0, y1 = max(0, yc - 4), min(h, yc + 5)
        ws: List[float] = []
        for yr in range(y0, y1):
            xs = np.where(mask_b[yr])[0]
            if len(xs) >= 2:
                ws.append(float(xs.max() - xs.min()))
        return float(np.median(ws)) if ws else 0.0

    chest_y = shoulder_y + 0.30 * (hip_y - shoulder_y)
    ref_fg_b = (ref_fg > 0.5) if ref_fg is not None else np.zeros((h, w), dtype=bool)
    ref_chest_w = _band_width(ref_fg_b, chest_y) or float((getattr(ref_perc, "silhouette_widths_px", {}) or {}).get("chest_px", 230.0))
    ref_waist_w = _band_width(ref_fg_b, waist_y) or float((getattr(ref_perc, "silhouette_widths_px", {}) or {}).get("waist_px", 240.0))

    max_chest_w = ref_chest_w * (1.0 + ease_ratio) + 8.0
    max_waist_w = ref_waist_w * (1.0 + ease_ratio) + 8.0
    if check_upper:
        cand_chest_w = _band_width(upper_b if np.any(upper_b) else garm_b, chest_y)
        cand_waist_w = _band_width(garm_b, waist_y)
        width_ok = (cand_chest_w <= max_chest_w) and (cand_waist_w <= max_waist_w)
    else:
        cand_chest_w = 0.0
        cand_waist_w = 0.0
        width_ok = True

    # (d) Pant hem at ankle band (only when a bottom/legwear layer exists)
    ankle_tol_px = 0.035 * float(h)
    if check_lower:
        lower_ys = np.where(lower_b)[0]
        if len(lower_ys) > 20:
            pant_hem_y = float(np.percentile(lower_ys, 98))
        elif np.any(garm_b):
            pant_hem_y = float(np.percentile(np.where(garm_b)[0], 98))
        else:
            pant_hem_y = ankle_y
        pant_hem_err_px = abs(pant_hem_y - ankle_y)
        pant_hem_ok = pant_hem_err_px <= ankle_tol_px
    else:
        pant_hem_y = ankle_y
        pant_hem_err_px = 0.0
        pant_hem_ok = True

    reasons: List[str] = []
    if check_upper and not hem_ok:
        reasons.append(f"jacket hem y={jacket_hem_y:.0f} vs target {target_hem_y:.0f} (err {hem_err_px:.1f}px > {hem_tol_px:.1f}px)")
    if check_upper and not sleeve_ok:
        reasons.append(f"sleeve end y={sleeve_end_y:.0f} vs wrist {wrist_y:.0f} (err {sleeve_err_px:.1f}px > {sleeve_tol_px:.1f}px)")
    if check_upper and not width_ok:
        reasons.append(
            f"width excess (chest {cand_chest_w:.0f}>{max_chest_w:.0f}px or waist {cand_waist_w:.0f}>{max_waist_w:.0f}px)"
        )
    if check_lower and not pant_hem_ok:
        reasons.append(f"pant hem y={pant_hem_y:.0f} vs ankle {ankle_y:.0f} (err {pant_hem_err_px:.1f}px > {ankle_tol_px:.1f}px)")

    return IP5Result(
        jacket_hem_y=jacket_hem_y,
        target_hem_y=target_hem_y,
        hem_err_px=hem_err_px,
        hem_ok=hem_ok,
        sleeve_end_y=sleeve_end_y,
        wrist_y=wrist_y,
        sleeve_err_px=sleeve_err_px,
        sleeve_ok=sleeve_ok,
        chest_w_px=cand_chest_w,
        max_chest_w_px=max_chest_w,
        waist_w_px=cand_waist_w,
        max_waist_w_px=max_waist_w,
        width_ok=width_ok,
        pant_hem_y=pant_hem_y,
        ankle_y=ankle_y,
        pant_hem_err_px=pant_hem_err_px,
        pant_hem_ok=pant_hem_ok,
        passed=len(reasons) == 0,
        reason="; ".join(reasons),
        upper_checked=check_upper,
        lower_checked=check_lower,
    )


def _extract_person_lowest_silhouette_row(
    perc: Any,
    expected_h: int,
) -> Optional[float]:
    """Return the lowest silhouette row index from a PerceptionBundle's person segmentation."""
    if perc is None:
        return None
    fg = getattr(perc, "foreground_matte", None)
    if fg is not None and getattr(fg, "ndim", 0) >= 2 and fg.shape[0] == expected_h:
        fg_ys = np.where(fg > 0.5)[0]
        if len(fg_ys) > 0:
            return float(int(fg_ys.max()))
    parsing = getattr(perc, "parsing_map", None)
    if parsing is not None and getattr(parsing, "ndim", 0) >= 2 and parsing.shape[0] == expected_h:
        p_ys = np.where(parsing > 0)[0]
        if len(p_ys) > 0:
            return float(int(p_ys.max()))
    return None


def evaluate_shoes_qa(
    cand_perc: Any,
    ref_perc: Optional[Any] = None,
    *,
    img_h: Optional[int] = None,
    bottom_band_fraction: float = SHOES_QA_BOTTOM_BAND_FRACTION,
    floor_tolerance_fraction: float = SHOES_QA_FLOOR_TOLERANCE_FRACTION,
) -> ShoesQAResult:
    """Verify post-pass footwear presence and floor-plane contact (docs/SHOE-LAYER-SPEC.md P2).

    Checks:
      1. At least one SegFormer-Clothes shoe class (`SEGFORMER_LEFT_SHOE` or
         `SEGFORMER_RIGHT_SHOE`) is detected in the bottom `bottom_band_fraction`
         (default 20%) of the frame. Fails with `QA_SHOES_MISSING` otherwise.
      2. The shoe mask bottom edge falls within `floor_tolerance_fraction * frame_h`
         (default 2% of frame height) of the person segmentation's lowest silhouette
         row (reusing `ref_perc` foreground/parsing silhouette, falling back to
         `cand_perc`). Fails with `QA_SHOES_FLOOR_MISMATCH` otherwise.
    """
    parsing = getattr(cand_perc, "parsing_map", None) if cand_perc is not None else None
    if parsing is None or getattr(parsing, "ndim", 0) < 2 or parsing.shape[0] == 0:
        h_fallback = max(1, int(img_h or 1))
        band_start = max(0, min(h_fallback - 1, int(math.floor(h_fallback * (1.0 - bottom_band_fraction)))))
        tol_px = float(h_fallback) * float(floor_tolerance_fraction)
        person_y = _extract_person_lowest_silhouette_row(ref_perc, h_fallback)
        return ShoesQAResult(
            shoe_classes_detected=(),
            shoe_pixel_count=0,
            shoe_bottom_y=None,
            person_lowest_y=person_y,
            floor_delta_px=None,
            floor_tolerance_px=tol_px,
            bottom_band_start_y=band_start,
            passed=False,
            error_code=QA_SHOES_MISSING,
            reason=QA_SHOES_MISSING,
        )

    h = int(parsing.shape[0])
    band_start = max(0, min(h - 1, int(math.floor(h * (1.0 - float(bottom_band_fraction))))))
    tol_px = float(h) * float(floor_tolerance_fraction)

    bottom_slice = parsing[band_start:, :]
    left_mask = bottom_slice == SEGFORMER_LEFT_SHOE
    right_mask = bottom_slice == SEGFORMER_RIGHT_SHOE
    detected: List[int] = []
    if bool(np.any(left_mask)):
        detected.append(SEGFORMER_LEFT_SHOE)
    if bool(np.any(right_mask)):
        detected.append(SEGFORMER_RIGHT_SHOE)

    shoe_bottom_mask = left_mask | right_mask
    shoe_px = int(np.sum(shoe_bottom_mask))

    person_lowest_y = _extract_person_lowest_silhouette_row(ref_perc, h)
    if person_lowest_y is None:
        person_lowest_y = _extract_person_lowest_silhouette_row(cand_perc, h)

    if not detected or shoe_px == 0:
        return ShoesQAResult(
            shoe_classes_detected=tuple(detected),
            shoe_pixel_count=0,
            shoe_bottom_y=None,
            person_lowest_y=person_lowest_y,
            floor_delta_px=None,
            floor_tolerance_px=tol_px,
            bottom_band_start_y=band_start,
            passed=False,
            error_code=QA_SHOES_MISSING,
            reason=QA_SHOES_MISSING,
        )

    shoe_ys_rel = np.where(shoe_bottom_mask)[0]
    shoe_bottom_y = float(band_start + int(shoe_ys_rel.max()))
    if person_lowest_y is None:
        return ShoesQAResult(
            shoe_classes_detected=tuple(detected),
            shoe_pixel_count=shoe_px,
            shoe_bottom_y=shoe_bottom_y,
            person_lowest_y=None,
            floor_delta_px=None,
            floor_tolerance_px=tol_px,
            bottom_band_start_y=band_start,
            passed=False,
            error_code=QA_SHOES_FLOOR_MISMATCH,
            reason=QA_SHOES_FLOOR_MISMATCH,
        )

    floor_delta_px = abs(shoe_bottom_y - person_lowest_y)
    if floor_delta_px > tol_px:
        return ShoesQAResult(
            shoe_classes_detected=tuple(detected),
            shoe_pixel_count=shoe_px,
            shoe_bottom_y=shoe_bottom_y,
            person_lowest_y=person_lowest_y,
            floor_delta_px=floor_delta_px,
            floor_tolerance_px=tol_px,
            bottom_band_start_y=band_start,
            passed=False,
            error_code=QA_SHOES_FLOOR_MISMATCH,
            reason=QA_SHOES_FLOOR_MISMATCH,
        )

    return ShoesQAResult(
        shoe_classes_detected=tuple(detected),
        shoe_pixel_count=shoe_px,
        shoe_bottom_y=shoe_bottom_y,
        person_lowest_y=person_lowest_y,
        floor_delta_px=floor_delta_px,
        floor_tolerance_px=tol_px,
        bottom_band_start_y=band_start,
        passed=True,
        error_code=None,
        reason="",
    )


def evaluate_inter_pass_gates(
    *,
    ip1: IP1Result,
    ip2: IP2Result,
    ip3: IP3Result,
    ip4: Optional[IP4Result] = None,
    ip5: Optional[IP5Result] = None,
    ip1_arcface_raw: Optional[float] = None,
    shoes_qa: Optional[ShoesQAResult] = None,
    attempt: int = 1,
) -> InterPassQAReport:
    """Aggregate IP-1/IP-2/IP-3/IP-4/IP-5/ShoesQA and decide advance vs. single retry vs. Track-1 escalation."""
    warnings: List[str] = []
    if not ip1.passed:
        warnings.append(f"IP-1 failed: {ip1.reason}")
    if not ip2.passed:
        warnings.append(f"IP-2 failed: {ip2.reason}")
    if not ip3.passed:
        warnings.append(f"IP-3 failed: {ip3.reason}")
    if ip4 is not None and not ip4.passed:
        warnings.append(f"IP-4 failed: {ip4.reason}")
    if ip5 is not None and not ip5.passed:
        warnings.append(f"IP-5 failed: {ip5.reason}")
    if shoes_qa is not None and not shoes_qa.passed:
        warnings.append(shoes_qa.error_code or QA_SHOES_MISSING)

    passed = (
        ip1.passed
        and ip2.passed
        and ip3.passed
        and (ip4.passed if ip4 is not None else True)
        and (ip5.passed if ip5 is not None else True)
        and (shoes_qa.passed if shoes_qa is not None else True)
    )
    if passed:
        action = "advance"
    elif attempt <= 1:
        action = "retry_single_pass"
    else:
        action = "escalate_track1"

    return InterPassQAReport(
        ip1=ip1,
        ip2=ip2,
        ip3=ip3,
        ip4=ip4,
        ip5=ip5,
        ip1_arcface_raw=ip1_arcface_raw,
        shoes_qa=shoes_qa,
        passed=passed,
        warnings=warnings,
        recommended_action=action,
    )
