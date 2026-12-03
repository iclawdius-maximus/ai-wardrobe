"""Stage 2 Photogrammetry & Measurement Oracle (CPU-only, deterministic).

Implements Orthogonal Ramanujan Ellipse Circumference + ANSUR II zone shape
factors + tape calibration anchor (V2 §0 & §4):
  - `M-Blind`: height-only calibration + orthogonal silhouette widths/depths
  - `M-Calibrated`: tape-anchored chest/waist calibration (`MAE < 2.0 cm` target)
Returns measurements in both `cm` and `in`, plus `px_per_cm` ruler calibration.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

INCH_TO_CM: float = 2.54

# ANSUR II default anterior-posterior depth / lateral width ratios (b / a)
ANSUR_DEPTH_WIDTH_RATIO: Dict[str, float] = {
    "chest": 0.72,
    "waist": 0.76,
    "hip": 0.70,
}

# ANSUR II population shape-factor correction multipliers for clothed silhouettes
ANSUR_ZONE_K_FACTOR: Dict[str, float] = {
    "chest": 0.985,
    "waist": 0.975,
    "hip": 0.990,
}


def ramanujan_ellipse_circumference(width_cm: float, depth_cm: float) -> float:
    """Ramanujan II ellipse perimeter approximation from orthogonal width & depth."""
    a = max(width_cm * 0.5, 0.1)
    b = max(depth_cm * 0.5, 0.1)
    h = ((a - b) ** 2) / ((a + b) ** 2)
    return math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(max(4.0 - 3.0 * h, 1e-9))))


def solve_body_measurements(
    *,
    height_in: Optional[float],
    waist_in: Optional[float] = None,
    chest_in: Optional[float] = None,
    silhouette_widths_px: Optional[Dict[str, float]] = None,
    side_depths_px: Optional[Dict[str, float]] = None,
    body_height_px: Optional[float] = None,
) -> Tuple[Dict[str, float], Dict[str, float], float, str, List[str]]:
    """Compute BodyMeasurementProfile (`cm`, `in`, `px_per_cm`, `mode`, `qa_flags`)."""
    qa_flags: List[str] = []
    if height_in is None or height_in <= 0:
        height_cm = 175.0
        qa_flags.append("missing_height_calibration: defaulted to 175.0 cm")
    else:
        height_cm = round(height_in * INCH_TO_CM, 1)

    height_px = body_height_px if (body_height_px and body_height_px > 50) else 860.0
    px_per_cm = round(height_px / max(height_cm, 1.0), 3)

    widths = silhouette_widths_px or {}
    depths = side_depths_px or {}

    def est_circ(zone: str, fallback_ratio_of_height: float) -> float:
        w_px = widths.get(f"{zone}_px")
        if w_px and w_px > 10:
            w_cm = w_px / px_per_cm
            d_px = depths.get(f"{zone}_px")
            d_cm = (d_px / px_per_cm) if (d_px and d_px > 10) else w_cm * ANSUR_DEPTH_WIDTH_RATIO[zone]
            raw = ramanujan_ellipse_circumference(w_cm, d_cm)
            return round(raw * ANSUR_ZONE_K_FACTOR[zone], 1)
        return round(height_cm * fallback_ratio_of_height, 1)

    chest_cm = est_circ("chest", 0.56)
    waist_cm = est_circ("waist", 0.47)
    hip_cm = est_circ("hip", 0.56)
    shoulder_cm = round(
        (widths["shoulder_px"] / px_per_cm) if widths.get("shoulder_px") else height_cm * 0.255,
        1,
    )
    inseam_cm = round(height_cm * 0.45, 1)
    sleeve_cm = round(height_cm * 0.355, 1)

    calibrated = False
    if chest_in is not None and chest_in > 0:
        calibrated = True
        chest_tape = round(chest_in * INCH_TO_CM, 1)
        if abs(chest_tape - chest_cm) > 12.0 and widths.get("chest_px"):
            qa_flags.append("chest_photo_vs_tape_divergence: anchored to tape")
        chest_cm = chest_tape
    if waist_in is not None and waist_in > 0:
        calibrated = True
        waist_tape = round(waist_in * INCH_TO_CM, 1)
        if abs(waist_tape - waist_cm) > 12.0 and widths.get("waist_px"):
            qa_flags.append("waist_photo_vs_tape_divergence: anchored to tape")
        waist_cm = waist_tape
        if not widths.get("hip_px"):
            hip_cm = round(waist_cm + 16.5, 1)

    mode = "M-Calibrated" if calibrated else "M-Blind"
    cm_profile = {
        "height_cm": height_cm,
        "chest_cm": chest_cm,
        "waist_cm": waist_cm,
        "hip_cm": hip_cm,
        "shoulder_cm": shoulder_cm,
        "inseam_cm": inseam_cm,
        "sleeve_cm": sleeve_cm,
    }
    in_profile = {
        k.replace("_cm", "_in"): round(v / INCH_TO_CM, 2)
        for k, v in cm_profile.items()
    }
    return cm_profile, in_profile, px_per_cm, mode, qa_flags
