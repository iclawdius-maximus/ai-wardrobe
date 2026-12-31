"""Stage 4b: Stacked Multi-Garment Analytical Fit Engine (Engine Server CPU, <50ms, $0).

Implements V2 §4 "Stacked Multi-Garment Analytical Fit Engine Upgrade":
  - Evaluates inner layers (`bottom`, `inner_top`, `one_piece`) directly against
    the subject's `BodyMeasurementProfile`.
  - Evaluates mid & outer layers (`mid_layer`, `outerwear`) against
    `BodyMeasurementProfile + Σ(inner_layer_loft_cm)`:
      * Thin cotton jersey tee -> +1.0 cm effective chest circumference, +0.4 cm upper-arm
      * Heavyweight fleece hoodie -> +4.5 cm effective chest circumference, +2.5 cm upper-arm
      * Or computed directly from garment `loftMm` when supplied (`2 * pi * loft_cm * compress`).
  - Accounts for `fabric_stretch` (`rigid` | `low` | `medium` | `high`) when classifying
    `Too Tight` vs `Fitted` vs `Tailored` vs `Relaxed` vs `Oversized`.
  - Emits explicit cross-layer conflict warnings (e.g., jacket fits Tailored over tee
    but becomes Too Tight over heavyweight hoodie with sleeve binding).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

# Default effective circumference loft added to underlying layers (V2 §4)
CATEGORY_LOFT_CM: Dict[str, Tuple[float, float]] = {
    # category: (chest_loft_cm, upper_arm_loft_cm)
    "tee": (1.0, 0.4),
    "shirt": (1.2, 0.5),
    "button_down": (1.2, 0.5),
    "polo": (1.3, 0.5),
    "sweater": (3.2, 1.8),
    "cardigan": (2.8, 1.5),
    "vest": (2.4, 0.0),
    "hoodie": (4.5, 2.5),
    "fleece": (4.5, 2.5),
    "jacket": (3.0, 1.8),
    "coat": (4.0, 2.2),
    "jeans": (0.8, 0.0),
    "trousers": (0.6, 0.0),
    "tights": (0.0, 0.0),
    "leggings": (0.0, 0.0),
    "stockings": (0.0, 0.0),
    "socks": (0.0, 0.0),
    "slip": (0.3, 0.0),
    "camisole": (0.3, 0.0),
    "bodysuit": (0.4, 0.1),
    "shapewear": (0.0, 0.0),
}

# Stretch allowance reduces tight-fit discomfort slightly for high-stretch knits
STRETCH_TOLERANCE_CM: Dict[str, float] = {
    "rigid": 0.0,
    "low": 0.5,
    "medium": 1.5,
    "high": 3.0,
}


def compute_layer_loft_cm(
    slot: str,
    category: str = "",
    specs_cm: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Return `(chest_loft_cm, upper_arm_loft_cm)` contributed to outer layers stacked over this garment."""
    if slot in ("bottom", "shoes", "legwear", "accessories", "watch"):
        return (0.0, 0.0)

    specs = specs_cm or {}
    cat_key = category.strip().lower()
    if cat_key in CATEGORY_LOFT_CM:
        return CATEGORY_LOFT_CM[cat_key]

    loft_mm = specs.get("loftMm", specs.get("loft_mm"))
    if isinstance(loft_mm, (int, float)) and loft_mm > 0:
        # 2 * pi * radial_loft_cm * fabric_compression_factor (0.95)
        chest_loft = round((loft_mm / 10.0) * 2.0 * math.pi * 0.95, 2)
        arm_loft = round(chest_loft * 0.55, 2)
        return (chest_loft, arm_loft)

    if slot == "base_layer":
        return (0.3, 0.0)
    if slot == "inner_top":
        return (1.0, 0.4)
    if slot == "mid_layer":
        return (3.5, 2.0)
    if slot == "outerwear":
        return (3.0, 1.8)
    return (1.0, 0.4)


def classify_fit_verdict(
    ease_cm: float,
    slot: str,
    fabric_stretch: str = "medium",
) -> str:
    """Classify net ease (garment - effective body) into human-readable FitVerdict."""
    tol = STRETCH_TOLERANCE_CM.get(fabric_stretch, 1.0)
    adj = ease_cm + tol * 0.5

    if slot == "bottom":
        if adj < 0.5:
            return "Too Tight"
        if adj < 3.0:
            return "Fitted"
        if adj < 6.5:
            return "Tailored"
        if adj < 11.5:
            return "Relaxed"
        return "Oversized"

    if slot == "outerwear":
        if adj < 3.5:
            return "Too Tight"
        if adj < 7.5:
            return "Fitted"
        if adj < 13.0:
            return "Tailored"
        if adj < 20.0:
            return "Relaxed"
        return "Oversized"

    # inner_top | mid_layer | one_piece
    if adj < 1.5:
        return "Too Tight"
    if adj < 5.5:
        return "Fitted"
    if adj < 11.0:
        return "Tailored"
    if adj < 17.5:
        return "Relaxed"
    return "Oversized"


def _spec_val(specs: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = specs.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def evaluate_stacked_fit(
    outfit_id: str,
    body_measurements_cm: Dict[str, float],
    layers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate stacked per-garment ease deltas & cross-layer bulk conflicts (<50ms CPU)."""
    chest_body = float(body_measurements_cm.get("chest_cm", 98.0))
    waist_body = float(body_measurements_cm.get("waist_cm", 82.0))
    hip_body = float(body_measurements_cm.get("hip_cm", 98.0))
    shoulder_body = float(body_measurements_cm.get("shoulder_cm", 44.5))
    inseam_body = float(body_measurements_cm.get("inseam_cm", 77.0))

    sorted_layers = sorted(
        layers,
        key=lambda l: (int(l.get("z_index", 20)), str(l.get("garment_id", ""))),
    )

    cumulative_chest_loft = 0.0
    cumulative_arm_loft = 0.0
    inner_layer_names: List[str] = []

    layer_results: List[Dict[str, Any]] = []
    cross_layer_warnings: List[str] = []

    for item in sorted_layers:
        garment = item.get("garment") or {}
        gid = str(item.get("garment_id") or garment.get("id") or "garment")
        name = str(garment.get("name") or item.get("name") or gid)
        slot = str(item.get("slot") or garment.get("slot") or "inner_top")
        z_index = int(item.get("z_index", 20))
        size = str(item.get("size") or garment.get("sizeLabel") or "M")
        category = str(item.get("category") or garment.get("category") or "")
        stretch = str(item.get("fabric_stretch") or garment.get("fabricStretch") or "medium")
        specs = garment.get("specsCm") or garment.get("specs_cm") or item.get("specs_cm") or {}

        is_torso = slot not in ("bottom", "shoes", "legwear", "accessories", "watch")
        loft_chest_under = cumulative_chest_loft if is_torso else 0.0
        loft_arm_under = cumulative_arm_loft if is_torso else 0.0

        deltas: Dict[str, float] = {}
        notes: List[str] = []
        primary_ease: Optional[float] = None
        base_ease_without_loft: Optional[float] = None

        if slot in ("shoes", "accessories", "watch"):
            pass
        elif slot in ("bottom", "legwear"):
            g_waist = _spec_val(specs, "waistCm", "waist_cm")
            g_hip = _spec_val(specs, "hipCm", "hip_cm")
            g_inseam = _spec_val(specs, "inseamCm", "inseam_cm")
            if g_waist is not None:
                primary_ease = round(g_waist - waist_body, 1)
                deltas["waist_cm"] = primary_ease
            if g_hip is not None:
                deltas["hip_cm"] = round(g_hip - hip_body, 1)
            if g_inseam is not None:
                deltas["inseam_cm"] = round(g_inseam - inseam_body, 1)
        else:
            g_chest = _spec_val(specs, "chestCm", "chest_cm")
            g_waist = _spec_val(specs, "waistCm", "waist_cm")
            g_shoulder = _spec_val(specs, "shoulderCm", "shoulder_cm")
            if g_chest is not None:
                base_ease_without_loft = round(g_chest - chest_body, 1)
                primary_ease = round(g_chest - (chest_body + loft_chest_under), 1)
                deltas["chest_cm"] = primary_ease
            if g_waist is not None:
                deltas["waist_cm"] = round(g_waist - (waist_body + loft_chest_under * 0.7), 1)
            if g_shoulder is not None:
                deltas["shoulder_cm"] = round(
                    g_shoulder - (shoulder_body + loft_arm_under * 0.4), 1
                )

        if primary_ease is None:
            verdict = "Unknown"
        else:
            verdict = classify_fit_verdict(primary_ease, slot, stretch)

        if verdict == "Too Tight":
            notes.append(f"Restrictive fit ({primary_ease:+.1f} cm ease; {stretch} stretch)")
        elif verdict == "Oversized":
            notes.append(f"Oversized silhouette ({primary_ease:+.1f} cm ease; dropped shoulder/drape)")

        # Cross-layer bulk conflict detection (V2 §4 & §6 O6)
        if is_torso and loft_chest_under >= 2.5 and primary_ease is not None:
            solo_verdict = (
                classify_fit_verdict(base_ease_without_loft, slot, stretch)
                if base_ease_without_loft is not None
                else verdict
            )
            if verdict in ("Too Tight", "Fitted") and (
                verdict == "Too Tight" or solo_verdict != verdict or loft_arm_under >= 2.0
            ):
                under_desc = " + ".join(inner_layer_names) or "inner layers"
                binding_note = " — expect chest/sleeve binding" if loft_arm_under >= 2.0 else ""
                cross_layer_warnings.append(
                    f"{name} ({size}) fits {solo_verdict} alone ({base_ease_without_loft:+.1f} cm ease), "
                    f"but drops to {verdict} ({primary_ease:+.1f} cm net ease) over +{loft_chest_under:.1f} cm "
                    f"bulk from {under_desc}{binding_note}."
                )

        layer_results.append(
            {
                "garment_id": gid,
                "name": name,
                "slot": slot,
                "z_index": z_index,
                "size": size,
                "verdict": verdict,
                "primary_ease_cm": primary_ease,
                "inner_loft_added_cm": round(loft_chest_under, 2),
                "upper_arm_loft_added_cm": round(loft_arm_under, 2),
                "dimension_deltas_cm": deltas,
                "notes": notes,
            }
        )

        if is_torso:
            c_loft, a_loft = compute_layer_loft_cm(slot, category, specs)
            cumulative_chest_loft = round(cumulative_chest_loft + c_loft, 2)
            cumulative_arm_loft = round(cumulative_arm_loft + a_loft, 2)
            inner_layer_names.append(name)

    verdicts = [r["verdict"] for r in layer_results]
    if "Too Tight" in verdicts:
        overall = "Too Tight"
    elif "Oversized" in verdicts:
        overall = "Oversized"
    elif all(v == "Unknown" for v in verdicts):
        overall = "Unknown"
    elif "Fitted" in verdicts:
        overall = "Fitted"
    elif "Relaxed" in verdicts:
        overall = "Relaxed"
    else:
        overall = "Tailored"

    return {
        "outfit_id": outfit_id,
        "overall_verdict": overall,
        "layers": layer_results,
        "cross_layer_warnings": cross_layer_warnings,
    }
