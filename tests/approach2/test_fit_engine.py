"""Unit tests for the Stacked Multi-Garment Analytical Fit Engine, Photogrammetry & Cache Key."""

from __future__ import annotations

from approach2_engine.cache_key import compute_outfit_cache_key
from approach2_engine.fit_engine import (
    classify_fit_verdict,
    compute_layer_loft_cm,
    evaluate_stacked_fit,
)
from approach2_engine.photogrammetry import (
    ramanujan_ellipse_circumference,
    solve_body_measurements,
)

BODY_STD = {
    "height_cm": 177.8,
    "chest_cm": 99.0,
    "waist_cm": 81.3,
    "hip_cm": 98.0,
    "shoulder_cm": 45.0,
    "inseam_cm": 77.0,
}

G1_TEE = {
    "garment_id": "g1_true_tee_M",
    "slot": "inner_top",
    "z_index": 20,
    "size": "M",
    "category": "tee",
    "fabric_stretch": "medium",
    "specs_cm": {"chest_cm": 105.0, "waist_cm": 102.0, "shoulder_cm": 45.5},
}

G2_TIGHT_SHIRT = {
    "garment_id": "g2_tight_shirt_S",
    "slot": "inner_top",
    "z_index": 20,
    "size": "S",
    "category": "shirt",
    "fabric_stretch": "low",
    "specs_cm": {"chest_cm": 96.0, "waist_cm": 88.0, "shoulder_cm": 42.0},
}

G3_HOODIE_XL = {
    "garment_id": "g3_oversized_hoodie_XL",
    "slot": "mid_layer",
    "z_index": 25,
    "size": "XL",
    "category": "hoodie",
    "fabric_stretch": "medium",
    "specs_cm": {"chest_cm": 126.0, "waist_cm": 118.0, "shoulder_cm": 56.0},
}

G5_JEANS = {
    "garment_id": "g5_jeans_32x30",
    "slot": "bottom",
    "z_index": 10,
    "size": "32x30",
    "category": "jeans",
    "fabric_stretch": "rigid",
    "specs_cm": {"waist_cm": 84.5, "hip_cm": 103.0, "inseam_cm": 76.2},
}

G6_JACKET_M = {
    "garment_id": "g6_denim_jacket_M",
    "slot": "outerwear",
    "z_index": 30,
    "size": "M",
    "category": "jacket",
    "fabric_stretch": "rigid",
    "specs_cm": {"chest_cm": 106.5, "waist_cm": 102.0, "shoulder_cm": 47.0},
}


def test_layer_loft_values_match_v2_spec() -> None:
    tee_chest, tee_arm = compute_layer_loft_cm("inner_top", "tee")
    hoodie_chest, hoodie_arm = compute_layer_loft_cm("mid_layer", "hoodie")
    bottom_chest, bottom_arm = compute_layer_loft_cm("bottom", "jeans")

    assert tee_chest == 1.0
    assert hoodie_chest == 4.5
    assert hoodie_arm == 2.5
    assert bottom_chest == 0.0 and bottom_arm == 0.0
    assert hoodie_chest > tee_chest and hoodie_arm > tee_arm


def test_o3_jacket_over_tee_has_comfortable_ease() -> None:
    report = evaluate_stacked_fit("o3", BODY_STD, [G5_JEANS, G1_TEE, G6_JACKET_M])
    by_id = {l["garment_id"]: l for l in report["layers"]}

    assert by_id["g5_jeans_32x30"]["verdict"] == "Tailored"
    assert by_id["g1_true_tee_M"]["verdict"] == "Tailored"
    # Jacket over thin tee (+1.0 cm chest loft): 106.5 - (99.0 + 1.0) = +6.5 cm -> Fitted/Tailored, no conflict
    assert by_id["g6_denim_jacket_M"]["inner_loft_added_cm"] == 1.0
    assert by_id["g6_denim_jacket_M"]["primary_ease_cm"] == 6.5
    assert report["cross_layer_warnings"] == []


def test_o6_jacket_over_tee_and_heavyweight_hoodie_triggers_conflict() -> None:
    """V2 §4 & §6 O6: Jacket fits fine over tee, becomes Too Tight over thick hoodie."""
    report = evaluate_stacked_fit(
        "o6", BODY_STD, [G5_JEANS, G1_TEE, G3_HOODIE_XL, G6_JACKET_M]
    )
    by_id = {l["garment_id"]: l for l in report["layers"]}

    # Inner loft under jacket = tee (+1.0 cm) + hoodie (+4.5 cm) = +5.5 cm
    jacket = by_id["g6_denim_jacket_M"]
    assert jacket["inner_loft_added_cm"] == 5.5
    assert jacket["upper_arm_loft_added_cm"] == 2.9
    # 106.5 - (99.0 + 5.5) = +2.0 cm -> Too Tight for rigid outerwear (<3.5 cm)
    assert jacket["primary_ease_cm"] == 2.0
    assert jacket["verdict"] == "Too Tight"
    assert report["overall_verdict"] == "Too Tight"
    assert len(report["cross_layer_warnings"]) == 1
    assert "binding" in report["cross_layer_warnings"][0]


def test_o5_distinguishes_tight_inner_and_oversized_outer() -> None:
    oversized_outer = {**G3_HOODIE_XL, "slot": "outerwear", "z_index": 30}
    report = evaluate_stacked_fit("o5", BODY_STD, [G5_JEANS, G2_TIGHT_SHIRT, oversized_outer])
    by_id = {l["garment_id"]: l for l in report["layers"]}

    assert by_id["g2_tight_shirt_S"]["verdict"] == "Too Tight"
    assert by_id["g3_oversized_hoodie_XL"]["verdict"] == "Oversized"


def test_stretch_tolerance_affects_classification() -> None:
    assert classify_fit_verdict(1.2, "inner_top", "rigid") == "Too Tight"
    assert classify_fit_verdict(1.2, "inner_top", "high") == "Fitted"


def test_photogrammetry_calibrated_vs_blind() -> None:
    circ = ramanujan_ellipse_circumference(34.0, 24.5)
    assert 90.0 < circ < 96.0

    cm_blind, _, ppc_blind, mode_blind, _ = solve_body_measurements(
        height_in=70.0,
        silhouette_widths_px={"chest_px": 170.0, "waist_px": 140.0, "hip_px": 168.0},
        body_height_px=860.0,
    )
    assert mode_blind == "M-Blind"
    assert ppc_blind > 4.0
    assert cm_blind["height_cm"] == 177.8

    cm_cal, in_cal, _, mode_cal, _ = solve_body_measurements(
        height_in=70.0,
        waist_in=32.0,
        chest_in=39.0,
        silhouette_widths_px={"chest_px": 170.0, "waist_px": 140.0, "hip_px": 168.0},
        body_height_px=860.0,
    )
    assert mode_cal == "M-Calibrated"
    assert abs(cm_cal["waist_cm"] - 81.3) <= 0.1
    assert abs(in_cal["chest_in"] - 39.0) <= 0.05


def test_deterministic_cache_key_order_invariant_and_styling_sensitive() -> None:
    layers_a = [G5_JEANS, G1_TEE, G6_JACKET_M]
    layers_b = [G6_JACKET_M, G5_JEANS, G1_TEE]

    k1 = compute_outfit_cache_key(
        "av_subj01_v2", layers_a, {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    )
    k2 = compute_outfit_cache_key(
        "av_subj01_v2", layers_b, {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    )
    k_tucked = compute_outfit_cache_key(
        "av_subj01_v2", layers_a, {"tuck_mode": "tucked", "outerwear_closure": "open", "sleeve_style": "full"}
    )
    k_zipped = compute_outfit_cache_key(
        "av_subj01_v2", layers_a, {"tuck_mode": "untucked", "outerwear_closure": "zipped", "sleeve_style": "full"}
    )

    assert len(k1) == 64
    assert k1 == k2
    assert k1 != k_tucked
    assert k1 != k_zipped
