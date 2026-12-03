"""Unit tests for the Z-Index Topological Pass Compiler (V2 §3A & §3B)."""

from __future__ import annotations

from approach2_worker.zindex_compiler import compile_outfit_plan

LAYERS_3 = [
    {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
    {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
    {"garment_id": "g_jacket", "slot": "outerwear", "z_index": 30, "size": "L"},
]

LAYERS_4 = [
    {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
    {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
    {"garment_id": "g_hoodie", "slot": "mid_layer", "z_index": 25, "size": "XL", "category": "hoodie"},
    {"garment_id": "g_jacket", "slot": "outerwear", "z_index": 30, "size": "L"},
]


def test_untucked_3piece_open_jacket_order_and_masks() -> None:
    plan = compile_outfit_plan(
        "o3",
        LAYERS_3,
        {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
    )
    assert plan.tuck_order_inverted is False
    assert [p.slot for p in plan.passes] == ["bottom", "inner_top", "outerwear"]
    assert plan.passes[0].mask_strategy == "full_bottom"
    assert plan.passes[1].mask_strategy == "full_torso"
    assert "pixel_lock_bottom_below_top_hem_plus_12px" in plan.passes[1].freeze_rules

    outer = plan.passes[2]
    assert outer.mask_strategy == "split_lapel_hollow_center"
    assert outer.central_corridor_freeze_ratio == 0.36
    assert 16 <= outer.feather_px <= 20

    # <= 3 garments -> single joint pass in Track 1
    assert len(plan.track1_stages) == 1
    assert len(plan.track1_stages[0].garment_ids) == 3


def test_tucked_3piece_inverts_bottom_and_inner_top_with_waistband_override() -> None:
    plan = compile_outfit_plan(
        "o4",
        LAYERS_3,
        {"tuck_mode": "tucked", "outerwear_closure": "open", "sleeve_style": "full"},
    )
    assert plan.tuck_order_inverted is True
    assert [p.slot for p in plan.passes] == ["inner_top", "bottom", "outerwear"]

    bottom_pass = plan.passes[1]
    assert bottom_pass.mask_strategy == "waistband_override"
    assert bottom_pass.tuck_transition_band_px == 12
    assert "pixel_lock_above_waist_row_minus_12px" in bottom_pass.freeze_rules
    assert plan.passes[2].mask_strategy == "split_lapel_hollow_center"


def test_french_tuck_also_inverts_order_with_wider_transition_band() -> None:
    plan = compile_outfit_plan(
        "o2_french",
        LAYERS_3[:2],
        {"tuck_mode": "french_tuck", "outerwear_closure": "open", "sleeve_style": "full"},
    )
    assert plan.tuck_order_inverted is True
    assert [p.slot for p in plan.passes] == ["inner_top", "bottom"]
    assert plan.passes[1].mask_strategy == "waistband_override"
    assert plan.passes[1].tuck_transition_band_px == 18


def test_zipped_outerwear_uses_dilated_closed_mask() -> None:
    plan = compile_outfit_plan(
        "o3_zipped",
        LAYERS_3,
        {"tuck_mode": "untucked", "outerwear_closure": "zipped", "sleeve_style": "full"},
    )
    outer = plan.passes[2]
    assert outer.mask_strategy == "closed_outerwear_dilated"
    assert outer.dilation_cm >= 3.0
    assert outer.central_corridor_freeze_ratio == 0.0


def test_4piece_stack_compiles_two_track1_stages_and_wider_outerwear_corridor() -> None:
    plan = compile_outfit_plan(
        "o6",
        LAYERS_4,
        {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
    )
    assert [p.slot for p in plan.passes] == ["bottom", "inner_top", "mid_layer", "outerwear"]
    assert plan.passes[2].mask_strategy == "mid_layer_closed"
    assert plan.passes[3].mask_strategy == "split_lapel_hollow_center"
    assert plan.passes[3].central_corridor_freeze_ratio == 0.40

    # 4 garments -> 2 joint stages in Track 1
    assert len(plan.track1_stages) == 2
    assert plan.track1_stages[0].slots == ["bottom", "inner_top"]
    assert plan.track1_stages[1].slots == ["mid_layer", "outerwear"]
    assert plan.track1_stages[1].preserve_inner_center_chest is True
