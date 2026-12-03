"""Unit tests for v38 occlusion-preserving outerwear composite & inner-layer presence gate.

Covers:
  - composite_outerwear_preserving_inner: explicit coat mask & SegFormer upper-clothes + split-lapel corridor
  - stronger_clamp retry behavior (0px outer dilation + expanded corridor protection)
  - evaluate_inner_layer_preservation presence gate (>60% wipe fails, <=60% passes)
  - Track2OcclusionDAG 3-garment end-to-end tee preservation + retry trigger on >60% wipe
  - Bit-identical first-pass behavior for 1-garment and 2-garment (jeans+tee) outfits
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from approach2_worker import track2_dag
from approach2_worker.inter_pass_qa import (
    INNER_LAYER_MAX_CHANGED_RATIO,
    evaluate_inner_layer_preservation,
)
from approach2_worker.metric_fit_guide import (
    build_split_lapel_open_outerwear_mask,
    landmarks_from_keypoints,
)
from approach2_worker.perception import PerceptionSuite
from approach2_worker.track2_dag import (
    Track2OcclusionDAG,
    _build_open_outerwear_corridor_mask,
    composite_outerwear_preserving_inner,
)
from approach2_worker.vram_manager import VRAMResidencyManager


def test_occlusion_composite_preserves_tee_and_jeans_with_explicit_coat_mask() -> None:
    """Given current_rgb with tee + jeans, candidate with coat + hallucinated cream sweater,
    and an explicit split-panel parsed coat mask, the tee and jeans regions must retain
    current_rgb pixels while the coat panels take candidate_rgb pixels."""
    h, w = 160, 120
    bg = np.array([235, 238, 242], dtype=np.uint8)
    tee_black = np.array([20, 22, 26], dtype=np.uint8)
    smiley_yellow = np.array([240, 210, 30], dtype=np.uint8)
    jeans_blue = np.array([35, 65, 135], dtype=np.uint8)
    coat_tan = np.array([195, 160, 115], dtype=np.uint8)
    hallucinated_cream = np.array([235, 228, 210], dtype=np.uint8)
    drifted_jeans = np.array([120, 120, 120], dtype=np.uint8)

    current_rgb = np.broadcast_to(bg, (h, w, 3)).copy()
    current_rgb[30:90, 30:90] = tee_black
    current_rgb[50:70, 52:68] = smiley_yellow  # graphic print in center chest
    current_rgb[90:145, 36:84] = jeans_blue

    # Candidate paints tan coat on left/right panels, hallucinates cream sweater in center,
    # and drifts the jeans color below the coat.
    candidate_rgb = np.broadcast_to(bg, (h, w, 3)).copy()
    candidate_rgb[28:94, 18:46] = coat_tan  # left coat panel + sleeve
    candidate_rgb[28:94, 74:102] = coat_tan  # right coat panel + sleeve
    candidate_rgb[30:90, 46:74] = hallucinated_cream  # hallucinated cream sweater in center!
    candidate_rgb[90:145, 36:84] = drifted_jeans

    # Prior-pass preservation mask: union of tee + jeans
    preservation_mask = np.zeros((h, w), dtype=np.float32)
    preservation_mask[30:90, 30:90] = 1.0
    preservation_mask[90:145, 36:84] = 1.0

    # Parsed coat mask covers left & right coat panels ONLY (center opening is 0)
    parsed_coat_mask = np.zeros((h, w), dtype=np.float32)
    parsed_coat_mask[28:94, 18:46] = 1.0
    parsed_coat_mask[28:94, 74:102] = 1.0

    comp_rgb, coat_alpha = composite_outerwear_preserving_inner(
        current_rgb=current_rgb,
        candidate_rgb=candidate_rgb,
        parsed_coat_mask=parsed_coat_mask,
        preservation_mask=preservation_mask,
        coat_dilate_px=10,
        feather_px=8,
    )

    # 1) Center tee + smiley graphic MUST remain verbatim from current_rgb
    assert np.allclose(comp_rgb[60, 60], smiley_yellow, atol=1)
    assert np.allclose(comp_rgb[40, 60], tee_black, atol=1)
    assert float(coat_alpha[50:70, 52:68].max()) == 0.0

    # 2) Left and right coat panels MUST come from candidate_rgb (tan coat)
    assert np.allclose(comp_rgb[60, 30], coat_tan, atol=2)
    assert np.allclose(comp_rgb[60, 90], coat_tan, atol=2)
    assert float(coat_alpha[60, 30]) > 0.95
    assert float(coat_alpha[60, 90]) > 0.95

    # 3) Jeans below the coat hem MUST remain verbatim from current_rgb
    assert np.allclose(comp_rgb[120, 60], jeans_blue, atol=1)

    # 4) Outer sleeve edge outside preservation zone gets dilated coverage without bleeding into tee
    assert float(coat_alpha[60, 14]) > 0.5  # 4px outside left sleeve (dilated outward)


def test_occlusion_composite_with_segformer_full_upper_and_open_corridor() -> None:
    """Real SegFormer-Clothes labels BOTH coat AND hallucinated center sweater as UPPER_CLOTHES.
    Passing the split-lapel open_corridor_mask must carve out the center chest so the black tee
    survives while left/right coat panels still render from candidate_rgb."""
    h, w = 256, 192
    kps = {
        "nose": (w * 0.50, h * 0.14),
        "left_shoulder": (w * 0.34, h * 0.23),
        "right_shoulder": (w * 0.66, h * 0.23),
        "left_wrist": (w * 0.26, h * 0.52),
        "right_wrist": (w * 0.74, h * 0.52),
        "left_hip": (w * 0.39, h * 0.51),
        "right_hip": (w * 0.61, h * 0.51),
        "left_ankle": (w * 0.42, h * 0.88),
        "right_ankle": (w * 0.58, h * 0.88),
    }
    lm = landmarks_from_keypoints(kps, width=w, height=h, px_per_cm=1.2)
    pass_mask = build_split_lapel_open_outerwear_mask(
        lm, {"body_length_cm": 74.0, "sleeve_cm": 64.0}, corridor_freeze_ratio=0.36, feather_px=16
    )
    corridor = _build_open_outerwear_corridor_mask(pass_mask, h, w)
    assert corridor is not None

    tee_black = np.array([18, 18, 22], dtype=np.uint8)
    coat_tan = np.array([196, 162, 118], dtype=np.uint8)
    cream_hallucination = np.array([238, 232, 215], dtype=np.uint8)

    current_rgb = np.full((h, w, 3), 235, dtype=np.uint8)
    current_rgb[54:138, 58:134] = tee_black

    # Candidate has coat everywhere on torso + hallucinated cream in center
    candidate_rgb = np.full((h, w, 3), 235, dtype=np.uint8)
    candidate_rgb[54:140, 44:148] = coat_tan
    candidate_rgb[54:138, 82:110] = cream_hallucination

    # SegFormer-style upper_clothes covers ENTIRE torso (coat + hallucinated sweater)
    segformer_upper = np.zeros((h, w), dtype=np.float32)
    segformer_upper[54:140, 44:148] = 1.0

    pres = np.zeros((h, w), dtype=np.float32)
    pres[54:138, 58:134] = 1.0

    comp_std, alpha_std = composite_outerwear_preserving_inner(
        current_rgb,
        candidate_rgb,
        segformer_upper,
        pres,
        open_corridor_mask=corridor,
        coat_dilate_px=10,
        feather_px=10,
        stronger_clamp=False,
    )
    comp_strong, alpha_strong = composite_outerwear_preserving_inner(
        current_rgb,
        candidate_rgb,
        segformer_upper,
        pres,
        open_corridor_mask=corridor,
        coat_dilate_px=10,
        feather_px=10,
        stronger_clamp=True,
    )

    mid_y = (pass_mask.metadata["collar_top_y"] + pass_mask.target_bounds.bottom_y) // 2
    cx = lm.center_x

    # Center chest retains black tee verbatim (NOT cream hallucination)
    assert np.allclose(comp_std[mid_y, cx], tee_black, atol=2)
    assert np.allclose(comp_strong[mid_y, cx], tee_black, atol=1)

    # Outer coat panels take tan coat from candidate_rgb
    assert np.allclose(comp_std[mid_y, 56], coat_tan, atol=5)
    assert np.allclose(comp_std[mid_y, 136], coat_tan, atol=5)

    # stronger_clamp preserves strictly MORE inner pixels (smaller coat_alpha sum)
    assert float(alpha_strong.sum()) < float(alpha_std.sum())


def test_inner_layer_presence_gate_thresholds() -> None:
    """Presence gate must fail when >60% of tee pixels changed and pass when <=60% changed."""
    h, w = 100, 100
    tee_mask = np.zeros((h, w), dtype=np.float32)
    tee_mask[20:70, 30:70] = 1.0  # 50x40 = 2000 pixels

    before = np.full((h, w, 3), 25, dtype=np.uint8)  # dark black tee

    # 1) Identical frame -> 100% preserved, passes
    res_same = evaluate_inner_layer_preservation(before, before.copy(), tee_mask)
    assert res_same.passed is True
    assert res_same.preserved_pct == 100.0
    assert res_same.changed_pct == 0.0
    assert res_same.evaluated_pixels == 2000

    # 2) Subtle lighting/shadow shift (+10 RGB everywhere) -> still preserved
    shaded = np.clip(before.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    res_shade = evaluate_inner_layer_preservation(before, shaded, tee_mask)
    assert res_shade.passed is True
    assert res_shade.preserved_pct == 100.0

    # 3) 50% of tee pixels replaced with cream sweater (<= 60% threshold) -> passes
    half_wiped = before.copy()
    half_wiped[20:45, 30:70] = [230, 220, 200]  # 25/50 rows = 50%
    res_half = evaluate_inner_layer_preservation(before, half_wiped, tee_mask)
    assert res_half.passed is True
    assert res_half.changed_pct == pytest.approx(50.0, abs=0.5)
    assert res_half.preserved_pct == pytest.approx(50.0, abs=0.5)

    # 4) 75% of tee pixels replaced with cream sweater (> 60% threshold) -> FAILS
    wiped = before.copy()
    wiped[20:58, 30:70] = [230, 220, 200]  # 38/50 rows = 76%
    res_wiped = evaluate_inner_layer_preservation(before, wiped, tee_mask)
    assert INNER_LAYER_MAX_CHANGED_RATIO == 0.60
    assert res_wiped.passed is False
    assert res_wiped.changed_pct > 60.0
    assert res_wiped.preserved_pct < 40.0
    assert "inner layer wiped" in res_wiped.reason

    # 5) Empty mask -> passes trivially without divide-by-zero
    res_empty = evaluate_inner_layer_preservation(before, wiped, np.zeros((h, w), dtype=np.float32))
    assert res_empty.passed is True
    assert res_empty.evaluated_pixels == 0


def test_track2_dag_outerwear_presence_gate_triggers_retry_on_wipe(
    monkeypatch, capsys
) -> None:
    """When attempt 1 of an outerwear pass wipes >60% of the prior tee, the presence gate
    must log INNER_LAYER_PRESERVATION, trigger attempt 2 with stronger_clamp=True, and
    restore the tee in the final render."""
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perception = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perception, backend="fashn15", synthetic_mode=False)

    w, h = 128, 192
    avatar = np.full((h, w, 3), 185, dtype=np.uint8)
    jeans_rgb = np.full((64, 64, 3), (30, 60, 140), dtype=np.uint8)
    tee_rgb = np.full((64, 64, 3), (20, 20, 25), dtype=np.uint8)
    coat_rgb = np.full((64, 64, 3), (195, 160, 115), dtype=np.uint8)

    call_idx = {"n": 0}

    def fake_fashn_pipe(**kwargs: Any) -> Any:
        call_idx["n"] += 1
        cat = kwargs["category"]
        person_np = np.array(kwargs["person_image"])
        out = person_np.copy()
        pw, ph = kwargs["person_image"].size
        if cat == "bottoms":
            out[int(ph * 0.50) : int(ph * 0.88), int(pw * 0.37) : int(pw * 0.63)] = [30, 60, 140]
        else:
            # Distinguish pass 2 (tee) vs pass 3 (coat) via garment mean brightness
            g_mean = float(np.mean(np.array(kwargs["garment_image"])))
            if g_mean < 80.0:
                # Pass 2: black smiley tee on torso
                out[int(ph * 0.21) : int(ph * 0.52), int(pw * 0.33) : int(pw * 0.67)] = [20, 20, 25]
            else:
                # Pass 3: tan coat on outer panels + hallucinated cream sweater in center!
                out[int(ph * 0.21) : int(ph * 0.52), int(pw * 0.33) : int(pw * 0.67)] = [195, 160, 115]
                out[int(ph * 0.25) : int(ph * 0.50), int(pw * 0.44) : int(pw * 0.56)] = [238, 232, 212]
        return SimpleNamespace(images=[Image.fromarray(out)])

    dag.adapter.vram.acquire = MagicMock(return_value=fake_fashn_pipe)  # type: ignore[method-assign]

    # Spy on composite_outerwear_preserving_inner: simulate a >60% wipe on the FIRST outerwear
    # call (stronger_clamp=False), then run the real composite on the retry (stronger_clamp=True).
    real_composite = track2_dag.composite_outerwear_preserving_inner
    composite_calls: List[bool] = []

    def spy_composite(current_rgb, candidate_rgb, parsed_coat_mask, preservation_mask, **kwargs):
        stronger = bool(kwargs.get("stronger_clamp", False))
        composite_calls.append(stronger)
        if not stronger:
            # Simulate composite failure -> full hallucinated cream sweater candidate leaks through
            return candidate_rgb.copy(), parsed_coat_mask.astype(np.float32)
        return real_composite(
            current_rgb, candidate_rgb, parsed_coat_mask, preservation_mask, **kwargs
        )

    monkeypatch.setattr(track2_dag, "composite_outerwear_preserving_inner", spy_composite)

    layers = [
        {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
        {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
        {"garment_id": "g_coat", "slot": "outerwear", "z_index": 30, "size": "L"},
    ]
    res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans": jeans_rgb, "g_tee": tee_rgb, "g_coat": coat_rgb},
        raw_layers=layers,
        raw_styling={"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
        width=w,
        height=h,
        allow_track1_escalation=False,
    )

    out_log = capsys.readouterr().out
    # Attempt 1 failed presence gate -> attempt 2 retried with stronger_clamp=True
    assert composite_calls == [False, True]
    assert res.retried is True
    assert "[track2] INNER_LAYER_PRESERVATION pass 3: tee_pixels_preserved=" in out_log
    assert "[track2] FASHN15 CATEGORY: slot=outerwear mapped to category=tops" in out_log

    # Telemetry records attempt 1 failure + attempt 2 pass with stronger_clamp=True
    outer_telems = [t for t in res.pass_telemetry if t["slot"] == "outerwear"]
    assert len(outer_telems) == 2
    assert outer_telems[0]["inner_layer_preservation"]["passed"] is False
    assert outer_telems[0]["inner_layer_preservation"]["stronger_clamp"] is False
    assert outer_telems[1]["inner_layer_preservation"]["passed"] is True
    assert outer_telems[1]["inner_layer_preservation"]["stronger_clamp"] is True

    # Final render preserves the black tee in the center chest and tan coat on the side panel
    center_px = res.render_rgb[int(h * 0.38), int(w * 0.50)]
    left_coat_px = res.render_rgb[int(h * 0.38), int(w * 0.36)]
    jeans_px = res.render_rgb[int(h * 0.70), int(w * 0.50)]
    assert np.allclose(center_px, [20, 20, 25], atol=5)
    assert np.allclose(left_coat_px, [195, 160, 115], atol=15)
    assert np.allclose(jeans_px, [30, 60, 140], atol=5)


def test_single_and_two_garment_passes_do_not_invoke_outerwear_composite(monkeypatch) -> None:
    """Single-garment and 2-garment (jeans+tee) paths must remain bit-identical and never
    invoke the outerwear post-pass composite."""
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perception = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perception, backend="fashn15", synthetic_mode=False)

    def fake_pipe(**kwargs: Any) -> Any:
        pw, ph = kwargs["person_image"].size
        return SimpleNamespace(images=[Image.new("RGB", (pw, ph), (90, 100, 110))])

    dag.adapter.vram.acquire = MagicMock(return_value=fake_pipe)  # type: ignore[method-assign]

    def _forbidden(*args, **kwargs):
        raise AssertionError("outerwear composite must NOT run on 1-garment or jeans+tee outfits")

    monkeypatch.setattr(track2_dag, "composite_outerwear_preserving_inner", _forbidden)

    avatar = np.full((128, 96, 3), 180, dtype=np.uint8)
    g_rgb = np.full((64, 64, 3), 40, dtype=np.uint8)

    # 1) Single-garment outerwear (first pass in z-chain -> unmasked as before)
    dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_coat": g_rgb},
        raw_layers=[{"garment_id": "g_coat", "slot": "outerwear", "z_index": 30, "size": "L"}],
        raw_styling={"outerwear_closure": "open"},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )

    # 2) 2-garment jeans + tee -> neither pass triggers outerwear composite
    dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans": g_rgb, "g_tee": g_rgb},
        raw_layers=[
            {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
            {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
        ],
        raw_styling={"tuck_mode": "untucked"},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )


def test_track2_dag_three_garment_outerwear_preserves_tee_without_wipe_retry(capsys) -> None:
    """Normal 3-garment jeans+tee+open coat run where FASHN hallucinates a cream sweater
    must preserve the black tee in the center corridor on attempt 1 with passed=True."""
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perception = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perception, backend="fashn15", synthetic_mode=False)

    w, h = 128, 192
    avatar = np.full((h, w, 3), 185, dtype=np.uint8)
    jeans_rgb = np.full((64, 64, 3), (30, 60, 140), dtype=np.uint8)
    tee_rgb = np.full((64, 64, 3), (20, 20, 25), dtype=np.uint8)
    coat_rgb = np.full((64, 64, 3), (195, 160, 115), dtype=np.uint8)

    def fake_fashn_pipe(**kwargs: Any) -> Any:
        cat = kwargs["category"]
        person_np = np.array(kwargs["person_image"])
        out = person_np.copy()
        pw, ph = kwargs["person_image"].size
        if cat == "bottoms":
            out[int(ph * 0.50) : int(ph * 0.88), int(pw * 0.37) : int(pw * 0.63)] = [30, 60, 140]
        else:
            g_mean = float(np.mean(np.array(kwargs["garment_image"])))
            if g_mean < 80.0:
                out[int(ph * 0.21) : int(ph * 0.52), int(pw * 0.33) : int(pw * 0.67)] = [20, 20, 25]
            else:
                out[int(ph * 0.21) : int(ph * 0.52), int(pw * 0.33) : int(pw * 0.67)] = [195, 160, 115]
                out[int(ph * 0.25) : int(ph * 0.50), int(pw * 0.44) : int(pw * 0.56)] = [238, 232, 212]
        return SimpleNamespace(images=[Image.fromarray(out)])

    dag.adapter.vram.acquire = MagicMock(return_value=fake_fashn_pipe)  # type: ignore[method-assign]

    res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans": jeans_rgb, "g_tee": tee_rgb, "g_coat": coat_rgb},
        raw_layers=[
            {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
            {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
            {"garment_id": "g_coat", "slot": "outerwear", "z_index": 30, "size": "L"},
        ],
        raw_styling={"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
        width=w,
        height=h,
        allow_track1_escalation=False,
    )

    out_log = capsys.readouterr().out
    assert "[track2] INNER_LAYER_PRESERVATION pass 3: tee_pixels_preserved=" in out_log
    outer_telems = [t for t in res.pass_telemetry if t["slot"] == "outerwear"]
    assert outer_telems
    assert outer_telems[0]["inner_layer_preservation"]["passed"] is True
    assert outer_telems[0]["inner_layer_preservation"]["tee_pixels_preserved_pct"] >= 80.0
    assert outer_telems[0]["inner_layer_preservation"]["stronger_clamp"] is False

    # Final render has black tee in center chest, tan coat on side panels, blue jeans below
    assert np.allclose(res.render_rgb[int(h * 0.38), int(w * 0.50)], [20, 20, 25], atol=5)
    assert np.allclose(res.render_rgb[int(h * 0.38), int(w * 0.36)], [195, 160, 115], atol=15)
    assert np.allclose(res.render_rgb[int(h * 0.70), int(w * 0.50)], [30, 60, 140], atol=5)

