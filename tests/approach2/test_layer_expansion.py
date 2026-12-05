"""Unit tests for Outfit Layer Expansion Spec (P1–P4 + ONE_PIECE composition).

Covers:
  - P1: shoes slot (z=5), runtime fashn_vton footwear category inspection & Track-1 Qwen fallback
  - P2: legwear (z=12) & base_layer (z=15) Track-1 Qwen routing + per-slot fit/prompt clauses
  - P3: skirt bottom subtype category hint in drape prompts & retry amendments (pants/shorts unchanged)
  - P4: single combined Qwen accessories post-pass hook (not individual layers)
  - ONE_PIECE composition: dress + tights + shoes + coat allowed in z-order (non-exclusive)
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Literal
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from approach2_engine.cache_key import compute_outfit_cache_key
from approach2_engine.fit_engine import compute_layer_loft_cm, evaluate_stacked_fit
from approach2_engine.models import OutfitCreateRequest
from approach2_worker.inter_pass_qa import IP4Result, IP5Result, VerticalProportions
from approach2_worker.metric_fit_guide import (
    build_accessories_post_pass_prompt,
    build_mask_for_pass,
    build_spatial_drape_prompt,
    derive_keyed_fit_deltas,
    landmarks_from_keypoints,
)
from approach2_worker.perception import PerceptionSuite
from approach2_worker.track1_synth import Track1QwenEngine, Track1SynthesisResult, build_retry_amendment
from approach2_worker.track2_dag import (
    SinglePassVTONAdapter,
    Track2OcclusionDAG,
    inspect_fashn_supported_categories,
    resolve_fashn_footwear_category,
)
from approach2_worker.vram_manager import VRAMResidencyManager
from approach2_worker.zindex_compiler import DEFAULT_SLOT_Z, StylingFlags, compile_outfit_plan


def _sample_keypoints(w: int = 384, h: int = 512) -> Dict[str, tuple[float, float]]:
    return {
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


def _make_avatar(h: int = 128, w: int = 96) -> np.ndarray:
    img = np.full((h, w, 3), (215, 215, 220), dtype=np.uint8)
    img[16:116, 26:70] = (155, 145, 140)
    return img


def _make_garment(color: tuple[int, int, int], h: int = 64, w: int = 64) -> np.ndarray:
    return np.full((h, w, 3), color, dtype=np.uint8)


# ---------------------------------------------------------------------------
# P1: Shoes slot & runtime fashn_vton footwear category inspection
# ---------------------------------------------------------------------------


def test_p1_fashn_runtime_check_falls_back_to_qwen_when_footwear_unsupported() -> None:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    fashn_calls: List[Dict[str, Any]] = []

    class PipeWithoutFootwear:
        def __call__(
            self,
            *,
            person_image: Image.Image,
            garment_image: Image.Image,
            category: Literal["tops", "bottoms", "one-pieces"],
            **kwargs: Any,
        ) -> Any:
            fashn_calls.append({"category": category, **kwargs})
            return SimpleNamespace(images=[Image.new("RGB", person_image.size, (100, 100, 100))])

    pipe = PipeWithoutFootwear()
    assert inspect_fashn_supported_categories(pipe) == {"tops", "bottoms", "one-pieces"}
    assert resolve_fashn_footwear_category(pipe) is None

    vram.acquire = MagicMock(return_value=pipe)  # type: ignore[method-assign]
    qwen_fallback = MagicMock(spec=Track1QwenEngine)
    qwen_fallback.render_outfit.return_value = Track1SynthesisResult(
        render_rgb=np.full((64, 64, 3), (40, 80, 120), dtype=np.uint8),
        engine_used="track1_qwen",
        stages_run=1,
        prompt_used="shoes prompt",
        inter_pass_qa={"passed": True},
        pixel_lock_stats={},
        latency_sec=0.1,
    )

    adapter = SinglePassVTONAdapter(
        "fashn15", vram, synthetic_mode=False, track1_fallback=qwen_fallback
    )
    person = np.full((64, 64, 3), 200, dtype=np.uint8)
    shoe_img = np.full((64, 64, 3), 30, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.float32)

    out = adapter.infer_single_pass(person, shoe_img, mask, "shoes", seed=43)

    assert fashn_calls == []
    assert qwen_fallback.render_outfit.call_count == 1
    assert adapter.last_pass_backend == "track1_qwen"
    assert tuple(out[0, 0].tolist()) == (40, 80, 120)


def test_p1_fashn_runtime_check_uses_footwear_when_supported_by_package() -> None:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    fashn_calls: List[Dict[str, Any]] = []

    class PipeWithFootwear:
        SUPPORTED_CATEGORIES = ("tops", "bottoms", "one-pieces", "footwear")

        def __call__(
            self,
            *,
            person_image: Image.Image,
            garment_image: Image.Image,
            category: Literal["tops", "bottoms", "one-pieces", "footwear"],
            **kwargs: Any,
        ) -> Any:
            fashn_calls.append({"category": category, **kwargs})
            return SimpleNamespace(images=[Image.new("RGB", person_image.size, (70, 90, 110))])

    pipe = PipeWithFootwear()
    assert resolve_fashn_footwear_category(pipe) == "footwear"

    vram.acquire = MagicMock(return_value=pipe)  # type: ignore[method-assign]
    qwen_fallback = MagicMock(spec=Track1QwenEngine)
    adapter = SinglePassVTONAdapter(
        "fashn15", vram, synthetic_mode=False, track1_fallback=qwen_fallback
    )

    person = np.full((64, 64, 3), 200, dtype=np.uint8)
    shoe_img = np.full((64, 64, 3), 30, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.float32)

    out = adapter.infer_single_pass(person, shoe_img, mask, "shoes", seed=43)

    assert len(fashn_calls) == 1
    assert fashn_calls[0]["category"] == "footwear"
    assert qwen_fallback.render_outfit.call_count == 0
    assert adapter.last_pass_backend == "fashn15"
    assert tuple(out[0, 0].tolist()) == (70, 90, 110)


def test_p1_fashn_footwear_runtime_exception_falls_back_cleanly_to_qwen() -> None:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)

    class RejectingFootwearPipe:
        SUPPORTED_CATEGORIES = ("tops", "bottoms", "one-pieces", "footwear")

        def __call__(self, **kwargs: Any) -> Any:
            raise ValueError("footwear checkpoint missing")

    vram.acquire = MagicMock(return_value=RejectingFootwearPipe())  # type: ignore[method-assign]
    qwen_fallback = MagicMock(spec=Track1QwenEngine)
    qwen_fallback.render_outfit.return_value = Track1SynthesisResult(
        render_rgb=np.full((64, 64, 3), (55, 65, 75), dtype=np.uint8),
        engine_used="track1_qwen",
        stages_run=1,
        prompt_used="shoes fallback",
        inter_pass_qa={"passed": True},
        pixel_lock_stats={},
        latency_sec=0.1,
    )
    adapter = SinglePassVTONAdapter(
        "fashn15", vram, synthetic_mode=False, track1_fallback=qwen_fallback
    )
    out = adapter.infer_single_pass(
        np.full((64, 64, 3), 200, dtype=np.uint8),
        np.full((64, 64, 3), 30, dtype=np.uint8),
        np.ones((64, 64), dtype=np.float32),
        "shoes",
    )
    assert qwen_fallback.render_outfit.call_count == 1
    assert adapter.last_pass_backend == "track1_qwen"
    assert tuple(out[0, 0].tolist()) == (55, 65, 75)


# ---------------------------------------------------------------------------
# P2: Legwear (z=12) and Base Layer (z=15) Qwen routing & prompt clauses
# ---------------------------------------------------------------------------


def test_p2_legwear_and_base_layer_route_directly_to_qwen_never_fashn() -> None:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    fashn_pipe = MagicMock(side_effect=AssertionError("FASHN must NOT run for legwear/base_layer"))
    vram.acquire = MagicMock(return_value=fashn_pipe)  # type: ignore[method-assign]

    qwen_fallback = MagicMock(spec=Track1QwenEngine)
    qwen_fallback.render_outfit.return_value = Track1SynthesisResult(
        render_rgb=np.full((64, 64, 3), (88, 77, 66), dtype=np.uint8),
        engine_used="track1_qwen",
        stages_run=1,
        prompt_used="ok",
        inter_pass_qa={"passed": True},
        pixel_lock_stats={},
        latency_sec=0.1,
    )

    adapter = SinglePassVTONAdapter(
        "fashn15", vram, synthetic_mode=False, track1_fallback=qwen_fallback
    )
    person = np.full((64, 64, 3), 200, dtype=np.uint8)
    garm = np.full((64, 64, 3), 40, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.float32)

    for slot in ("legwear", "base_layer"):
        out = adapter.infer_single_pass(person, garm, mask, slot, seed=42)
        assert adapter.last_pass_backend == "track1_qwen"
        assert tuple(out[0, 0].tolist()) == (88, 77, 66)

    assert qwen_fallback.render_outfit.call_count == 2
    vram.acquire.assert_not_called()


def test_p2_prompts_and_masks_for_shoes_legwear_and_base_layer() -> None:
    kps = _sample_keypoints()
    lm = landmarks_from_keypoints(kps, width=384, height=512, px_per_cm=2.4)
    layers = [
        {"garment_id": "g_shoes", "slot": "shoes", "z_index": 5, "size": "9.5"},
        {"garment_id": "g_tights", "slot": "legwear", "z_index": 12, "size": "M/L"},
        {"garment_id": "g_slip", "slot": "base_layer", "z_index": 15, "size": "S"},
    ]
    plan = compile_outfit_plan("p2_stack", layers, {})
    assert [p.slot for p in plan.passes] == ["shoes", "legwear", "base_layer"]
    assert [p.mask_strategy for p in plan.passes] == [
        "footwear_region",
        "legwear_skintight",
        "base_layer_fitted",
    ]
    for cp in plan.passes:
        mask = build_mask_for_pass(cp, lm)
        assert mask.edit_mask.shape == (512, 384)
        assert float(mask.edit_mask.max()) > 0.8

    deltas = derive_keyed_fit_deltas(layers, kps, 384, 512, 2.4)
    prompt = build_spatial_drape_prompt(layers, StylingFlags(), deltas).lower()
    assert "floor plane" in prompt
    assert "feet pose" in prompt
    assert "skin-tight" in prompt
    assert "no fabric drape" in prompt or "zero fabric drape" in prompt
    assert "sheer tops" in prompt
    assert "neckline" in prompt

    # Fit engine: shoes & legwear add 0 torso loft; base_layer adds minimal loft (0.3cm)
    assert compute_layer_loft_cm("shoes") == (0.0, 0.0)
    assert compute_layer_loft_cm("legwear", "tights") == (0.0, 0.0)
    assert compute_layer_loft_cm("base_layer", "slip") == (0.3, 0.0)


# ---------------------------------------------------------------------------
# P3: Skirt bottom subtype in drape prompts (pants/shorts unchanged)
# ---------------------------------------------------------------------------


def test_p3_skirt_category_uses_skirt_hem_phrasing_and_leaves_pants_unchanged() -> None:
    kps = _sample_keypoints()
    styling = StylingFlags()

    skirt_layers = [
        {"garment_id": "g_skirt", "slot": "bottom", "z_index": 10, "size": "S", "category": "midi_skirt"},
        {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "S"},
    ]
    skirt_deltas = derive_keyed_fit_deltas(skirt_layers, kps, 384, 512, 2.4)
    skirt_prompt = build_spatial_drape_prompt(skirt_layers, styling, skirt_deltas).lower()
    skirt_fallback = build_spatial_drape_prompt(skirt_layers, styling, []).lower()

    assert "midi skirt" in skirt_prompt
    assert "skirt hem" in skirt_prompt
    assert "single-break" not in skirt_prompt
    assert "jeans" not in skirt_prompt
    assert "thigh bagging" not in skirt_prompt
    assert "skirt hem" in skirt_fallback
    assert "jeans" not in skirt_fallback

    # Retry amendment also avoids jeans phrasing for skirt bottom
    vp = VerticalProportions(800, 80, 190, 230, 470, 110, 13.75, 40, 5.0, 18.75, 48.75)
    ip4_ok = IP4Result(vp, vp, 0, 0, 0, 0, 0, True, "")
    ip5_fail_hem = IP5Result(480, 480, 0, True, 490, 490, 0, True, 250, 280, 250, 290, True, 700, 840, 140, False, False, "hem")
    skirt_retry = build_retry_amendment(skirt_layers, ip4_ok, ip5_fail_hem).lower()
    assert "skirt hem" in skirt_retry
    assert "jeans" not in skirt_retry

    # Pants / shorts remain unchanged
    jeans_layers = [
        {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30", "category": "jeans"},
    ]
    jeans_deltas = derive_keyed_fit_deltas(jeans_layers, kps, 384, 512, 2.4)
    jeans_prompt = build_spatial_drape_prompt(jeans_layers, styling, jeans_deltas).lower()
    assert "jeans" in jeans_prompt
    assert "single-break" in jeans_prompt
    assert "skirt" not in jeans_prompt

    shorts_layers = [
        {"garment_id": "g_shorts", "slot": "bottom", "z_index": 10, "size": "M", "category": "shorts"},
    ]
    shorts_prompt = build_spatial_drape_prompt(shorts_layers, styling, []).lower()
    assert "jeans/bottom" in shorts_prompt
    assert "skirt" not in shorts_prompt


# ---------------------------------------------------------------------------
# P4: Accessories single combined Qwen post-pass hook
# ---------------------------------------------------------------------------


def test_p4_accessories_run_in_one_combined_post_pass_not_individual_layers() -> None:
    clothing_layers = [
        {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
        {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
    ]
    accessories = [
        {"garment_id": "acc_scarf", "slot": "accessories", "category": "scarf"},
        {"garment_id": "acc_belt", "slot": "accessories", "category": "belt"},
        {"garment_id": "acc_bag", "slot": "accessories", "category": "bag"},
    ]

    # Works whether accessories arrive inside raw_layers or via raw_accessories
    plan_inline = compile_outfit_plan("out_acc_1", clothing_layers + accessories, {})
    plan_sep = compile_outfit_plan("out_acc_2", clothing_layers, {}, raw_accessories=accessories)

    for plan in (plan_inline, plan_sep):
        assert [p.slot for p in plan.passes] == ["bottom", "inner_top"]
        assert all(p.slot != "accessories" for p in plan.passes)
        assert plan.accessories_post_pass is not None
        assert plan.accessories_post_pass.garment_ids == ["acc_scarf", "acc_belt", "acc_bag"]
        summary = plan.to_summary_dict()
        assert summary["accessories_post_pass"]["pass_count"] == 1
        assert summary["accessories_post_pass"]["item_count"] == 3

    # Prompt covers all 3 accessories in a single non-destructive edit prompt
    acc_prompt = build_accessories_post_pass_prompt(accessories).lower()
    assert "scarf" in acc_prompt and "belt" in acc_prompt and "bag" in acc_prompt
    assert "non-destructively" in acc_prompt

    # DAG runs ONE Qwen post-pass on the final compiled render for all 3 accessories
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)

    orig_post_pass = dag.track1_fallback.apply_accessories_post_pass
    post_pass_calls: List[List[str]] = []

    def spy_post_pass(compiled_rgb, acc_imgs, acc_items, **kwargs):
        post_pass_calls.append([str(i.get("garment_id")) for i in acc_items])
        return orig_post_pass(compiled_rgb, acc_imgs, acc_items, **kwargs)

    dag.track1_fallback.apply_accessories_post_pass = spy_post_pass  # type: ignore[method-assign]

    res = dag.render_outfit(
        avatar_rgb=_make_avatar(),
        garment_images_by_id={
            "g_jeans": _make_garment((30, 50, 120)),
            "g_tee": _make_garment((230, 230, 230)),
            "acc_scarf": _make_garment((180, 40, 40)),
            "acc_belt": _make_garment((90, 60, 30)),
            "acc_bag": _make_garment((40, 40, 45)),
        },
        raw_layers=clothing_layers,
        raw_accessories=accessories,
        raw_styling={},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )

    assert len(post_pass_calls) == 1
    assert post_pass_calls[0] == ["acc_scarf", "acc_belt", "acc_bag"]
    assert res.accessories_post_pass is not None
    assert res.accessories_post_pass["ran"] is True
    assert res.accessories_post_pass["pass_count"] == 1
    assert res.accessories_post_pass["item_count"] == 3
    acc_telem = [t for t in res.pass_telemetry if t.get("pass_type") == "accessories_post_pass"]
    assert len(acc_telem) == 1

    # Engine pydantic model accepts accessories on OutfitCreateRequest
    req = OutfitCreateRequest.model_validate(
        {
            "avatar_id": "av_u1_mode3a",
            "layers": clothing_layers,
            "accessories": accessories,
        }
    )
    assert len(req.accessories) == 3

    # Existing outfits without accessories keep identical cache key and skip post-pass
    plan_no_acc = compile_outfit_plan("out_plain", clothing_layers, {})
    assert plan_no_acc.accessories_post_pass is None
    ck_a = compute_outfit_cache_key("av_u1_mode3a", clothing_layers, {})
    ck_b = compute_outfit_cache_key("av_u1_mode3a", list(reversed(clothing_layers)), {})
    assert ck_a == ck_b


# ---------------------------------------------------------------------------
# ONE_PIECE composition: dress + tights + shoes + coat (non-exclusive)
# ---------------------------------------------------------------------------


def test_one_piece_composes_with_shoes_legwear_base_layer_and_outerwear() -> None:
    assert DEFAULT_SLOT_Z["shoes"] == 5
    assert DEFAULT_SLOT_Z["bottom"] == 10
    assert DEFAULT_SLOT_Z["legwear"] == 12
    assert DEFAULT_SLOT_Z["base_layer"] == 15
    assert DEFAULT_SLOT_Z["one_piece"] == 20
    assert DEFAULT_SLOT_Z["inner_top"] == 20
    assert DEFAULT_SLOT_Z["mid_layer"] == 25
    assert DEFAULT_SLOT_Z["outerwear"] == 30

    dress_stack = [
        {"garment_id": "g_coat", "slot": "outerwear", "z_index": 30, "size": "M"},
        {"garment_id": "g_dress", "slot": "one_piece", "z_index": 20, "size": "S"},
        {"garment_id": "g_slip", "slot": "base_layer", "z_index": 15, "size": "S"},
        {"garment_id": "g_tights", "slot": "legwear", "z_index": 12, "size": "M/L"},
        {"garment_id": "g_heels", "slot": "shoes", "z_index": 5, "size": "9.5"},
    ]
    plan = compile_outfit_plan("out_dress_full", dress_stack, {"outerwear_closure": "open"})
    assert [p.slot for p in plan.passes] == [
        "shoes",
        "legwear",
        "base_layer",
        "one_piece",
        "outerwear",
    ]

    # Stacked fit evaluation handles the full dress stack cleanly without crashing
    fit = evaluate_stacked_fit("out_dress_full", {"chest_cm": 90.0, "waist_cm": 70.0}, dress_stack)
    assert len(fit["layers"]) == 5

    # End-to-end synthetic DAG run with dress + tights + shoes + coat succeeds
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)
    res = dag.render_outfit(
        avatar_rgb=_make_avatar(),
        garment_images_by_id={
            "g_heels": _make_garment((25, 25, 30)),
            "g_tights": _make_garment((40, 40, 45)),
            "g_slip": _make_garment((230, 220, 215)),
            "g_dress": _make_garment((140, 30, 50)),
            "g_coat": _make_garment((190, 165, 130)),
        },
        raw_layers=dress_stack,
        raw_styling={"outerwear_closure": "open"},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    assert res.render_rgb.shape == (128, 96, 3)
    slots_run = [t["slot"] for t in res.pass_telemetry]
    assert "shoes" in slots_run and "legwear" in slots_run and "one_piece" in slots_run and "outerwear" in slots_run
