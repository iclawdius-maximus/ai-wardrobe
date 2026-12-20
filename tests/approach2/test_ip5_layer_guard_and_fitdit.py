"""Regression tests for IP-5 layer gating, fit_deltas phantom guards, and FitDiT hardening.

Covers incident:
  J render 2026-12-20 job 4078d605 (shoes-only outfit out_j1220_jim_jeans_tibs on
  av_subj_j1220_mode3a burned retries on phantom jacket/sleeve IP-5 checks, plus
  FitDiT AttributeError when diffusers lacks StableDiffusion3TryOnPipeline).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from approach2_worker.config import WORKER_BUNDLE_VERSION, WorkerConfig
from approach2_worker.inter_pass_qa import evaluate_ip5_garment_fit
from approach2_worker.metric_fit_guide import (
    build_spatial_drape_prompt,
    derive_keyed_fit_deltas,
    filter_fit_deltas_for_layers,
)
from approach2_worker.perception import PerceptionBundle, PerceptionSuite
from approach2_worker.track1_synth import Track1QwenEngine
from approach2_worker.track2_dag import (
    ENGINE_FITDIT_UNSUPPORTED,
    EngineFitDiTUnsupportedError,
    SinglePassVTONAdapter,
    Track2OcclusionDAG,
)
from approach2_worker.vram_manager import VRAMResidencyManager
from approach2_worker.worker import Approach2Worker, format_job_exception_patch
from approach2_worker.zindex_compiler import StylingFlags


def _make_ref_and_cand_perception(
    *,
    h: int = 1024,
    w: int = 768,
    upper_rows: Tuple[int, int] = (250, 420),
    arm_rows: Tuple[int, int] = (250, 360),
    chest_half_w: int = 220,
    lower_rows: Tuple[int, int] = (500, 740),
) -> Tuple[PerceptionBundle, PerceptionBundle, np.ndarray]:
    """Construct synthetic ref/cand PerceptionBundles with controllable garment geometry.

    Default geometry intentionally violates all 4 IP-5 checks:
      - hip_y=520 -> target_hem_y ~ 508, while upper_rows ends at 420 (err ~ 88px > 20.5px)
      - wrist_y=500, while arm_rows ends at 360 (err ~ 140px > 30.7px)
      - ref body width ~ 200px (max ~ 232px), while chest_half_w*2 = 440px (width excess)
      - ankle_y=860, while lower_rows ends at 740 (err ~ 120px > 35.8px)
    """
    fg = np.zeros((h, w), dtype=np.float32)
    fg[120:920, 240:528] = 1.0  # 288px wide body+arms silhouette, bh=800

    kps: Dict[str, Tuple[float, float]] = {
        "left_shoulder": (320.0, 270.0),
        "right_shoulder": (448.0, 270.0),
        "left_hip": (336.0, 520.0),
        "right_hip": (432.0, 520.0),
        "left_wrist": (260.0, 500.0),
        "right_wrist": (508.0, 500.0),
        "left_ankle": (346.0, 860.0),
        "right_ankle": (422.0, 860.0),
    }

    parsing = np.zeros((h, w), dtype=np.uint8)
    garm = np.zeros((h, w), dtype=np.float32)

    cx = w // 2
    u0, u1 = upper_rows
    a0, a1 = arm_rows
    l0, l1 = lower_rows

    # Upper torso + wide chest
    parsing[u0:u1, max(0, cx - chest_half_w) : min(w, cx + chest_half_w)] = 4  # SEGFORMER_UPPER_CLOTHES
    garm[u0:u1, max(0, cx - chest_half_w) : min(w, cx + chest_half_w)] = 1.0
    # Outer arm sleeves (outside shoulder x [320, 448])
    parsing[a0:a1, 250:315] = 4
    parsing[a0:a1, 453:518] = 4
    garm[a0:a1, 250:315] = 1.0
    garm[a0:a1, 453:518] = 1.0
    # Pants / lower clothes
    parsing[l0:l1, 320:448] = 6  # SEGFORMER_PANTS
    garm[l0:l1, 320:448] = 1.0

    ref_perc = PerceptionBundle(
        foreground_matte=fg,
        parsing_map=np.zeros((h, w), dtype=np.uint8),
        keypoints=kps,
        face_embedding=np.ones(512, dtype=np.float32),
        identity_lock_mask=np.zeros((h, w), dtype=np.float32),
        garment_mask=np.zeros((h, w), dtype=np.float32),
        body_height_px=800.0,
        silhouette_widths_px={"chest_px": 200.0, "waist_px": 200.0},
    )
    cand_perc = PerceptionBundle(
        foreground_matte=fg,
        parsing_map=parsing,
        keypoints=kps,
        face_embedding=np.ones(512, dtype=np.float32),
        identity_lock_mask=np.zeros((h, w), dtype=np.float32),
        garment_mask=garm,
        body_height_px=800.0,
        silhouette_widths_px={"chest_px": 200.0, "waist_px": 200.0},
    )
    return ref_perc, cand_perc, garm


# ---------------------------------------------------------------------------
# Task 1: IP-5 layer-aware fit QA gating
# ---------------------------------------------------------------------------


def test_ip5_shoes_only_skips_all_upper_and_lower_checks_and_passes() -> None:
    ref_perc, cand_perc, garm = _make_ref_and_cand_perception()

    # Baseline sanity check: without layer scoping, all 4 checks fail on this geometry.
    unscoped = evaluate_ip5_garment_fit(ref_perc, cand_perc, 1024, clamped_garment_mask=garm)
    assert unscoped.passed is False
    assert unscoped.hem_ok is False
    assert unscoped.sleeve_ok is False
    assert unscoped.width_ok is False
    assert unscoped.pant_hem_ok is False

    # Shoes-only outfit: skips jacket_hem, sleeve_end, chest/waist width, and pant_hem -> passes.
    shoes_layers = [{"garment_id": "g_boots", "slot": "shoes", "z_index": 5, "size": "10"}]
    res = evaluate_ip5_garment_fit(
        ref_perc,
        cand_perc,
        1024,
        clamped_garment_mask=garm,
        layers=shoes_layers,
    )
    assert res.passed is True
    assert res.upper_checked is False
    assert res.lower_checked is False
    assert res.hem_ok is True
    assert res.sleeve_ok is True
    assert res.width_ok is True
    assert res.pant_hem_ok is True
    assert res.hem_err_px == 0.0
    assert res.sleeve_err_px == 0.0
    assert res.pant_hem_err_px == 0.0
    assert res.reason == ""


@pytest.mark.parametrize("lower_slot", ["bottom", "legwear"])
def test_ip5_lower_only_outfit_skips_upper_checks_and_evaluates_pant_hem(lower_slot: str) -> None:
    # Bad upper geometry + bad pant hem -> fails ONLY on pant_hem
    ref_bad, cand_bad, garm_bad = _make_ref_and_cand_perception(lower_rows=(500, 740))
    res_fail = evaluate_ip5_garment_fit(
        ref_bad,
        cand_bad,
        1024,
        clamped_garment_mask=garm_bad,
        layers=[{"garment_id": "g_bot", "slot": lower_slot, "z_index": 10}],
    )
    assert res_fail.upper_checked is False
    assert res_fail.lower_checked is True
    assert res_fail.hem_ok is True
    assert res_fail.sleeve_ok is True
    assert res_fail.width_ok is True
    assert res_fail.pant_hem_ok is False
    assert res_fail.passed is False
    assert "pant hem" in res_fail.reason
    assert "jacket hem" not in res_fail.reason
    assert "sleeve" not in res_fail.reason

    # Same bad upper geometry + good pant hem (near ankle_y=860) -> passes!
    ref_ok, cand_ok, garm_ok = _make_ref_and_cand_perception(lower_rows=(500, 865))
    res_pass = evaluate_ip5_garment_fit(
        ref_ok,
        cand_ok,
        1024,
        clamped_garment_mask=garm_ok,
        layers=[{"garment_id": "g_bot", "slot": lower_slot, "z_index": 10}],
    )
    assert res_pass.upper_checked is False
    assert res_pass.lower_checked is True
    assert res_pass.pant_hem_ok is True
    assert res_pass.passed is True


@pytest.mark.parametrize("upper_slot", ["inner_top", "mid_layer", "outerwear", "one_piece"])
def test_ip5_upper_only_outfit_evaluates_upper_and_skips_pant_hem(upper_slot: str) -> None:
    # Bad upper + bad lower -> fails on upper checks, skips pant_hem
    ref_bad, cand_bad, garm_bad = _make_ref_and_cand_perception(lower_rows=(500, 700))
    res_fail = evaluate_ip5_garment_fit(
        ref_bad,
        cand_bad,
        1024,
        clamped_garment_mask=garm_bad,
        layers=[{"garment_id": "g_top", "slot": upper_slot, "z_index": 20}],
    )
    assert res_fail.upper_checked is True
    assert res_fail.lower_checked is False
    assert res_fail.hem_ok is False
    assert res_fail.sleeve_ok is False
    assert res_fail.width_ok is False
    assert res_fail.pant_hem_ok is True
    assert res_fail.pant_hem_err_px == 0.0
    assert res_fail.passed is False
    assert "pant hem" not in res_fail.reason

    # Good upper (hem ~ 508, sleeves ~ 500, width ~ 180px <= 232px) + bad lower -> passes!
    ref_ok, cand_ok, garm_ok = _make_ref_and_cand_perception(
        upper_rows=(270, 516),
        arm_rows=(270, 505),
        chest_half_w=90,
        lower_rows=(500, 700),
    )
    res_pass = evaluate_ip5_garment_fit(
        ref_ok,
        cand_ok,
        1024,
        clamped_garment_mask=garm_ok,
        layers=[{"garment_id": "g_top", "slot": upper_slot, "z_index": 20}],
    )
    assert res_pass.upper_checked is True
    assert res_pass.lower_checked is False
    assert res_pass.hem_ok is True
    assert res_pass.sleeve_ok is True
    assert res_pass.width_ok is True
    assert res_pass.pant_hem_ok is True
    assert res_pass.passed is True


def test_track1_and_track2_call_sites_pass_layer_slots_to_ip5(monkeypatch) -> None:
    import approach2_worker.track1_synth as t1_mod
    import approach2_worker.track2_dag as t2_mod

    vram = VRAMResidencyManager()
    perc = PerceptionSuite(vram, synthetic_mode=True)

    avatar = np.full((256, 192, 3), 180, dtype=np.uint8)
    shoe_img = np.full((128, 128, 3), 60, dtype=np.uint8)
    jeans_img = np.full((128, 128, 3), 40, dtype=np.uint8)
    tee_img = np.full((128, 128, 3), 210, dtype=np.uint8)

    # 1) Track 1 shoes-only call site passes `layers` containing only shoes
    t1_calls: List[Dict[str, Any]] = []
    real_ip5 = evaluate_ip5_garment_fit

    def _spy_t1_ip5(*args, **kwargs):
        t1_calls.append(dict(kwargs))
        return real_ip5(*args, **kwargs)

    monkeypatch.setattr(t1_mod, "evaluate_ip5_garment_fit", _spy_t1_ip5)
    t1 = Track1QwenEngine(vram, perc, synthetic_mode=True)
    t1_res = t1.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_shoe": shoe_img},
        raw_layers=[{"garment_id": "g_shoe", "slot": "shoes", "z_index": 5, "size": "10"}],
        raw_styling={},
        width=192,
        height=256,
    )
    assert len(t1_calls) >= 1
    assert [l["slot"] for l in t1_calls[0]["layers"]] == ["shoes"]
    assert t1_res.inter_pass_qa["ip5_passed"] is True
    assert t1_res.inter_pass_qa["ip5_upper_checked"] is False
    assert t1_res.inter_pass_qa["ip5_lower_checked"] is False

    # 2) Track 2 shoes-only & 2-pass (bottom -> inner_top) call sites pass progressive active_slots
    t2_slots_seen: List[set] = []

    def _spy_t2_ip5(*args, **kwargs):
        t2_slots_seen.append(set(kwargs.get("active_slots") or ()))
        return real_ip5(*args, **kwargs)

    monkeypatch.setattr(t2_mod, "evaluate_ip5_garment_fit", _spy_t2_ip5)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)
    dag_shoes_res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_shoe": shoe_img},
        raw_layers=[{"garment_id": "g_shoe", "slot": "shoes", "z_index": 5, "size": "10"}],
        raw_styling={},
        width=192,
        height=256,
    )
    assert t2_slots_seen and all(s == {"shoes"} for s in t2_slots_seen)
    assert dag_shoes_res.inter_pass_qa["ip5_passed"] is True
    assert dag_shoes_res.inter_pass_qa["ip5_upper_checked"] is False
    assert dag_shoes_res.inter_pass_qa["ip5_lower_checked"] is False

    t2_slots_seen.clear()
    dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans": jeans_img, "g_tee": tee_img},
        raw_layers=[
            {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
            {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
        ],
        raw_styling={},
        width=192,
        height=256,
    )
    assert {"bottom"} in t2_slots_seen
    assert {"bottom", "inner_top"} in t2_slots_seen
    assert t2_slots_seen[0] == {"bottom"}


# ---------------------------------------------------------------------------
# Task 2: fit_deltas phantom-garment guards
# ---------------------------------------------------------------------------


def test_filter_fit_deltas_strips_phantom_slots_and_decontaminates_prompt() -> None:
    shoes_only = [{"garment_id": "g_shoe", "slot": "shoes", "z_index": 5, "size": "10"}]
    polluted_deltas = [
        {
            "garment_id": "g_jkt_phantom",
            "slot": "outerwear",
            "verdict": "Tailored",
            "primary_ease_cm": 8.0,
            "fit_directive": "cropped jacket hem at hip bone (~48%), sleeve cuffs at wrist bone (~44%)",
            "landmark_pcts": {"hip_pct": 48, "wrist_pct": 44, "waist_pct": 39, "ankle_pct": 88},
        },
        {
            "garment_id": "g_shoe",
            "slot": "outerwear",  # conflicting slot for the shoe garment_id
            "verdict": "Tailored",
            "fit_directive": "jacket hem at hip bone",
        },
        {
            "garment_id": "g_shoe",
            "slot": "shoes",
            "verdict": "Fitted",
            "primary_ease_cm": 0.0,
            "fit_directive": "footwear anchored firmly to the floor plane at ankle/feet (~88%)",
            "landmark_pcts": {"hip_pct": 48, "wrist_pct": 44, "waist_pct": 39, "ankle_pct": 88},
        },
    ]

    filtered = filter_fit_deltas_for_layers(polluted_deltas, shoes_only)
    assert len(filtered) == 1
    assert filtered[0]["garment_id"] == "g_shoe"
    assert filtered[0]["slot"] == "shoes"

    prompt = build_spatial_drape_prompt(shoes_only, StylingFlags(), polluted_deltas).lower()
    assert "jacket" not in prompt
    assert "cuff" not in prompt
    assert "wrist" not in prompt
    assert "jeans" not in prompt
    assert "floor plane" in prompt


def test_derive_keyed_fit_deltas_never_emits_upper_verdicts_for_shoes_or_accessories() -> None:
    kps = {
        "left_shoulder": (130.0, 120.0),
        "right_shoulder": (254.0, 120.0),
        "left_hip": (146.0, 260.0),
        "right_hip": (238.0, 260.0),
        "left_wrist": (104.0, 265.0),
        "right_wrist": (280.0, 265.0),
        "left_ankle": (158.0, 460.0),
        "right_ankle": (226.0, 460.0),
    }
    layers = [
        {"garment_id": "g_shoe", "slot": "shoes", "z_index": 5, "size": "10"},
        {"garment_id": "acc_bag", "slot": "accessories", "z_index": 40, "size": "OS"},
    ]
    deltas = derive_keyed_fit_deltas(layers, kps, 384, 512, 2.4)
    assert [d["slot"] for d in deltas] == ["shoes"]
    assert "jacket" not in deltas[0]["fit_directive"].lower()
    assert "sleeve" not in deltas[0]["fit_directive"].lower()
    assert deltas[0]["garment_measurements_cm"] == {}


# ---------------------------------------------------------------------------
# Task 3: FitDiT fallback guard & structured ENGINE_FITDIT_UNSUPPORTED error
# ---------------------------------------------------------------------------


def test_select_track2_backend_falls_back_from_fitdit_to_fashn15_when_diffusers_lacks_pipeline(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    worker = Approach2Worker(cfg, supa=None)

    # Case 1: diffusers installed WITHOUT StableDiffusion3TryOnPipeline -> bare track2_dag falls back to fashn15
    fake_diffusers_no_fitdit = types.ModuleType("diffusers")
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers_no_fitdit)

    chosen = worker._select_track2_backend("track2_dag")
    assert chosen == "fashn15"
    out = capsys.readouterr().out
    assert "StableDiffusion3TryOnPipeline" in out
    assert "fashn15" in out

    # Explicit vton_provider='fitdit' or engine='track2_dag_fitdit' still returns 'fitdit'
    # so _load_backend can surface the structured ENGINE_FITDIT_UNSUPPORTED error.
    assert worker._select_track2_backend("track2_dag", vton_provider="fitdit") == "fitdit"
    assert worker._select_track2_backend("track2_dag_fitdit") == "fitdit"
    assert worker._select_track2_backend("track2_dag_catvton") == "catvton"

    # Case 2: diffusers WITH StableDiffusion3TryOnPipeline -> bare track2_dag retains fitdit
    fake_diffusers_with_fitdit = types.ModuleType("diffusers")
    fake_diffusers_with_fitdit.StableDiffusion3TryOnPipeline = object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers_with_fitdit)
    assert worker._select_track2_backend("track2_dag") == "fitdit"


def test_fitdit_load_backend_raises_structured_engine_fitdit_unsupported_error(monkeypatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]

    class _BrokenDiffusionPipeline:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            raise AttributeError("module 'diffusers' has no attribute 'StableDiffusion3TryOnPipeline'")

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.DiffusionPipeline = _BrokenDiffusionPipeline  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    vram = VRAMResidencyManager()
    adapter = SinglePassVTONAdapter("fitdit", vram, synthetic_mode=False)

    with pytest.raises(EngineFitDiTUnsupportedError) as exc_info:
        adapter._load_backend()

    err = exc_info.value
    assert err.error_code == ENGINE_FITDIT_UNSUPPORTED
    assert ENGINE_FITDIT_UNSUPPORTED in str(err)
    assert "StableDiffusion3TryOnPipeline" in str(err)

    # Worker exception formatter surfaces ENGINE_FITDIT_UNSUPPORTED cleanly in Supabase patch
    patch = format_job_exception_patch(err)
    assert patch["status"] == "failed"
    assert patch["error"] == ENGINE_FITDIT_UNSUPPORTED
    assert patch["result"]["error_code"] == ENGINE_FITDIT_UNSUPPORTED


def test_worker_bundle_version_is_v62() -> None:
    assert WORKER_BUNDLE_VERSION == "v62"
