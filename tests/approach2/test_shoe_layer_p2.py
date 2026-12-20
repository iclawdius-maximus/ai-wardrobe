"""Unit tests for Shoe Layer Spec Phase P2 (docs/SHOE-LAYER-SPEC.md §4).

Covers:
  1. Track-1 shoes prompt clause + data-driven subtype hints (heels, boots w/ size shaft
     label, sneakers, sandals, flats) and shared ankle-break phrasing.
  2. Shoes QA gate (`evaluate_shoes_qa`) structured outcome codes (`QA_SHOES_MISSING`,
     `QA_SHOES_FLOOR_MISMATCH`) and `InterPassQAReport` integration.
  3. Retry-once semantics (`seed` -> `seed + 1`) and Track-1 Qwen fallback on persistent
     shoes QA failure in `Track2OcclusionDAG`, plus retry-once in `Track1QwenEngine`,
     and coherent `synthetic_mode` behavior.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest

from approach2_worker.config import (
    SHOES_QA_BOTTOM_BAND_FRACTION,
    SHOES_QA_FLOOR_TOLERANCE_FRACTION,
)
from approach2_worker.inter_pass_qa import (
    QA_SHOES_FLOOR_MISMATCH,
    QA_SHOES_MISSING,
    evaluate_inter_pass_gates,
    evaluate_ip1_identity_anatomy,
    evaluate_ip2_occlusion_preservation,
    evaluate_ip3_boundary_coherence,
    evaluate_shoes_qa,
)
from approach2_worker.metric_fit_guide import (
    build_inner_top_mask,
    build_spatial_drape_prompt,
    derive_keyed_fit_deltas,
    landmarks_from_keypoints,
)
from approach2_worker.perception import (
    SEGFORMER_FACE,
    SEGFORMER_LEFT_SHOE,
    SEGFORMER_PANTS,
    SEGFORMER_RIGHT_SHOE,
    SEGFORMER_UPPER_CLOTHES,
    PerceptionBundle,
    PerceptionSuite,
)
from approach2_worker.track1_synth import Track1QwenEngine, Track1SynthesisResult
from approach2_worker.track2_dag import Track2OcclusionDAG, compute_garment_pass_seed
from approach2_worker.vram_manager import VRAMResidencyManager
from approach2_worker.zindex_compiler import (
    ANKLE_BREAK_PHRASE,
    SHOE_SUBTYPE_PROMPT_HINTS,
    StylingFlags,
    build_shoes_prompt_clause,
    compile_outfit_plan,
    format_ankle_break_phrase,
    resolve_shoe_subtype,
)


def _sample_keypoints(w: int = 96, h: int = 200) -> Dict[str, Tuple[float, float]]:
    return {
        "nose": (w * 0.50, h * 0.14),
        "left_shoulder": (w * 0.36, h * 0.23),
        "right_shoulder": (w * 0.64, h * 0.23),
        "left_wrist": (w * 0.28, h * 0.51),
        "right_wrist": (w * 0.72, h * 0.51),
        "left_hip": (w * 0.40, h * 0.51),
        "right_hip": (w * 0.60, h * 0.51),
        "left_ankle": (w * 0.43, h * 0.88),
        "right_ankle": (w * 0.57, h * 0.88),
    }


def _make_perc(
    *,
    h: int = 200,
    w: int = 96,
    person_lowest_row: int = 190,
    shoe_rows: Optional[Tuple[int, int]] = (182, 190),
    shoe_classes: Tuple[int, ...] = (SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE),
    include_parsing: bool = True,
) -> PerceptionBundle:
    fg = np.zeros((h, w), dtype=np.float32)
    fg[16 : person_lowest_row + 1, 28:68] = 1.0

    parsing: Any = None
    if include_parsing:
        parsing = np.zeros((h, w), dtype=np.uint8)
        parsing[16:38, 40:56] = SEGFORMER_FACE
        parsing[42:104, 32:64] = SEGFORMER_UPPER_CLOTHES
        parsing[100:176, 36:60] = SEGFORMER_PANTS
        if shoe_rows is not None and shoe_classes:
            y0, y1 = shoe_rows
            if SEGFORMER_LEFT_SHOE in shoe_classes:
                parsing[y0 : y1 + 1, 34:46] = SEGFORMER_LEFT_SHOE
            if SEGFORMER_RIGHT_SHOE in shoe_classes:
                parsing[y0 : y1 + 1, 50:62] = SEGFORMER_RIGHT_SHOE

    id_mask = np.zeros((h, w), dtype=np.float32)
    id_mask[16:38, 40:56] = 1.0
    garm_mask = np.zeros((h, w), dtype=np.float32)
    garm_mask[42:176, 32:64] = 1.0

    emb = np.ones(512, dtype=np.float32)
    emb = emb / float(np.linalg.norm(emb))
    return PerceptionBundle(
        foreground_matte=fg,
        parsing_map=parsing,
        identity_lock_mask=id_mask,
        garment_mask=garm_mask,
        keypoints=_sample_keypoints(w=w, h=h),
        face_embedding=emb,
        body_height_px=float(person_lowest_row - 16),
        silhouette_widths_px={"shoulder_px": 30.0, "chest_px": 28.0, "waist_px": 24.0, "hip_px": 26.0},
    )


# ---------------------------------------------------------------------------
# 1. Track-1 shoes prompt clause & subtype mapping
# ---------------------------------------------------------------------------


def test_shoes_subtype_mapping_covers_canonical_subtypes_and_aliases() -> None:
    assert set(SHOE_SUBTYPE_PROMPT_HINTS.keys()) == {
        "heels",
        "boots",
        "sneakers",
        "sandals",
        "flats",
    }
    assert resolve_shoe_subtype("heels") == "heels"
    assert resolve_shoe_subtype("stiletto pumps") == "heels"
    assert resolve_shoe_subtype("Chelsea Boot") == "boots"
    assert resolve_shoe_subtype("running_shoes") == "sneakers"
    assert resolve_shoe_subtype("Strappy Sandals") == "sandals"
    assert resolve_shoe_subtype("ballet flat") == "flats"
    assert resolve_shoe_subtype("unknown_footwear_xyz") is None


def test_shoes_prompt_clause_base_and_subtype_fragments() -> None:
    base = build_shoes_prompt_clause()
    assert "floor plane" in base
    assert "ankle-to-ground contact line" in base
    assert "feet pose" in base
    assert "leg garment hems" in base
    assert ANKLE_BREAK_PHRASE in base
    assert "no floating or merged shoes" in base

    heels = build_shoes_prompt_clause(category="heels", size="8")
    assert "elevate heel" in heels
    assert "toe contacts floor" in heels
    assert "preserve arch pitch" in heels

    boots_with_shaft = build_shoes_prompt_clause(category="boots", size="9.5 wide calf")
    assert "shaft" in boots_with_shaft
    assert "9.5 wide calf" in boots_with_shaft

    boots_plain_size = build_shoes_prompt_clause(category="boots", size="9.5")
    assert "shaft" in boots_plain_size
    assert "size label '9.5'" not in boots_plain_size

    sneakers = build_shoes_prompt_clause(category="sneakers", size="10")
    assert "sneakers:" in sneakers and "outsole" in sneakers

    sandals = build_shoes_prompt_clause(category="sandals", size="7")
    assert "sandals:" in sandals and "straps" in sandals

    flats = build_shoes_prompt_clause(category="flats", size="8.5")
    assert "flats:" in flats and "vamp" in flats


def test_shoes_prompt_clause_wired_in_zindex_compiler_and_spatial_drape_prompt() -> None:
    layers = [
        {"garment_id": "g_boots", "slot": "shoes", "z_index": 5, "size": "9.5 knee-high", "category": "boots"},
        {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30", "category": "jeans"},
    ]
    plan = compile_outfit_plan("out_boots", layers, {})
    shoes_pass = plan.passes[0]
    assert shoes_pass.slot == "shoes"
    assert "9.5 knee-high" in shoes_pass.prompt_clause
    assert "no floating or merged shoes" in shoes_pass.prompt_clause
    assert "g_boots" in plan.track1_stages[0].prompt_clauses
    assert "9.5 knee-high" in plan.track1_stages[0].prompt_clauses["g_boots"]

    kps = _sample_keypoints(w=384, h=512)
    deltas = derive_keyed_fit_deltas(layers, kps, 384, 512, 2.4)
    ankle_pct = deltas[0]["landmark_pcts"]["ankle_pct"]
    prompt = build_spatial_drape_prompt(layers, StylingFlags(), deltas)
    assert format_ankle_break_phrase(ankle_pct) in prompt
    assert "ankle-to-ground contact line" in prompt
    assert "no floating or merged shoes" in prompt
    assert "9.5 knee-high" in prompt


# ---------------------------------------------------------------------------
# 2. Shoes QA gate structured error codes & InterPassQAReport integration
# ---------------------------------------------------------------------------


def test_evaluate_shoes_qa_passes_when_shoe_in_bottom_band_on_floor_plane() -> None:
    ref = _make_perc(h=200, person_lowest_row=190, shoe_rows=(182, 190))
    # 2% of 200px = 4.0px tolerance -> bottom row 188 is delta=2px <= 4px -> PASS
    cand = _make_perc(h=200, person_lowest_row=190, shoe_rows=(180, 188), shoe_classes=(SEGFORMER_LEFT_SHOE,))
    res = evaluate_shoes_qa(cand, ref, img_h=200)
    assert res.passed is True
    assert res.error_code is None
    assert res.reason == ""
    assert res.shoe_classes_detected == (SEGFORMER_LEFT_SHOE,)
    assert res.floor_delta_px == pytest.approx(2.0)
    assert res.floor_tolerance_px == pytest.approx(200 * SHOES_QA_FLOOR_TOLERANCE_FRACTION)
    assert res.bottom_band_start_y == int(200 * (1.0 - SHOES_QA_BOTTOM_BAND_FRACTION))


def test_evaluate_shoes_qa_emits_structured_missing_code() -> None:
    ref = _make_perc(h=200, person_lowest_row=190, shoe_rows=None)

    # Case A: no shoe pixels anywhere
    cand_none = _make_perc(h=200, person_lowest_row=190, shoe_rows=None)
    r_none = evaluate_shoes_qa(cand_none, ref, img_h=200)
    assert r_none.passed is False
    assert r_none.error_code == QA_SHOES_MISSING
    assert r_none.reason == QA_SHOES_MISSING
    assert "step back" not in r_none.reason.lower()

    # Case B: shoe class painted ONLY above bottom 20% (rows 100..115 < row 160)
    cand_high = _make_perc(h=200, person_lowest_row=190, shoe_rows=(100, 115))
    r_high = evaluate_shoes_qa(cand_high, ref, img_h=200)
    assert r_high.passed is False
    assert r_high.error_code == QA_SHOES_MISSING
    assert r_high.reason == QA_SHOES_MISSING

    # Case C: parsing_map is None
    cand_no_parse = _make_perc(h=200, person_lowest_row=190, include_parsing=False)
    r_np = evaluate_shoes_qa(cand_no_parse, ref, img_h=200)
    assert r_np.passed is False
    assert r_np.error_code == QA_SHOES_MISSING


def test_evaluate_shoes_qa_emits_structured_floor_mismatch_code() -> None:
    ref = _make_perc(h=200, person_lowest_row=192, shoe_rows=(184, 192))
    # Floating shoes inside bottom 20% (rows 165..175) -> delta = |175 - 192| = 17px > 4px tol
    cand_float = _make_perc(h=200, person_lowest_row=175, shoe_rows=(165, 175))
    res = evaluate_shoes_qa(cand_float, ref, img_h=200)
    assert res.passed is False
    assert res.error_code == QA_SHOES_FLOOR_MISMATCH
    assert res.reason == QA_SHOES_FLOOR_MISMATCH
    assert res.floor_delta_px == pytest.approx(17.0)
    assert "step back" not in res.reason.lower()


def test_inter_pass_gates_include_shoes_qa_structured_metrics() -> None:
    h, w = 128, 96
    lm = landmarks_from_keypoints(_sample_keypoints(w=w, h=h), width=w, height=h, px_per_cm=0.6)
    mask = build_inner_top_mask(lm, {"body_length_cm": 68.0})
    emb = np.ones(512, dtype=np.float32)
    kps = _sample_keypoints(w=w, h=h)
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    garm_bin = (mask.edit_mask > 0.5).astype(np.float32)

    ip1 = evaluate_ip1_identity_anatomy(emb, emb, kps, kps, body_height_px=110.0)
    ip2 = evaluate_ip2_occlusion_preservation(img, img, mask.protected_mask)
    ip3 = evaluate_ip3_boundary_coherence(img, garm_bin, mask.target_bounds, mask.seam_band_mask, 110.0)

    shoes_bad = evaluate_shoes_qa(_make_perc(h=200, shoe_rows=None), _make_perc(h=200), img_h=200)
    rep1 = evaluate_inter_pass_gates(ip1=ip1, ip2=ip2, ip3=ip3, shoes_qa=shoes_bad, attempt=1)
    assert rep1.passed is False
    assert rep1.recommended_action == "retry_single_pass"
    assert QA_SHOES_MISSING in rep1.warnings
    metrics = rep1.to_metrics_dict(retried=False, pass_count=1)
    assert metrics["shoes_qa_passed"] is False
    assert metrics["shoes_qa_error_code"] == QA_SHOES_MISSING

    rep2 = evaluate_inter_pass_gates(ip1=ip1, ip2=ip2, ip3=ip3, shoes_qa=shoes_bad, attempt=2)
    assert rep2.passed is False
    assert rep2.recommended_action == "escalate_track1"


# ---------------------------------------------------------------------------
# 3. Retry-once (seed+1) + Track-1 Qwen fallback semantics (mocked)
# ---------------------------------------------------------------------------


def _build_mocked_dag(
    *,
    fashn_outcomes: List[Tuple[np.ndarray, PerceptionBundle]],
    qwen_outcome: Optional[Tuple[np.ndarray, PerceptionBundle]] = None,
    ref_perc: PerceptionBundle,
    adapter_backend_reported: str = "fashn15",
) -> Tuple[Track2OcclusionDAG, List[int], List[int]]:
    """Build a non-synthetic Track2OcclusionDAG with deterministic mocked inference & perception."""
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc_by_marker: Dict[int, PerceptionBundle] = {200: ref_perc}
    for img, pb in fashn_outcomes:
        perc_by_marker[int(img[0, 0, 0])] = pb
    if qwen_outcome is not None:
        perc_by_marker[int(qwen_outcome[0][0, 0, 0])] = qwen_outcome[1]

    perc = MagicMock(spec=PerceptionSuite)
    perc.synthetic_mode = False

    def _analyze(img: np.ndarray) -> PerceptionBundle:
        marker = int(img[0, 0, 0])
        return perc_by_marker.get(marker, ref_perc)

    perc.analyze_person.side_effect = _analyze

    qwen_seeds: List[int] = []
    qwen_fallback = MagicMock(spec=Track1QwenEngine)

    def _fake_qwen_render(**kwargs: Any) -> Track1SynthesisResult:
        qwen_seeds.append(int(kwargs["seed"]))
        out_img = qwen_outcome[0] if qwen_outcome is not None else np.full((200, 96, 3), 90, dtype=np.uint8)
        return Track1SynthesisResult(
            render_rgb=out_img.copy(),
            engine_used="track1_qwen",
            stages_run=1,
            prompt_used="shoes fallback",
            inter_pass_qa={"passed": True},
            pixel_lock_stats={},
            latency_sec=0.05,
        )

    qwen_fallback.render_outfit.side_effect = _fake_qwen_render

    dag = Track2OcclusionDAG(
        vram,
        perc,
        backend="fashn15",
        track1_fallback=qwen_fallback,
        synthetic_mode=False,
    )

    fashn_seeds: List[int] = []
    call_idx = {"i": 0}

    def _fake_infer(person_rgb, garment_rgb, mask_f, slot, *, seed=42, **kwargs):
        fashn_seeds.append(int(seed))
        dag.adapter.last_pass_backend = adapter_backend_reported
        idx = min(call_idx["i"], len(fashn_outcomes) - 1)
        call_idx["i"] += 1
        return fashn_outcomes[idx][0].copy()

    dag.adapter.infer_single_pass = _fake_infer  # type: ignore[method-assign]
    return dag, fashn_seeds, qwen_seeds


def test_track2_shoes_qa_failure_retries_once_with_seed_plus_one_and_succeeds() -> None:
    h, w = 200, 96
    ref = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=(182, 190))
    bad_perc = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=None)  # QA_SHOES_MISSING
    good_perc = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=(182, 190))

    img_bad = np.full((h, w, 3), 111, dtype=np.uint8)
    img_good = np.full((h, w, 3), 122, dtype=np.uint8)

    dag, fashn_seeds, qwen_seeds = _build_mocked_dag(
        fashn_outcomes=[(img_bad, bad_perc), (img_good, good_perc)],
        ref_perc=ref,
    )
    avatar = np.full((h, w, 3), 200, dtype=np.uint8)
    res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_sneakers": np.full((64, 64, 3), 40, dtype=np.uint8)},
        raw_layers=[{"garment_id": "g_sneakers", "slot": "shoes", "z_index": 5, "size": "9.5", "category": "sneakers"}],
        raw_styling={},
        seed=42,
        width=w,
        height=h,
        aspect_fix=False,
        allow_track1_escalation=False,
    )

    expected_s1 = compute_garment_pass_seed(42, "g_sneakers", attempt=1)
    assert fashn_seeds == [expected_s1, expected_s1 + 1]
    assert qwen_seeds == []  # retry succeeded -> no Qwen fallback
    assert res.retried is True
    assert res.escalated_to_track1 is False
    assert res.pass_backends == {"shoes": "fashn15"}
    assert res.inter_pass_qa["shoes_backend_used"] == "fashn15"
    assert res.inter_pass_qa["shoes_qa_passed"] is True
    assert res.inter_pass_qa["shoes_qa_error_code"] is None
    assert res.pass_telemetry[0]["qa"]["shoes_qa_error_code"] == QA_SHOES_MISSING
    assert res.pass_telemetry[1]["qa"]["shoes_qa_passed"] is True


def test_track2_shoes_qa_double_failure_falls_back_to_track1_qwen_and_records_backend() -> None:
    h, w = 200, 96
    ref = _make_perc(h=h, w=w, person_lowest_row=192, shoe_rows=(184, 192))
    # Both FASHN attempts float above the floor line -> QA_SHOES_FLOOR_MISMATCH
    float_perc_1 = _make_perc(h=h, w=w, person_lowest_row=174, shoe_rows=(164, 174))
    float_perc_2 = _make_perc(h=h, w=w, person_lowest_row=172, shoe_rows=(162, 172))
    qwen_good_perc = _make_perc(h=h, w=w, person_lowest_row=192, shoe_rows=(184, 191))

    img_bad1 = np.full((h, w, 3), 131, dtype=np.uint8)
    img_bad2 = np.full((h, w, 3), 132, dtype=np.uint8)
    img_qwen = np.full((h, w, 3), 144, dtype=np.uint8)

    dag, fashn_seeds, qwen_seeds = _build_mocked_dag(
        fashn_outcomes=[(img_bad1, float_perc_1), (img_bad2, float_perc_2)],
        qwen_outcome=(img_qwen, qwen_good_perc),
        ref_perc=ref,
    )
    avatar = np.full((h, w, 3), 200, dtype=np.uint8)
    res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_heels": np.full((64, 64, 3), 50, dtype=np.uint8)},
        raw_layers=[{"garment_id": "g_heels", "slot": "shoes", "z_index": 5, "size": "8", "category": "heels"}],
        raw_styling={},
        seed=100,
        width=w,
        height=h,
        aspect_fix=False,
        allow_track1_escalation=False,
    )

    expected_s1 = compute_garment_pass_seed(100, "g_heels", attempt=1)
    assert fashn_seeds == [expected_s1, expected_s1 + 1]
    assert len(qwen_seeds) == 1
    assert res.retried is True
    assert res.escalated_to_track1 is True
    assert res.pass_backends == {"shoes": "track1_qwen"}
    assert res.inter_pass_qa["shoes_backend_used"] == "track1_qwen"
    assert res.inter_pass_qa["shoes_fallback"]["triggered"] is True
    assert res.inter_pass_qa["shoes_fallback"]["from_backend"] == "fashn15"
    assert res.inter_pass_qa["shoes_fallback"]["to_backend"] == "track1_qwen"
    assert res.inter_pass_qa["shoes_fallback"]["reason"] == QA_SHOES_FLOOR_MISMATCH
    assert res.inter_pass_qa["shoes_qa_passed"] is True

    # Telemetry records attempt 1, attempt 2 (seed+1), and fallback attempt 3 (track1_qwen)
    assert len(res.pass_telemetry) == 3
    assert res.pass_telemetry[0]["backend_used"] == "fashn15"
    assert res.pass_telemetry[0]["qa"]["shoes_qa_error_code"] == QA_SHOES_FLOOR_MISMATCH
    assert res.pass_telemetry[1]["backend_used"] == "fashn15"
    assert res.pass_telemetry[1]["seed"] == expected_s1 + 1
    assert res.pass_telemetry[2]["backend_used"] == "track1_qwen"
    assert res.pass_telemetry[2]["fallback_reason"] == QA_SHOES_FLOOR_MISMATCH


def test_track2_shoes_qa_does_not_loop_fallback_when_already_on_track1_qwen() -> None:
    h, w = 200, 96
    ref = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=(182, 190))
    miss_perc = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=None)
    img_m1 = np.full((h, w, 3), 151, dtype=np.uint8)
    img_m2 = np.full((h, w, 3), 152, dtype=np.uint8)

    dag, fashn_seeds, qwen_seeds = _build_mocked_dag(
        fashn_outcomes=[(img_m1, miss_perc), (img_m2, miss_perc)],
        ref_perc=ref,
        adapter_backend_reported="track1_qwen",
    )
    avatar = np.full((h, w, 3), 200, dtype=np.uint8)
    res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_flats": np.full((64, 64, 3), 30, dtype=np.uint8)},
        raw_layers=[{"garment_id": "g_flats", "slot": "shoes", "z_index": 5, "size": "7.5", "category": "flats"}],
        raw_styling={},
        seed=7,
        width=w,
        height=h,
        aspect_fix=False,
        allow_track1_escalation=False,
    )

    # Retries once with seed+1, does NOT invoke a 3rd redundant Qwen fallback
    expected_s1 = compute_garment_pass_seed(7, "g_flats", attempt=1)
    assert fashn_seeds == [expected_s1, expected_s1 + 1]
    assert qwen_seeds == []
    assert res.pass_backends == {"shoes": "track1_qwen"}
    assert res.inter_pass_qa["shoes_qa_error_code"] == QA_SHOES_MISSING
    assert QA_SHOES_MISSING in res.inter_pass_qa["warnings"]


def test_track1_qwen_direct_render_retries_shoes_once_with_seed_plus_one() -> None:
    h, w = 200, 96
    ref = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=(182, 190))
    miss_perc = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=None)
    good_perc = _make_perc(h=h, w=w, person_lowest_row=190, shoe_rows=(182, 190))

    img_miss = np.full((h, w, 3), 161, dtype=np.uint8)
    img_good = np.full((h, w, 3), 162, dtype=np.uint8)
    perc_map = {200: ref, 161: miss_perc, 162: good_perc}

    perc = MagicMock(spec=PerceptionSuite)
    perc.synthetic_mode = False
    perc.analyze_person.side_effect = lambda img: perc_map.get(int(img[0, 0, 0]), ref)

    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    engine = Track1QwenEngine(vram, perc, synthetic_mode=False)
    engine.debug_flags = {"vertical_qa": False, "aspect_fix": False, "render_size": f"{w}x{h}"}

    seeds_seen: List[int] = []
    prompts_seen: List[str] = []

    def _fake_edit(pil_inputs, prompt, *, seed, width, height):
        seeds_seen.append(int(seed))
        prompts_seen.append(prompt)
        return img_miss.copy() if len(seeds_seen) == 1 else img_good.copy()

    engine._run_multiref_edit = _fake_edit  # type: ignore[method-assign]

    res = engine.render_outfit(
        avatar_rgb=np.full((h, w, 3), 200, dtype=np.uint8),
        garment_images_by_id={"g_heels": np.full((64, 64, 3), 40, dtype=np.uint8)},
        raw_layers=[{"garment_id": "g_heels", "slot": "shoes", "z_index": 5, "size": "8", "category": "heels"}],
        raw_styling={},
        seed=50,
        width=w,
        height=h,
    )

    assert seeds_seen == [51, 52]  # stage_index=1 -> 50+1=51, retry -> 51+1=52
    assert "elevate heel" in prompts_seen[0]
    assert "no floating or merged shoes" in prompts_seen[0]
    assert res.inter_pass_qa["retried"] is True
    assert res.inter_pass_qa["shoes_qa_passed"] is True
    assert res.inter_pass_qa["shoes_qa_error_code"] is None


def test_synthetic_mode_skips_real_shoes_qa_coherently() -> None:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perc = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perc, backend="fashn15", synthetic_mode=True)
    avatar = np.full((128, 96, 3), 210, dtype=np.uint8)
    avatar[16:116, 26:70] = (150, 140, 135)

    res = dag.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_boots": np.full((64, 64, 3), 35, dtype=np.uint8)},
        raw_layers=[{"garment_id": "g_boots", "slot": "shoes", "z_index": 5, "size": "9.5 wide calf", "category": "boots"}],
        raw_styling={},
        seed=42,
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    assert res.render_rgb.shape == (128, 96, 3)
    assert "shoes" in res.pass_backends
    assert "shoes_qa_error_code" not in res.inter_pass_qa
