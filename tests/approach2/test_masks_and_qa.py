"""Unit tests for Metric Mask Generators, Pixel-Lock Compositor, Inter-Pass QA & VRAM Cap."""

from __future__ import annotations

import numpy as np
import pytest

from approach2_worker.inter_pass_qa import (
    evaluate_inter_pass_gates,
    evaluate_ip1_identity_anatomy,
    evaluate_ip2_occlusion_preservation,
    evaluate_ip3_boundary_coherence,
)
from approach2_worker.metric_fit_guide import (
    build_bottom_mask,
    build_closed_outerwear_mask,
    build_inner_top_mask,
    build_split_lapel_open_outerwear_mask,
    landmarks_from_keypoints,
)
from approach2_worker.pixel_lock import apply_pixel_lock, compute_lock_mask
from approach2_worker.vram_manager import VRAMResidencyManager


def _make_landmarks(w: int = 384, h: int = 512, px_per_cm: float = 2.4):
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
    return landmarks_from_keypoints(kps, width=w, height=h, px_per_cm=px_per_cm)


def test_waistband_override_mask_locks_everything_above_cutoff() -> None:
    lm = _make_landmarks()
    res = build_bottom_mask(
        lm,
        {"rise_cm": 28.0, "inseam_cm": 76.0, "hip_cm": 102.0},
        waistband_override=True,
        tuck_transition_band_px=12,
        feather_px=8,
    )
    cutoff = res.metadata["lock_cutoff_y"]
    waist_row = res.metadata["waist_row"]
    assert cutoff == waist_row - 12
    # Everything strictly above waist_row - 12px must be frozen at 0.0
    assert float(res.edit_mask[:cutoff, :].max()) == 0.0
    assert bool(np.all(res.protected_mask[:cutoff, :])) is True
    # Lower trouser region must be active
    assert float(res.edit_mask[waist_row + 25, lm.center_x]) > 0.9


def test_split_lapel_open_outerwear_freezes_central_corridor_and_feathers_lapel() -> None:
    lm = _make_landmarks()
    res = build_split_lapel_open_outerwear_mask(
        lm,
        {"body_length_cm": 74.0, "sleeve_cm": 64.0},
        corridor_freeze_ratio=0.36,
        feather_px=18,
    )
    collar_y = res.metadata["collar_top_y"]
    core_l = res.metadata["core_left"]
    core_r = res.metadata["core_right"]
    mid_y = (collar_y + res.target_bounds.bottom_y) // 2

    # Central corridor core must stay strictly frozen (0.0) to protect inner tee graphics
    assert float(res.edit_mask[mid_y, core_l:core_r].max()) == 0.0
    assert bool(np.all(res.protected_mask[mid_y, core_l:core_r])) is True

    # Left and right outer jacket panels must be synthesized (> 0.8)
    left_panel_x = max(res.target_bounds.left_x + 15, res.metadata["corridor_left"] - 25)
    right_panel_x = min(res.target_bounds.right_x - 15, res.metadata["corridor_right"] + 25)
    assert float(res.edit_mask[mid_y, left_panel_x]) > 0.8
    assert float(res.edit_mask[mid_y, right_panel_x]) > 0.8

    # Soft feather exists along inner lapel seam band
    assert int(np.sum(res.seam_band_mask)) > 50


def test_closed_outerwear_covers_center_chest_unlike_open_lapel() -> None:
    lm = _make_landmarks()
    open_m = build_split_lapel_open_outerwear_mask(lm, {"body_length_cm": 74.0})
    closed_m = build_closed_outerwear_mask(lm, {"body_length_cm": 74.0}, dilation_cm=4.0)
    mid_y = (lm.shoulder_y + lm.waist_y) // 2

    assert float(open_m.edit_mask[mid_y, lm.center_x]) == 0.0
    assert float(closed_m.edit_mask[mid_y, lm.center_x]) > 0.9


def test_inner_top_mask_locks_lower_legs() -> None:
    lm = _make_landmarks()
    res = build_inner_top_mask(lm, {"body_length_cm": 68.0})
    lock_y = res.metadata["lower_lock_y"]
    assert float(res.edit_mask[lock_y:, :].max()) == 0.0
    assert bool(np.all(res.protected_mask[lock_y:, :])) is True


def test_pixel_lock_subtracts_rendered_garment_and_preserves_face_bg() -> None:
    h, w = 128, 96
    orig = np.full((h, w, 3), 200, dtype=np.uint8)
    orig[10:30, 35:60] = [180, 140, 120]  # face patch
    rend = np.full((h, w, 3), 50, dtype=np.uint8)  # synthetic drift everywhere

    id_mask = np.zeros((h, w), dtype=np.float32)
    id_mask[10:30, 35:60] = 1.0  # face
    id_mask[:8, :] = 1.0  # top background

    # Garment overlaps bottom 4 pixels of face/neck area (rows 26..30)
    garm_mask = np.zeros((h, w), dtype=np.float32)
    garm_mask[26:90, 25:70] = 1.0

    lock = compute_lock_mask(id_mask, garm_mask, feather_px=6)
    # Center of face preserved, garment collar region NOT overwritten by lock
    assert float(lock[18, 48]) > 0.95
    assert float(lock[28, 48]) == 0.0

    comp = apply_pixel_lock(orig, rend, id_mask, garm_mask, feather_px=6)
    # Face pixel matches original; garment pixel stays rendered
    assert np.allclose(comp.composited[18, 48], orig[18, 48], atol=2)
    assert np.allclose(comp.composited[60, 48], rend[60, 48], atol=1)


def test_inter_pass_qa_pass_retry_and_escalation_logic() -> None:
    h, w = 128, 96
    lm = _make_landmarks(w=w, h=h, px_per_cm=0.6)
    mask = build_inner_top_mask(lm, {"body_length_cm": 68.0})

    emb = np.ones(512, dtype=np.float32)
    kps = {"nose": (48.0, 18.0), "left_wrist": (25.0, 66.0), "right_wrist": (71.0, 66.0)}

    img = np.full((h, w, 3), 120, dtype=np.uint8)
    garm_bin = (mask.edit_mask > 0.5).astype(np.float32)

    ip1_ok = evaluate_ip1_identity_anatomy(emb, emb, kps, kps, body_height_px=110.0)
    ip2_ok = evaluate_ip2_occlusion_preservation(img, img, mask.protected_mask)
    ip3_ok = evaluate_ip3_boundary_coherence(img, garm_bin, mask.target_bounds, mask.seam_band_mask, 110.0)
    rep_ok = evaluate_inter_pass_gates(ip1=ip1_ok, ip2=ip2_ok, ip3=ip3_ok, attempt=1)

    assert ip1_ok.passed and ip2_ok.passed and ip3_ok.passed
    assert rep_ok.passed is True
    assert rep_ok.recommended_action == "advance"

    # Corrupt protected region -> IP-2 must fail; attempt 1 -> retry_single_pass; attempt 2 -> escalate_track1
    corrupted = img.copy()
    corrupted[mask.protected_mask] = 240
    ip2_bad = evaluate_ip2_occlusion_preservation(img, corrupted, mask.protected_mask)
    assert ip2_bad.passed is False
    assert ip2_bad.psnr_db < 38.0

    rep_retry = evaluate_inter_pass_gates(ip1=ip1_ok, ip2=ip2_bad, ip3=ip3_ok, attempt=1)
    assert rep_retry.passed is False
    assert rep_retry.recommended_action == "retry_single_pass"

    rep_esc = evaluate_inter_pass_gates(ip1=ip1_ok, ip2=ip2_bad, ip3=ip3_ok, attempt=2)
    assert rep_esc.passed is False
    assert rep_esc.recommended_action == "escalate_track1"


def test_vram_manager_enforces_21_5gb_cap_and_single_dit_exclusivity() -> None:
    mgr = VRAMResidencyManager(peak_limit_gb=21.5)
    mgr.acquire("perception", lambda: {"m": "perc"}, estimated_vram_gb=6.5)
    assert "perception" in mgr.resident_gpu_groups()

    # Loading Qwen (17.5 GB) must offload perception (6.5 GB) to CPU so peak stays <= 21.5 GB
    mgr.acquire("track1_qwen", lambda: {"m": "qwen"}, estimated_vram_gb=17.5)
    assert mgr.resident_gpu_groups() == ["track1_qwen"]
    assert "perception" in mgr.telemetry()["pinned_cpu"]
    assert mgr.peak_observed_gb <= 21.5

    # Loading FLUX.2 klein must evict Qwen (single large DiT rule)
    mgr.acquire("track1_flux2_klein", lambda: {"m": "flux2"}, estimated_vram_gb=12.5)
    assert mgr.resident_gpu_groups() == ["track1_flux2_klein"]
    assert mgr.peak_observed_gb <= 21.5

    # Requesting > 21.5 GB raises MemoryError immediately
    with pytest.raises(MemoryError):
        mgr.prepare_for("oversized_model", required_gb=23.0)
