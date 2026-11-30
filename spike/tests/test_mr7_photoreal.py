"""Unit & integration tests for M-R7a (G-buffer exporter + lockback QA) and M-R7b (photoreal stills)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

SPIKE_DIR = Path(__file__).resolve().parent.parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

import common  # noqa: E402
import detail_mesh  # noqa: E402
import gbuffer_export  # noqa: E402
import photoreal_qa  # noqa: E402
import photoreal_still  # noqa: E402
from m2_drape import load_or_build_garment  # noqa: E402


def _make_synthetic_hero_scene():
    """Build a fast synthetic upright body + tailored pants & tee -> M-R4 hero render specs."""
    bv, bf = common.create_synthetic_body_mesh(n_rings=22, n_radial=24)
    tv, tf, _, _ = load_or_build_garment(bv, "tee", body_faces=bf)
    pv, pf, _, _ = load_or_build_garment(bv, "pants", body_faces=bf)
    appearance = {
        "skin_rgb": [185, 118, 86],
        "skin_hex": "#B97656",
        "tee_rgb": [59, 130, 246],
        "tee_hex": "#3B82F6",
        "pants_rgb": [51, 65, 85],
        "pants_hex": "#334155",
    }
    garment_layers = [
        {
            "name": "layer_1_pants",
            "garment_type": "pants",
            "vertices": pv,
            "faces": pf,
            "rgba": (51, 65, 85, 255),
            "color_hex": "#334155",
        },
        {
            "name": "layer_2_tee",
            "garment_type": "tee",
            "vertices": tv,
            "faces": tf,
            "rgba": (59, 130, 246, 255),
            "color_hex": "#3B82F6",
        },
    ]
    detail = detail_mesh.build_detail_scenes(
        control_body_verts=bv,
        control_body_faces=bf,
        garment_layers=garment_layers,
        body_color_hex=appearance["skin_hex"],
        body_rgba=(185, 118, 86, 255),
    )
    return bv, bf, detail["detail_scene_hero"], appearance


def _make_synthetically_slimmed(beauty_u8: np.ndarray, part_mask: np.ndarray, erode_iters: int = 8) -> np.ndarray:
    """Erode foreground torso/garment inward and fill vacated border with cyclorama bg."""
    out = beauty_u8.copy()
    fg = part_mask > gbuffer_export.PART_BG
    eroded = binary_erosion(fg, iterations=int(erode_iters))
    vacated = fg & (~eroded)
    bg_color = np.median(beauty_u8[~fg], axis=0).astype(np.uint8)
    out[vacated] = bg_color
    return out


def test_gbuffer_export_three_angles_alignment_and_invariance() -> None:
    bv, _bf, hero_specs, _appearance = _make_synthetic_hero_scene()
    ctrl_hash_before = hashlib.sha256(bv.tobytes()).hexdigest()

    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp) / "gbuf"
        packs = gbuffer_export.export_multiview_gbuffers(
            hero_render_specs=hero_specs,
            out_root=out_root,
            control_body_verts=bv,
            views=(("front", 90.0, 8.0), ("three_quarter", 55.0, 8.0), ("back", -90.0, 8.0)),
            width=256,
            height=340,
            theme="light",
        )

        # Control mesh must remain bit-identical
        assert hashlib.sha256(bv.tobytes()).hexdigest() == ctrl_hash_before
        assert set(packs.keys()) == {"front", "three_quarter", "back"}

        for vname, pack in packs.items():
            meta = pack["meta"]
            assert meta["nan_count"] == 0
            assert meta["width"] == 256 and meta["height"] == 340
            assert meta["cm_per_px_at_body"] > 0.0

            vdir = out_root / vname
            for fname in (
                "beauty_rgb.png",
                "depth_16bit.png",
                "normal_cam.png",
                "part_mask.png",
                "openpose_2d.json",
                "gbuffer_meta.json",
            ):
                assert (vdir / fname).exists(), f"Missing {fname} in {vname}"

            # Verify 16-bit depth PNG round-trips cleanly & aligns with part_mask
            d16 = np.asarray(Image.open(vdir / "depth_16bit.png"), dtype=np.uint16)
            pm = np.asarray(Image.open(vdir / "part_mask.png").convert("L"), dtype=np.uint8)
            assert d16.shape == (340, 256)
            assert pm.shape == (340, 256)
            np.testing.assert_array_equal(d16 > 0, pm > gbuffer_export.PART_BG)

            # Verify all core semantic classes present
            for pid in (
                gbuffer_export.PART_BG,
                gbuffer_export.PART_SKIN,
                gbuffer_export.PART_HEAD,
                gbuffer_export.PART_PANTS,
                gbuffer_export.PART_TEE,
            ):
                assert int(np.sum(pm == pid)) > 20, f"{vname} missing part_id={pid}"

            # Verify OpenPose BODY_18 schema
            op = json.loads((vdir / "openpose_2d.json").read_text(encoding="utf-8"))
            assert len(op["people"][0]["pose_keypoints_2d"]) == 18 * 3
            assert "Nose" in op["named_keypoints_2d"] and "Neck" in op["named_keypoints_2d"]


def test_photoreal_qa_passes_aligned_and_rejects_slimming_and_color_shift() -> None:
    bv, _bf, hero_specs, appearance = _make_synthetic_hero_scene()
    with tempfile.TemporaryDirectory() as tmp:
        pack = gbuffer_export.export_gbuffer_pack(
            hero_render_specs=hero_specs,
            out_dir=Path(tmp) / "gbuf_front",
            control_body_verts=bv,
            azim_deg=90.0,
            elev_deg=8.0,
            width=320,
            height=426,
            theme="light",
            view_name="front",
        )
        beauty_u8 = np.asarray(Image.open(pack["beauty_rgb_path"]).convert("RGB"), dtype=np.uint8)
        pmask = pack["arrays"]["part_mask"]
        gmeta = pack["meta"]

        # 1. Aligned render MUST pass lockback QA
        qa_pass = photoreal_qa.evaluate_photoreal_lockback(
            generated_rgb=beauty_u8,
            part_mask=pmask,
            gbuffer_meta=gmeta,
            beauty_rgb=beauty_u8,
            appearance=appearance,
            head_mode="sculptural",
            seg_backend="studio_matte",
        )
        assert qa_pass["passed"] is True, f"Aligned render failed QA: {qa_pass['failure_reasons']}"
        assert qa_pass["foreground_iou"] >= 0.92
        assert qa_pass["boundary_drift_cm"]["effective_median_cm"] <= 1.0
        assert qa_pass["boundary_drift_cm"]["effective_p95_cm"] <= 1.5
        assert qa_pass["garment_color_fidelity"]["max_delta_e_2000"] <= 8.0

        # 2. Synthetically slimmed (-3 cm) silhouette MUST be rejected
        slim_iters = max(4, int(round(3.0 / max(gmeta["cm_per_px_at_body"], 0.1))))
        slimmed = _make_synthetically_slimmed(beauty_u8, pmask, erode_iters=slim_iters)
        qa_slim = photoreal_qa.evaluate_photoreal_lockback(
            generated_rgb=slimmed,
            part_mask=pmask,
            gbuffer_meta=gmeta,
            beauty_rgb=beauty_u8,
            appearance=appearance,
            head_mode="sculptural",
            seg_backend="studio_matte",
        )
        assert qa_slim["passed"] is False, "Lockback QA failed to catch synthetic slimming!"
        assert qa_slim["boundary_drift_cm"]["passed"] is False

        # 3. Color-corrupted tee (blue -> bright orange -> dE >> 8.0) MUST be rejected
        corrupt = beauty_u8.copy()
        corrupt[pmask == gbuffer_export.PART_TEE] = np.array([240, 120, 20], dtype=np.uint8)
        qa_col = photoreal_qa.evaluate_photoreal_lockback(
            generated_rgb=corrupt,
            part_mask=pmask,
            gbuffer_meta=gmeta,
            beauty_rgb=beauty_u8,
            appearance=appearance,
            head_mode="sculptural",
            seg_backend="studio_matte",
        )
        assert qa_col["passed"] is False
        assert qa_col["garment_color_fidelity"]["passed"] is False
        assert qa_col["garment_color_fidelity"]["per_garment"]["tee"]["delta_e_2000"] > 8.0


def test_fail_closed_retry_and_fallback_policy() -> None:
    bv, _bf, hero_specs, appearance = _make_synthetic_hero_scene()
    with tempfile.TemporaryDirectory() as tmp:
        pack = gbuffer_export.export_gbuffer_pack(
            hero_render_specs=hero_specs,
            out_dir=Path(tmp) / "gbuf_front",
            control_body_verts=bv,
            azim_deg=90.0,
            elev_deg=8.0,
            width=256,
            height=340,
            theme="light",
            view_name="front",
        )
        beauty_u8 = np.asarray(Image.open(pack["beauty_rgb_path"]).convert("RGB"), dtype=np.uint8)
        pmask = pack["arrays"]["part_mask"]
        gmeta = pack["meta"]
        slimmed = _make_synthetically_slimmed(beauty_u8, pmask, erode_iters=7)

        seen_params = []

        def _always_bad(ctrl_w: float, den_w: float, attempt_idx: int) -> np.ndarray:
            seen_params.append((round(ctrl_w, 3), round(den_w, 3), attempt_idx))
            return slimmed

        res_fail = photoreal_qa.run_lockback_with_retry(
            generate_fn=_always_bad,
            part_mask=pmask,
            gbuffer_meta=gmeta,
            beauty_rgb=beauty_u8,
            appearance=appearance,
            head_mode="sculptural",
            init_control_scale=0.85,
            init_denoise_strength=0.50,
            max_retries=1,
            seg_backend="studio_matte",
        )
        assert seen_params == [(0.85, 0.50, 0), (1.0, 0.40, 1)]
        assert res_fail["passed"] is False
        assert res_fail["fallback_to_studio"] is True
        assert res_fail["attempts_used"] == 2
        np.testing.assert_array_equal(res_fail["final_image_rgb"], beauty_u8)

        # Recover on tighter retry
        def _recover_on_retry(ctrl_w: float, den_w: float, attempt_idx: int) -> np.ndarray:
            return slimmed if attempt_idx == 0 else beauty_u8

        res_rec = photoreal_qa.run_lockback_with_retry(
            generate_fn=_recover_on_retry,
            part_mask=pmask,
            gbuffer_meta=gmeta,
            beauty_rgb=beauty_u8,
            appearance=appearance,
            head_mode="sculptural",
            init_control_scale=0.85,
            init_denoise_strength=0.50,
            max_retries=1,
            seg_backend="studio_matte",
        )
        assert res_rec["passed"] is True
        assert res_rec["fallback_to_studio"] is False
        assert res_rec["attempts_used"] == 2


def test_photoreal_still_all_head_modes_and_backend_contracts() -> None:
    bv, _bf, hero_specs, appearance = _make_synthetic_hero_scene()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        gbuf_dir = tmp_path / "gbuf_front"
        gbuffer_export.export_gbuffer_pack(
            hero_render_specs=hero_specs,
            out_dir=gbuf_dir,
            control_body_verts=bv,
            azim_deg=90.0,
            elev_deg=8.0,
            width=256,
            height=340,
            theme="light",
            view_name="front",
        )

        # Synthetic portrait photo
        portrait_path = tmp_path / "portrait.jpg"
        port = np.full((320, 240, 3), [190, 130, 100], dtype=np.uint8)
        port[:60, :] = [50, 38, 30]
        Image.fromarray(port, mode="RGB").save(portrait_path)

        for hm in ("real_identity", "editorial_crop", "sculptural"):
            rep = photoreal_still.generate_photoreal_still(
                gbuffer_dir=gbuf_dir,
                out_dir=tmp_path / f"still_{hm}",
                backend="studio_photoreal_cpu",
                head_mode=hm,
                portrait_path=portrait_path,
                appearance=appearance,
                seed=42,
                seg_backend="studio_matte",
            )
            assert rep["passed"] is True, f"head_mode={hm} failed QA: {rep['lockback_qa']}"
            assert rep["fallback_to_studio"] is False
            assert Path(rep["outputs"]["photoreal_still_png"]).exists()
            assert Path(rep["outputs"]["lockback_overlay_png"]).exists()
            if hm == "editorial_crop":
                assert rep["outputs"]["editorial_crop_png"] is not None
                assert Path(rep["outputs"]["editorial_crop_png"]).exists()

        # Verify strict fal_api error without FAL_KEY
        try:
            photoreal_still.generate_photoreal_still(
                gbuffer_dir=gbuf_dir,
                out_dir=tmp_path / "still_fal",
                backend="fal_api",
                head_mode="sculptural",
            )
            assert False, "Expected RuntimeError when FAL_KEY is unset"
        except RuntimeError as exc:
            assert "FAL_KEY" in str(exc)
