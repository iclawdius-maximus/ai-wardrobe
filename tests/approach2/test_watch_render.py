"""Watches v1 worker, engine, GC, autoscaler, and z-index tests — CPU-only, mocked providers.

Mirrors `tests/approach2/test_hair_render.py`: zero GPU or network calls.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from approach2_worker import poses, watch_render, watch_styles
from approach2_worker.zindex_compiler import DEFAULT_SLOT_Z, compile_outfit_plan


# --- fakes ------------------------------------------------------------------


@dataclass
class FakePerc:
    foreground_matte: np.ndarray
    keypoints: Dict[str, Tuple[float, float]]
    face_bbox: Optional[Tuple[float, float, float, float]] = None
    body_height_px: Optional[float] = None
    parsing_map: Optional[np.ndarray] = None


class FakeSupa:
    def __init__(self, images: Optional[Dict[str, np.ndarray]] = None) -> None:
        self.images: Dict[str, np.ndarray] = images or {}
        self.markers: list[Tuple[str, str]] = []

    def download_bytes(self, url: str) -> bytes:
        buf = io.BytesIO()
        arr = self.images[url]
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()

    def record_marker(self, key: str, uri: str) -> None:
        self.markers.append((key, uri))


class FakeWorker:
    def __init__(self, images: Optional[Dict[str, np.ndarray]] = None) -> None:
        self.supa = FakeSupa(images=images)
        self.saved: Dict[str, np.ndarray] = {}
        self.stages: list[Tuple[str, str]] = []
        self.perception: Any = None
        self.track1_qwen: Any = None

    def _emit_job_stage(self, job_id: str, stage: str) -> None:
        self.stages.append((job_id, stage))

    def _save_and_upload_png_at_path(
        self, rgb: np.ndarray, job_id: str, filename: str, remote_path: str
    ) -> str:
        self.saved[remote_path] = np.array(rgb, copy=True)
        return f"https://cdn.test/{remote_path}"


def _person_rgb(h: int = 512, w: int = 384) -> np.ndarray:
    """Synthetic posed studio twin on #EEF0F3 backdrop."""
    rgb = np.full((h, w, 3), (238, 240, 243), dtype=np.uint8)
    rgb[40:480, 96:288] = (170, 140, 125)  # body silhouette
    rgb[140:320, 110:274] = (50, 70, 130)  # shirt torso
    return rgb


def _person_perc(h: int = 512, w: int = 384, *, with_wrists: bool = True) -> FakePerc:
    matte = np.zeros((h, w), dtype=np.float32)
    matte[40:480, 96:288] = 1.0
    kps: Dict[str, Tuple[float, float]] = {
        "nose": (w * 0.5, h * 0.14),
        "left_shoulder": (w * 0.34, h * 0.28),
        "right_shoulder": (w * 0.66, h * 0.28),
    }
    if with_wrists:
        kps["left_elbow"] = (w * 0.30, h * 0.46)
        kps["left_wrist"] = (w * 0.48, h * 0.44)
        kps["right_elbow"] = (w * 0.72, h * 0.45)
        kps["right_wrist"] = (w * 0.74, h * 0.58)
    return FakePerc(
        foreground_matte=matte,
        keypoints=kps,
        face_bbox=(145.0, 42.0, 239.0, 118.0),
        body_height_px=440.0,
    )


def _watch_photo_rgb(h: int = 320, w: int = 320) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic watch photo + centered foreground matte (~18% coverage)."""
    rgb = np.full((h, w, 3), (240, 240, 240), dtype=np.uint8)
    matte = np.zeros((h, w), dtype=np.float32)
    # Strap + circular case
    matte[60:260, 125:195] = 1.0
    yy, xx = np.ogrid[:h, :w]
    case = (xx - 160) ** 2 + (yy - 160) ** 2 <= 52 ** 2
    matte[case] = 1.0
    rgb[matte > 0.5] = (45, 55, 70)
    # Punch a tiny glare hole inside the dial to verify closing/fill seals it
    matte[158:162, 158:162] = 0.0
    return rgb, matte


def _apply_localized_watch_band(
    base: np.ndarray, perc: FakePerc, wrist: str = "left"
) -> np.ndarray:
    """Paint a distinct watch case inside <= 0.7*R of the target wrist anchor."""
    out = np.array(base, copy=True)
    anchor = watch_render._resolve_wrist_anchor(perc, wrist, base.shape[0])
    assert anchor is not None
    cx, cy, radius, _ = anchor
    yy, xx = np.ogrid[: base.shape[0], : base.shape[1]]
    watch_spot = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.65 * radius) ** 2
    out[watch_spot] = (230, 200, 70)
    return out


# --- 1. Catalog & Pose parity -----------------------------------------------


def test_watch_catalog_resolver_matches_app_json() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    catalog = json.loads(
        (repo_root / "features" / "watches" / "watch_catalog.json").read_text(encoding="utf-8")
    )
    styles = catalog["styles"]
    assert len(styles) == 9
    expected_ids = [
        "custom_upload",
        "dress_leather",
        "diver_steel",
        "chronograph_metal",
        "field_nato",
        "pilot_leather",
        "minimalist_mesh",
        "gold_bracelet",
        "smartwatch_silicone",
    ]
    assert [s["id"] for s in styles] == expected_ids
    assert list(watch_styles.WATCH_STYLES.keys()) == expected_ids

    for entry in styles:
        resolved = watch_styles.resolve_watch_style(entry["id"])
        assert resolved is not None
        assert resolved == entry

    assert watch_styles.resolve_watch_style("nonexistent_tourbillon") is None
    assert watch_styles.resolve_watch_style("") is None


def test_wrist_show_pose_in_catalog_and_excluded_from_p1_fanout() -> None:
    spec = poses.get_pose_spec("wrist_show")
    assert spec is not None
    assert spec.active is True
    assert spec.is_neutral is False
    assert spec.rollout == "P2"
    assert spec.arcface_min_cosine == 0.65
    assert poses._POSE_PROMPT_GUARDRAILS in spec.prompt_template
    assert poses.pose_avatar_storage_path("subj_42", "wrist_show") == (
        "captures/subj_42/poses/wrist_show/avatar_pose.png"
    )

    # P2 wrist_show must stay OUT of P1 automatic fan-out
    fanout_ids = poses.get_fanout_pose_ids()
    assert "wrist_show" not in fanout_ids
    assert fanout_ids == ("three_quarter_turn", "hand_on_hip")
    assert "wrist_show" not in poses.P1_NON_NEUTRAL_POSE_IDS
    assert "wrist_show" not in [p.pose_id for p in poses.get_active_non_neutral_poses()]
    # Still listed among all active poses (so GET /v2/poses and on-demand POST work)
    assert "wrist_show" in [p.pose_id for p in poses.get_active_poses()]


def test_watch_job_types_are_interactive_not_fanout() -> None:
    for jt in ("watch_plate_segmentation", "watch_render"):
        assert jt in poses.INTERACTIVE_JOB_TYPES
        assert jt in poses.VALID_JOB_TYPES
        assert jt not in poses.FANOUT_JOB_TYPES


# --- 2. Segmentation handler ------------------------------------------------


def test_watch_segmentation_rejects_non_auth_user_ref() -> None:
    worker = FakeWorker()
    for bad_ref in ("", "u1", "subj_123", "anon_1", "auth_"):
        outcome = watch_render.run_watch_plate_segmentation(
            worker,
            "job-seg-auth",
            {
                "user_ref": bad_ref,
                "avatar_id": "av_1",
                "watch_id": "w1",
                "source_image_uri": "https://cdn.test/watch.jpg",
            },
        )
        assert outcome["status"] == "failed"
        assert outcome["error"] == "WATCH_SEGMENT_AUTH_REQUIRED"


def test_watch_segmentation_success_contract() -> None:
    rgb, matte = _watch_photo_rgb()
    worker = FakeWorker(images={"https://cdn.test/watch_raw.jpg": rgb})
    worker.perception = FakePerc(foreground_matte=matte, keypoints={})

    outcome = watch_render.run_watch_plate_segmentation(
        worker,
        "job-seg-ok",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "subject_id": "auth_u1",
            "watch_id": "w1",
            "source_image_uri": "https://cdn.test/watch_raw.jpg",
        },
    )
    assert outcome["status"] == "complete"
    assert outcome["stage"] == "complete"
    assert outcome["error"] is None

    remote_key = "watch_assets/auth_u1/w1/plate.png"
    assert remote_key in worker.saved
    plate_arr = worker.saved[remote_key]
    assert plate_arr.ndim == 3 and plate_arr.shape[2] == 4
    longer = max(plate_arr.shape[0], plate_arr.shape[1])
    assert watch_render.WATCH_PLATE_MIN_DIM <= longer <= watch_render.WATCH_PLATE_MAX_DIM

    plate_meta = outcome["result"]["watch_plate"]
    assert plate_meta["watch_plate_uri"] == f"https://cdn.test/{remote_key}"
    assert outcome["render_uri"] == plate_meta["watch_plate_uri"]
    assert plate_meta["method"] == "birefnet_watch_plate_v1"
    assert plate_meta["width_px"] == plate_arr.shape[1]
    assert plate_meta["height_px"] == plate_arr.shape[0]
    assert watch_render.WATCH_SEGMENT_FG_MIN <= plate_meta["fg_coverage"] <= watch_render.WATCH_SEGMENT_FG_MAX


def test_watch_segmentation_low_quality_fails_clean() -> None:
    rgb = np.full((300, 300, 3), 200, dtype=np.uint8)
    blank_matte = np.zeros((300, 300), dtype=np.float32)
    worker = FakeWorker(images={"https://cdn.test/blank.jpg": rgb})
    worker.perception = FakePerc(foreground_matte=blank_matte, keypoints={})

    outcome = watch_render.run_watch_plate_segmentation(
        worker,
        "job-seg-lowq",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "watch_id": "w_blank",
            "source_image_uri": "https://cdn.test/blank.jpg",
        },
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "WATCH_SEGMENT_LOW_QUALITY"
    assert not worker.saved


# --- 3. Watch render handler ------------------------------------------------


def test_watch_render_rejects_non_auth_user_ref() -> None:
    worker = FakeWorker()
    for bad_ref in ("", "u1", "subj_123", "anon_1", "auth_"):
        outcome = watch_render.run_watch_render(
            worker,
            "job-wr-auth",
            {
                "user_ref": bad_ref,
                "avatar_id": "av_1",
                "watch_id": "w1",
                "watch_plate_uri": "https://cdn.test/plate.png",
                "base_avatar_uri": "https://cdn.test/base.png",
            },
        )
        assert outcome["status"] == "failed"
        assert outcome["error"] == "WATCH_RENDER_AUTH_REQUIRED"


def test_watch_render_multiref_int8_lightning_and_seam_pass() -> None:
    base = _person_rgb()
    plate_rgb, plate_matte = _watch_photo_rgb()
    plate_rgba = np.dstack(
        [plate_rgb, (plate_matte * 255).astype(np.uint8)[:, :, None]]
    )
    perc = _person_perc()
    rendered = _apply_localized_watch_band(base, perc, wrist="left")

    worker = FakeWorker(
        images={
            "https://cdn.test/base.png": base,
            "https://cdn.test/plate.png": plate_rgba,
        }
    )
    worker.perception = perc
    captured: Dict[str, Any] = {}

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        captured["num_refs"] = len(images)
        captured["prompt"] = prompt
        captured["seed"] = seed
        captured["flags"] = dict(worker.track1_qwen.debug_flags)
        return rendered

    worker.track1_qwen = type(
        "FakeQwen",
        (),
        {
            "_run_multiref_edit": staticmethod(fake_edit),
            "identity_cosine": staticmethod(lambda _b, _o: 0.91),
            "debug_flags": {},
            "_loaded_quant_mode": "int8",
        },
    )()

    outcome = watch_render.run_watch_render(
        worker,
        "job-wr-ok",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "watch_id": "w1",
            "watch_plate_uri": "https://cdn.test/plate.png",
            "base_avatar_uri": "https://cdn.test/base.png",
            "pose_id": "wrist_show",
            "wrist": "left",
            "watch_style_id": "diver_steel",
            "case_mm": 40.0,
            "seam_check": True,
        },
    )
    assert outcome["status"] == "complete"
    assert outcome["error"] is None
    assert captured["num_refs"] == 2
    assert captured["flags"]["ref_mode"] == "multi"
    assert captured["flags"]["quant_mode"] == "int8"
    assert captured["flags"]["lightning_scheduler"] is True
    assert "picture 2" in captured["prompt"].lower()
    assert "left wrist" in captured["prompt"].lower()

    expected_path = "watch_assets/auth_u1/w1@wrist_show_left.png"
    assert expected_path in worker.saved
    assert outcome["render_uri"] == f"https://cdn.test/{expected_path}"
    assert outcome["result"]["watch_render_uri"] == f"https://cdn.test/{expected_path}"
    assert outcome["result"]["render_mode"] == "qwen_multiref_edit"
    assert outcome["result"]["seam_check"] is True
    assert outcome["result"]["attempts"] == 1
    assert outcome["result"]["watch_layer_uri"] == (
        "https://cdn.test/watch_assets/auth_u1/w1@wrist_show_left_layer.png"
    )
    assert worker.supa.markers == [
        ("watch_auth_u1_w1_wrist_show_left", f"https://cdn.test/{expected_path}")
    ]


def test_watch_render_rejects_noop_bare_wrist_and_isolates_debug_path() -> None:
    base = _person_rgb()
    plate_rgb, _ = _watch_photo_rgb()
    perc = _person_perc()

    worker = FakeWorker(
        images={
            "https://cdn.test/base.png": base,
            "https://cdn.test/plate.png": plate_rgb,
        }
    )
    worker.perception = perc
    seen_seeds: list[int] = []
    seen_prompts: list[str] = []

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        seen_seeds.append(seed)
        seen_prompts.append(prompt)
        # No-op: identical bare wrist every time
        return np.array(base, copy=True)

    worker.track1_qwen = type(
        "FakeQwen",
        (),
        {
            "_run_multiref_edit": staticmethod(fake_edit),
            "identity_cosine": staticmethod(lambda _b, _o: 0.95),
            "debug_flags": {},
            "_loaded_quant_mode": "int8",
        },
    )()

    outcome = watch_render.run_watch_render(
        worker,
        "job-wr-noop",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "watch_id": "w_noop",
            "watch_plate_uri": "https://cdn.test/plate.png",
            "base_avatar_uri": "https://cdn.test/base.png",
            "pose_id": "wrist_show",
            "wrist": "left",
            "seam_check": True,
            "seed": 42,
        },
    )
    assert outcome["status"] == "failed"
    assert outcome["stage"] == "failed_seam_check"
    assert outcome["error"] == "WATCH_SEAM_CHECK_FAILED"
    assert outcome["render_uri"] is None
    assert outcome["result"]["attempts"] == 2
    assert seen_seeds == [42, 42 + watch_render.WATCH_RENDER_SEAM_RETRY_SEED_OFFSET]
    assert "must be clearly visible" in seen_prompts[1].lower()
    # Debug image ONLY under jobs/{job_id}/, NEVER under watch_assets/
    assert list(worker.saved.keys()) == ["jobs/job-wr-noop/watch_seam_failed_w_noop_left.png"]
    assert not any(k.startswith("watch_assets/") for k in worker.saved)
    assert not worker.supa.markers


def test_watch_render_retries_once_on_seam_fail_and_passes() -> None:
    base = _person_rgb()
    plate_rgb, _ = _watch_photo_rgb()
    perc = _person_perc()
    good_out = _apply_localized_watch_band(base, perc, wrist="left")

    worker = FakeWorker(
        images={
            "https://cdn.test/base.png": base,
            "https://cdn.test/plate.png": plate_rgb,
        }
    )
    worker.perception = perc
    seen_seeds: list[int] = []

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        seen_seeds.append(seed)
        if len(seen_seeds) == 1:
            return np.array(base, copy=True)  # attempt 1 fails wrist_roi_presence
        return good_out  # attempt 2 places watch cleanly at wrist

    worker.track1_qwen = type(
        "FakeQwen",
        (),
        {
            "_run_multiref_edit": staticmethod(fake_edit),
            "identity_cosine": staticmethod(lambda _b, _o: 0.90),
            "debug_flags": {},
            "_loaded_quant_mode": "int8",
        },
    )()

    outcome = watch_render.run_watch_render(
        worker,
        "job-wr-retry-ok",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "watch_id": "w_retry",
            "watch_plate_uri": "https://cdn.test/plate.png",
            "base_avatar_uri": "https://cdn.test/base.png",
            "pose_id": "wrist_show",
            "wrist": "left",
            "seam_check": True,
            "seed": 50,
        },
    )
    assert outcome["status"] == "complete"
    assert outcome["result"]["seam_check"] is True
    assert outcome["result"]["attempts"] == 2
    assert seen_seeds == [50, 50 + watch_render.WATCH_RENDER_SEAM_RETRY_SEED_OFFSET]
    assert "watch_assets/auth_u1/w_retry@wrist_show_left.png" in worker.saved


# --- 4. Engine admission, GC, autoscaler, z-index ---------------------------


def test_engine_watch_admission_auth_validation_and_idempotency() -> None:
    from fastapi.testclient import TestClient
    from approach2_engine.app import create_app

    app = create_app()
    client = TestClient(app)

    # 403 on non-auth refs
    for bad_ref in ("", "u1", "subj_123", "anon_1", "auth_"):
        r_plate = client.post(
            "/v2/avatar/av_1/watches/plate",
            json={
                "user_ref": bad_ref,
                "avatar_id": "av_1",
                "watch_id": "w1",
                "source_image_uri": "https://cdn.test/raw.jpg",
            },
        )
        assert r_plate.status_code == 403
        assert "WATCH_SEGMENT_AUTH_REQUIRED" in r_plate.text

        r_render = client.post(
            "/v2/avatar/av_1/watches/render",
            json={
                "user_ref": bad_ref,
                "avatar_id": "av_1",
                "watch_id": "w1",
                "watch_plate_uri": "https://cdn.test/plate.png",
                "base_avatar_uri": "https://cdn.test/base.png",
            },
        )
        assert r_render.status_code == 403
        assert "WATCH_RENDER_AUTH_REQUIRED" in r_render.text

    # 422 on unknown style / pose / blank URI
    assert (
        client.post(
            "/v2/avatar/av_1/watches/plate",
            json={
                "user_ref": "auth_u1",
                "avatar_id": "av_1",
                "watch_id": "w1",
                "source_image_uri": "",
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v2/avatar/av_1/watches/plate",
            json={
                "user_ref": "auth_u1",
                "avatar_id": "av_1",
                "watch_id": "w1",
                "source_image_uri": "https://cdn.test/raw.jpg",
                "watch_style_id": "unknown_watch_style",
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v2/avatar/av_1/watches/render",
            json={
                "user_ref": "auth_u1",
                "avatar_id": "av_1",
                "watch_id": "w1",
                "watch_plate_uri": "https://cdn.test/plate.png",
                "base_avatar_uri": "https://cdn.test/base.png",
                "pose_id": "not_a_pose",
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v2/avatar/av_1/watches/render",
            json={
                "user_ref": "auth_u1",
                "avatar_id": "av_1",
                "watch_id": "w1",
                "watch_plate_uri": "https://cdn.test/plate.png",
                "base_avatar_uri": "https://cdn.test/base.png",
                "pose_id": "wrist_show",
                "watch_style_id": "bad_style",
            },
        ).status_code
        == 422
    )

    # 200 + idempotent reuse for plate
    plate_body = {
        "user_ref": "auth_u1",
        "avatar_id": "av_auth_u1_mode3a",
        "watch_id": "w_idem",
        "source_image_uri": "https://cdn.test/raw.jpg",
        "watch_style_id": "diver_steel",
    }
    p1 = client.post("/v2/avatar/av_auth_u1_mode3a/watches/plate", json=plate_body)
    p2 = client.post("/v2/avatar/av_auth_u1_mode3a/watches/plate", json=plate_body)
    assert p1.status_code == 200 and p2.status_code == 200
    assert p1.json()["job_id"] == p2.json()["job_id"]
    assert p1.json()["estimated_sec"] == 90

    # 200 + idempotent reuse for render
    render_body = {
        "user_ref": "auth_u1",
        "avatar_id": "av_auth_u1_mode3a",
        "watch_id": "w_idem",
        "watch_plate_uri": "r2://ai-wardrobe/watch_assets/auth_u1/w_idem/plate.png",
        "base_avatar_uri": "r2://ai-wardrobe/captures/auth_u1/poses/wrist_show/avatar_pose.png",
        "pose_id": "wrist_show",
        "wrist": "left",
        "watch_style_id": "diver_steel",
    }
    r1 = client.post("/v2/avatar/av_auth_u1_mode3a/watches/render", json=render_body)
    r2 = client.post("/v2/avatar/av_auth_u1_mode3a/watches/render", json=render_body)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["job_id"] == r2.json()["job_id"]
    assert r1.json()["pose_id"] == "wrist_show"
    assert r1.json()["wrist"] == "left"


def test_engine_watch_admission_r2_fallback_substitution() -> None:
    from fastapi.testclient import TestClient
    from approach2_engine.app import create_app

    app = create_app()
    store = app.state.store

    class FakeR2:
        is_configured = True
        bucket = "ai-wardrobe"

        def head_object(self, key: str):
            if key in (
                "watch_assets/auth_u1/w1/plate.png",
                "captures/auth_u1/poses/wrist_show/avatar_pose.png",
            ):
                return {"content_length": 42000}
            return None

        def canonical_uri(self, key: str) -> str:
            return f"r2://{self.bucket}/{key.lstrip('/')}"

    store.r2 = FakeR2()
    client = TestClient(app)

    r = client.post(
        "/v2/avatar/av_auth_u1_mode3a/watches/render",
        json={
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "subject_id": "auth_u1",
            "watch_id": "w1",
            "watch_plate_uri": "r2://ai-wardrobe/captures/auth_u1/stale_plate.png",
            "base_avatar_uri": "r2://ai-wardrobe/captures/auth_u1/stale_pose.png",
            "pose_id": "wrist_show",
            "wrist": "left",
        },
    )
    assert r.status_code == 200
    job = store.get_job(r.json()["job_id"])
    assert job is not None
    assert job["payload"]["watch_plate_uri"] == "r2://ai-wardrobe/watch_assets/auth_u1/w1/plate.png"
    assert (
        job["payload"]["base_avatar_uri"]
        == "r2://ai-wardrobe/captures/auth_u1/poses/wrist_show/avatar_pose.png"
    )


def test_storage_gc_protects_watch_assets_and_raw_captures() -> None:
    from approach2_engine.storage_gc import PROTECTED_PREFIXES, _is_protected_orphan_path

    assert "watch_assets/" in PROTECTED_PREFIXES
    assert _is_protected_orphan_path("watch_assets/auth_u1/w1/plate.png")
    assert _is_protected_orphan_path("watch_assets/auth_u1/w1@wrist_show_left.png")
    assert _is_protected_orphan_path("captures/auth_u1/watch_raw_w1.jpg")
    # Non-auth raw captures remain sweepable
    assert not _is_protected_orphan_path("captures/subj_anon_1/watch_raw_w1.jpg")


def test_autoscaler_routes_watch_render_to_compliant_48gb_ladder() -> None:
    from approach2_engine.autoscaler import (
        GPU_A100_80,
        GPU_A40,
        MOSAIC_FREE_L40_JOB_TYPES,
        POSE_GPU_LADDER,
        WATCH_L40_JOB_TYPES,
        _render_gpu_compliant,
        choose_gpu_for_pending,
    )

    assert "watch_render" in WATCH_L40_JOB_TYPES
    assert "watch_render" in MOSAIC_FREE_L40_JOB_TYPES
    assert choose_gpu_for_pending([{"job_type": "watch_render", "engine": "track1_qwen"}]) == GPU_A40
    for gpu_id in POSE_GPU_LADDER:
        assert _render_gpu_compliant(gpu_id)
    assert not _render_gpu_compliant(GPU_A100_80)


def test_zindex_compiler_watch_slot_z45() -> None:
    assert DEFAULT_SLOT_Z["watch"] == 45
    plan = compile_outfit_plan(
        "o_watch",
        [
            {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
            {"garment_id": "w_1", "slot": "watch", "z_index": 45, "size": "OS"},
        ],
    )
    assert [p.slot for p in plan.passes] == ["inner_top"]


def test_watch_render_missing_wrist_keypoint_fails_seam_explicitly() -> None:
    base = _person_rgb()
    plate_rgb, _ = _watch_photo_rgb()
    perc_no_wrist = _person_perc(with_wrists=False)

    worker = FakeWorker(
        images={
            "https://cdn.test/base.png": base,
            "https://cdn.test/plate.png": plate_rgb,
        }
    )
    worker.perception = perc_no_wrist
    worker.track1_qwen = type(
        "FakeQwen",
        (),
        {
            "_run_multiref_edit": staticmethod(
                lambda imgs, prompt, *, seed=42, width=1024, height=1024: np.array(base, copy=True)
            ),
            "debug_flags": {},
        },
    )()

    outcome = watch_render.run_watch_render(
        worker,
        "job-no-wrist",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "watch_id": "w_nowrist",
            "watch_plate_uri": "https://cdn.test/plate.png",
            "base_avatar_uri": "https://cdn.test/base.png",
            "pose_id": "wrist_show",
            "wrist": "left",
        },
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "WATCH_SEAM_CHECK_FAILED"
    assert outcome["result"]["seam_vector"]["wrist_keypoint_available"] is False
    assert all(k.startswith("jobs/job-no-wrist/") for k in worker.saved)


def test_watch_prompt_case_mm_bands_and_sleeve_cuff_clause() -> None:
    p_small = watch_render._watch_prompt(wrist="left", case_mm=34.0, sleeve_near_wrist=False)
    p_std = watch_render._watch_prompt(
        wrist="left", case_mm=40.0, sleeve_near_wrist=True, cuff_policy="roll_limit"
    )
    p_big = watch_render._watch_prompt(wrist="right", case_mm=46.0, sleeve_near_wrist=False)
    # v111 strict_sleeve (default): cuff is LOCKED as Picture 1 (no tuck clause)
    p_locked = watch_render._watch_prompt(wrist="left", case_mm=40.0, sleeve_near_wrist=True)
    assert "~55%" in p_small
    assert "~65%" in p_std
    assert "tuck the sleeve cuff edge" in p_std.lower()
    assert "~75%" in p_big
    assert "right wrist" in p_big.lower()
    assert "do not roll, tuck, shorten, push up, or reposition" in p_locked.lower()
    assert "tuck the sleeve cuff edge" not in p_locked.lower()
    assert "exact picture-1 position" in p_locked.lower()


def test_engine_wrist_show_pose_on_demand_and_excluded_from_p1_fanout() -> None:
    from fastapi.testclient import TestClient
    from approach2_engine.app import create_app

    app = create_app()
    store = app.state.store
    fanout = app.state.fanout

    # Seed subject + neutral avatar
    store.save_subject(
        "auth_u1",
        {
            "avatar_id": "av_auth_u1_mode3a",
            "avatar_preview_uri": "r2://ai-wardrobe/captures/auth_u1/avatar.png",
        },
    )
    av_job = store.enqueue_job(
        job_type="avatar",
        payload={"avatar_id": "av_auth_u1_mode3a", "subject_id": "auth_u1"},
    )
    av_job = store.update_job(
        str(av_job["id"]),
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": "r2://ai-wardrobe/captures/auth_u1/avatar.png",
            "result": {"avatar_id": "av_auth_u1_mode3a"},
        },
    )
    fanout_res = fanout.on_avatar_complete(av_job)
    enqueued_poses = {j["payload"]["pose_id"] for j in fanout_res["enqueued"]}
    assert enqueued_poses == {"three_quarter_turn", "hand_on_hip"}
    assert "wrist_show" not in enqueued_poses

    # On-demand POST /v2/avatar/{id}/poses/wrist_show still works
    client = TestClient(app)
    resp = client.post("/v2/avatar/av_auth_u1_mode3a/poses/wrist_show")
    assert resp.status_code == 200
    body = resp.json()
    assert body["pose_id"] == "wrist_show"
    assert body["job_id"]



# --- v110 seam-gate recalibration (hair v103 remap) --------------------------


def _v110_seam_values(
    base: np.ndarray,
    out: np.ndarray,
    perc: "FakePerc",
) -> Dict[str, float]:
    seam = watch_render._run_wrist_seam_check(
        None, base, out, perc, wrist="left", pose_spec=None
    )
    return {c["name"]: c["value"] for c in seam["checks"]}


def test_seam_gate_v110_good_render_passes_with_global_reencode_noise() -> None:
    """v110 remap: a coherent int8 render with whole-frame re-encode noise
    (hair v103 failure mode) now PASSES the local spatial checks."""
    base = _person_rgb()
    perc = _person_perc()
    out = _apply_localized_watch_band(base, perc, wrist="left")
    # Add global re-encode noise across the whole frame (background + body)
    noise = np.full_like(base, (238, 240, 243))
    noise[...] = np.clip(
        base.astype(np.int16) + np.random.default_rng(7).integers(-6, 7, base.shape),
        0, 255,
    ).astype(np.uint8)
    noisy = np.array(noise, copy=True)
    anchor = watch_render._resolve_wrist_anchor(perc, "left", base.shape[0])
    cx, cy, radius, _ = anchor
    yy, xx = np.ogrid[: base.shape[0], : base.shape[1]]
    watch_spot = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.65 * radius) ** 2
    noisy[watch_spot] = (230, 200, 70)
    vals = _v110_seam_values(base, noisy, perc)
    seam = watch_render._run_wrist_seam_check(
        None, base, noisy, perc, wrist="left", pose_spec=None
    )
    assert seam["pass"] is True, vals
    assert vals["wrist_roi_presence"] >= watch_render.WATCH_MIN_WRIST_ROI_DELTA
    assert vals["wrist_cuff_continuity"] <= watch_render.WATCH_SEAM_MAX_CUFF_DELTA_MEAN
    assert vals["non_wrist_body_preservation"] <= watch_render.WATCH_SEAM_MAX_BG_DELTA_MEAN


def test_seam_gate_v110_bg_shift_does_not_fail_body_check() -> None:
    """hair-v103 lesson: background re-rendering (white -> studio gray) must not
    fail the preservation check (v110 measures OUTSIDE the person's matte)."""
    base = _person_rgb()
    perc = _person_perc()
    out = _apply_localized_watch_band(base, perc, wrist="left")
    # Repaint the backdrop ONLY (outside the matte) at studio-gray
    bg_only = np.array(out, copy=True)
    backdrop = perc.foreground_matte <= 0.5
    bg_only[backdrop] = (226, 229, 234)  # ~5/255 shift everywhere outside fg
    vals = _v110_seam_values(base, bg_only, perc)
    # wrist watch band still paints inside fg (matte zone), bg shift must not break the gate
    seam = watch_render._run_wrist_seam_check(
        None, base, bg_only, perc, wrist="left", pose_spec=None
    )
    assert seam["pass"] is True, vals


def test_seam_gate_v110_mosaic_frame_rejected_by_outside_fg_metric() -> None:
    """Real failure class (a003 diagnostic): nf4_safe_all whole-frame pebble
    mosaic must be REJECTED by the outside-foreground metric (0.24 in corpus)."""
    base = _person_rgb()
    perc = _person_perc()
    mosaic = np.asarray(
        (np.random.default_rng(3).integers(0, 255, base.shape)),
        dtype=np.uint8,
    )
    mosaic[perc.foreground_matte > 0.5] = base[perc.foreground_matte > 0.5]
    vals = _v110_seam_values(base, mosaic, perc)
    assert vals["non_wrist_body_preservation"] > watch_render.WATCH_SEAM_MAX_BG_DELTA_MEAN
    seam = watch_render._run_wrist_seam_check(
        None, base, mosaic, perc, wrist="left", pose_spec=None
    )
    assert seam["pass"] is False


def test_seam_gate_v110_identity_threshold_unchanged() -> None:
    """identity_arcface was NOT loosened in the v110 recalibration."""
    assert watch_render.WATCH_SEAM_MIN_IDENTITY_COSINE == 0.65
    base = _person_rgb()
    perc = _person_perc()
    out = _apply_localized_watch_band(base, perc, wrist="left")
    engine = type("E", (), {"identity_cosine": staticmethod(lambda b, o: 0.55)})()
    seam = watch_render._run_wrist_seam_check(
        engine, base, out, perc, wrist="left", pose_spec=None
    )
    assert seam["pass"] is False  # 0.55 < 0.65 -> still rejected
    by_n = {c["name"]: c for c in seam["checks"]}
    assert by_n["identity_arcface"]["min"] == 0.65


# --- v111 zone-split cuff gate (J design (b) + geometric roll-limit) ---------


def _v111_geometry(perc: FakePerc) -> Tuple[Tuple[float, float], Tuple[float, float], int]:
    wrist_pt = perc.keypoints["left_wrist"]
    elbow_pt = perc.keypoints["left_elbow"]
    radius = watch_render._resolve_wrist_anchor(perc, "left", 512)[2]
    return wrist_pt, elbow_pt, radius


def _fabric_pm(
    shape: Tuple[int, int],
    wrist_pt: Tuple[float, float],
    elbow_pt: Tuple[float, float],
    fabric_from_t: float,
    radius: float,
    cls: int = 4,
) -> np.ndarray:
    """SegFormer-style parsing map with upper-clothes fabric along the
    wrist->elbow corridor starting at axial offset `fabric_from_t` (px)."""
    h, w = shape
    wx, wy = wrist_pt
    ex, ey = elbow_pt
    ax, ay = ex - wx, ey - wy
    L = float(np.hypot(ax, ay))
    ux, uy = ax / L, ay / L
    max_t = int(L * watch_render.WATCH_ROLL_MAX_PROXIMAL_FRAC)
    half = max(8.0, 0.6 * radius)
    yy, xx = np.ogrid[:h, :w]
    t = (xx - wx) * ux + (yy - wy) * uy
    p = np.abs((xx - wx) * uy - (yy - wy) * ux)
    pm = np.zeros((h, w), dtype=np.uint8)
    pm[(t >= fabric_from_t) & (t <= max_t) & (p <= half)] = cls
    return pm


def _v111_percs(
    roll_px: float, out_body: float = 440.0
) -> Tuple[np.ndarray, FakePerc, FakePerc, int]:
    """Base + render-side perception pair: base cuff covers the whole corridor
    (roll 0); the render's cuff line receded `roll_px` px."""
    base = _person_rgb()
    perc = _person_perc()
    wrist_pt, elbow_pt, radius = _v111_geometry(perc)
    perc.parsing_map = _fabric_pm((512, 384), wrist_pt, elbow_pt, -12.0, radius)
    perc_out = FakePerc(
        foreground_matte=perc.foreground_matte,
        keypoints=perc.keypoints,
        body_height_px=out_body,
        parsing_map=_fabric_pm((512, 384), wrist_pt, elbow_pt, -12.0 + roll_px, radius),
    )
    return base, perc, perc_out, radius


def test_cuff_roll_cm_measures_displacement_along_forearm_axis() -> None:
    base, perc, perc_out, radius = _v111_percs(6.0)
    anchor = watch_render._resolve_wrist_anchor(perc, "left", 512)
    roll = watch_render._measure_cuff_roll_cm(perc, perc_out, anchor, (512, 384), "left")
    # base ppcm = 440/175; 6px / 2.514 = 2.39cm (base roll = 0)
    assert roll is not None
    assert abs(roll - 2.39) < 0.15


def test_seam_gate_v111_roll_boundary_3cm_exact_pass_just_beyond_fail() -> None:
    base, perc, perc_out, _ = _v111_percs(9.0, out_body=525.0)  # 9px / 3.0 ppcm = 3.0cm
    out = _apply_localized_watch_band(base, perc, wrist="left")
    seam = watch_render._run_wrist_seam_check(
        None, base, out, perc, wrist="left", pose_spec=None,
        cuff_policy="roll_limit", perc_out=perc_out,
    )
    by_n = {c["name"]: c for c in seam["checks"]}
    assert seam["pass"] is True
    assert abs(by_n["cuff_roll_cm"]["value"] - 3.0) < 0.05

    # just beyond the cap: 12px / 3.0 ppcm = 4.0cm -> FAIL
    base2, perc2, perc_out2, _ = _v111_percs(12.0, out_body=525.0)
    out2 = _apply_localized_watch_band(base2, perc2, wrist="left")
    seam2 = watch_render._run_wrist_seam_check(
        None, base2, out2, perc2, wrist="left", pose_spec=None,
        cuff_policy="roll_limit", perc_out=perc_out2,
    )
    by_n2 = {c["name"]: c for c in seam2["checks"]}
    assert seam2["pass"] is False
    assert by_n2["cuff_roll_cm"]["value"] > 3.0


def test_seam_gate_v111_edit_zone_masking_invariance_vs_strict() -> None:
    """(b)-invariance: a heavy ΔRGB confined to the AUTHORIZED edit zone must
    not fail the remaining-annulus cuff metric under roll_limit — while the
    SAME render under strict_sleeve (full annulus, no authorized zone) fails."""
    base, perc, perc_out, _ = _v111_percs(6.0)
    out = _apply_localized_watch_band(base, perc, wrist="left")
    cx, cy, radius, _ = watch_render._resolve_wrist_anchor(perc, "left", 512)
    yy, xx = np.ogrid[:512, :384]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    edit_annulus = (d2 > radius ** 2) & (
        d2 <= (watch_render.WATCH_CUFF_EDIT_ZONE_OUTER * radius) ** 2
    )
    painted = np.array(out, copy=True)
    painted[edit_annulus & (perc.foreground_matte > 0.5)] = (255, 0, 0)

    seam_split = watch_render._run_wrist_seam_check(
        None, base, painted, perc, wrist="left", pose_spec=None,
        cuff_policy="roll_limit", perc_out=perc_out,
    )
    by_split = {c["name"]: c for c in seam_split["checks"]}
    assert seam_split["pass"] is True
    assert by_split["wrist_cuff_continuity"]["zone"] == "remaining_annulus"

    seam_strict = watch_render._run_wrist_seam_check(
        None, base, painted, perc, wrist="left", pose_spec=None,
        cuff_policy="strict_sleeve",
    )
    assert seam_strict["pass"] is False
    by_strict = {c["name"]: c for c in seam_strict["checks"]}
    assert by_strict["wrist_cuff_continuity"]["zone"] == "full_annulus"
    assert by_strict["wrist_cuff_continuity"]["value"] > watch_render.WATCH_SEAM_MAX_CUFF_DELTA_MEAN


def test_seam_gate_v111_mosaic_still_rejected_under_roll_limit() -> None:
    base, perc, perc_out, _ = _v111_percs(6.0)
    mosaic = np.asarray(
        np.random.default_rng(5).integers(0, 255, base.shape), dtype=np.uint8
    )
    mosaic[perc.foreground_matte > 0.5] = base[perc.foreground_matte > 0.5]
    seam = watch_render._run_wrist_seam_check(
        None, base, mosaic, perc, wrist="left", pose_spec=None,
        cuff_policy="roll_limit", perc_out=perc_out,
    )
    assert seam["pass"] is False
    by_n = {c["name"]: c for c in seam["checks"]}
    assert (
        by_n["non_wrist_body_preservation"]["value"]
        > watch_render.WATCH_SEAM_MAX_BG_DELTA_MEAN
    )


def test_seam_gate_v111_roll_measurement_fallback_full_annulus() -> None:
    """J clause 3: measurement unavailable -> strict-sleeve full-annulus gate
    with an explicit cuff_policy_note; never a silent relaxation."""
    base, perc, perc_out, _ = _v111_percs(6.0)
    perc_out.parsing_map = None
    out = _apply_localized_watch_band(base, perc, wrist="left")
    seam = watch_render._run_wrist_seam_check(
        None, base, out, perc, wrist="left", pose_spec=None,
        cuff_policy="roll_limit", perc_out=perc_out,
    )
    by_n = {c["name"]: c for c in seam["checks"]}
    assert seam["pass"] is True  # unchanged strict behavior over full annulus
    assert by_n["wrist_cuff_continuity"]["zone"] == "full_annulus"
    assert "cuff_roll_cm" not in by_n
    notes = [c for c in seam["checks"] if c.get("name") == "cuff_policy_note"]
    assert notes and "strict_sleeve" in notes[0]["value"]


def test_cuff_policy_default_strict_sleeve_and_env_override(monkeypatch) -> None:
    monkeypatch.delenv("WATCH_CUFF_POLICY", raising=False)
    assert watch_render._effective_cuff_policy() == "strict_sleeve"
    monkeypatch.setenv("WATCH_CUFF_POLICY", "roll_limit")
    assert watch_render._effective_cuff_policy() == "roll_limit"
    monkeypatch.setenv("WATCH_CUFF_POLICY", "junk_value")
    assert watch_render._effective_cuff_policy() == "strict_sleeve"


def test_watch_render_roll_limit_policy_end_to_end(monkeypatch) -> None:
    monkeypatch.setenv("WATCH_CUFF_POLICY", "roll_limit")
    base = _person_rgb()
    plate_rgb, plate_matte = _watch_photo_rgb()
    plate_rgba = np.dstack(
        [plate_rgb, (plate_matte * 255).astype(np.uint8)[:, :, None]]
    )
    perc = _person_perc()
    wrist_pt, elbow_pt, radius = _v111_geometry(perc)
    # base + render parse both full-corridor fabric -> measured roll 0 -> PASS
    perc.parsing_map = _fabric_pm((512, 384), wrist_pt, elbow_pt, -12.0, radius)
    rendered = _apply_localized_watch_band(base, perc, wrist="left")

    worker = FakeWorker(
        images={
            "https://cdn.test/base.png": base,
            "https://cdn.test/plate.png": plate_rgba,
        }
    )
    worker.perception = perc

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        return rendered

    worker.track1_qwen = type(
        "FakeQwen",
        (),
        {
            "_run_multiref_edit": staticmethod(fake_edit),
            "identity_cosine": staticmethod(lambda _b, _o: 0.91),
            "debug_flags": {},
            "_loaded_quant_mode": "int8",
        },
    )()

    outcome = watch_render.run_watch_render(
        worker,
        "job-wr-roll",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1_mode3a",
            "watch_id": "w_roll",
            "watch_plate_uri": "https://cdn.test/plate.png",
            "base_avatar_uri": "https://cdn.test/base.png",
            "pose_id": "wrist_show",
            "wrist": "left",
            "seam_check": True,
        },
    )
    assert outcome["status"] == "complete"
    assert outcome["result"]["seam_check"] is True
    checks = (outcome["inter_pass_qa"]["watch_seam"]["checks"]) if outcome.get("inter_pass_qa") else []
    by_n = {c["name"]: c for c in checks}
    assert by_n["wrist_cuff_continuity"]["zone"] == "remaining_annulus"
    assert "cuff_roll_cm" in by_n
    # roll_limit + sleeve detected -> the authorized ~2cm tuck clause is present
    # (the gate relies on it; strict path would instead LOCK the cuff)
