"""Hair v1.2 worker handler tests — CPU-only, mocked providers.

Covers:
  - job contracts (payloads the app sends; result keys the app reads)
  - plate segmentation split logic on synthetic anatomy
  - head_render prompt + seam gate + seam-fail semantics (no live GPU calls:
    track1_qwen._run_multiref_edit is monkeypatched)
  - catalog resolver matches the app's locked style ids
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from approach2_worker import hair_render, hair_styles


# --- fakes ------------------------------------------------------------------

@dataclass
class FakePerc:
    foreground_matte: np.ndarray
    keypoints: Dict[str, Tuple[float, float]]
    face_bbox: Optional[Tuple[float, float, float, float]] = None


class FakeSupa:
    def __init__(self):
        self.uploads: Dict[str, str] = {}
        self.markers = []

    def download_bytes(self, url: str) -> bytes:
        import io

        buf = io.BytesIO()
        Image.fromarray(self.images[url]).save(buf, format="PNG")
        return buf.getvalue()

    def record_marker(self, key: str, uri: str) -> None:
        self.markers.append((key, uri))


try:
    from PIL import Image
except ImportError:  # pragma: no cover
    raise SystemExit("PIL required")


class FakeWorker:
    def __init__(self, images: Optional[Dict[str, np.ndarray]] = None):
        self.supa = FakeSupa()
        self.supa.images = images or {}
        self.saved: Dict[str, str] = {}
        self.perception = None
        self.track1_qwen = None

    def _emit_job_stage(self, job_id: str, stage: str) -> None:
        pass

    def _save_and_upload_png_at_path(
        self, rgb: np.ndarray, job_id: str, filename: str, remote_path: str
    ) -> str:
        self.saved[remote_path] = rgb
        return f"https://cdn.test/{remote_path}"


def _stub_upload(saved: dict, remote_path: str) -> str:
    saved[remote_path] = 1
    return f"https://cdn.test/{remote_path}"


def _person_rgb(h: int = 200, w: int = 120) -> np.ndarray:
    """Synthetic person: face top-third, torso bottom, distinctive halves."""
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[: h // 3] = (220, 180, 160)  # head
    rgb[h // 3 :] = (40, 60, 160)  # body
    return rgb


def _person_perc(h: int = 200, w: int = 120) -> FakePerc:
    matte = np.zeros((h, w), dtype=np.float32)
    matte[h // 5 : h - 5, w // 4 : 3 * w // 4] = 1.0
    kps = {
        "left_shoulder": (w * 0.30, h * 0.42),
        "right_shoulder": (w * 0.70, h * 0.42),
        "nose": (w * 0.5, h * 0.14),
    }
    return FakePerc(foreground_matte=matte, keypoints=kps, face_bbox=(30.0, 8.0, 90.0, 60.0))


# --- catalog resolver --------------------------------------------------------


def test_catalog_resolver_matches_app_locked_ids():
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    feature_catalog = json.loads(
        (repo_root / "features" / "hairstyles" / "hairstyle_catalog.json").read_text(encoding="utf-8")
    )
    asset_catalog = json.loads(
        (repo_root / "assets" / "catalog" / "hairstyle_catalog.json").read_text(encoding="utf-8")
    )
    assert asset_catalog == feature_catalog

    json_styles = feature_catalog["styles"]
    assert len(json_styles) == 25
    json_ids = [s["id"] for s in json_styles]

    assert list(hair_styles.HAIRSTYLES.keys()) == json_ids
    assert sorted(hair_render.STYLE_PROMPT_TUNING.keys()) == sorted(json_ids)

    for entry in json_styles:
        sid = entry["id"]
        style = hair_styles.resolve_style(sid)
        assert style is not None
        assert style["id"] == sid
        assert style["name"] == entry["name"]
        assert style["definition"] == entry["definition"]
        assert "primary_exemplar" not in style

    for retired in ("buzz", "crop_fade", "man_bun_long", "textured_quiff", "waves"):
        assert hair_styles.resolve_style(retired) is None
    assert hair_styles.resolve_style("nonexistent_lane") is None


def test_palette_is_natural_8():
    assert sorted(hair_render.COLOR_PROMPT.keys()) == sorted(hair_styles.PALETTE)


# --- segmentation --------------------------------------------------------


def test_split_plates_contract():
    rgb = _person_rgb()
    perc = _person_perc()
    head, body, meta = hair_render._split_plates(rgb, perc)
    assert head is not None and body is not None
    h, w = rgb.shape[:2]
    split_y = meta["split_y"]
    # split between chin (bbox bottom 60) and shoulder (0.42*h = 84)
    assert 55 <= split_y <= 90
    # head plate covers rows above split; body below
    assert head.shape[0] > 0 and body.shape[0] > 0
    assert meta["head_width_px"] == (3 * w // 4 - w // 4)
    # 4th channel = alpha present on both plates
    assert head.shape[2] == 4 and body.shape[2] == 4


def test_segmentation_job_success_contract():
    rgb = _person_rgb()
    worker = FakeWorker(images={"https://cdn.test/me.jpg": rgb})
    worker.perception = _person_perc()
    saved = {}
    worker._save_and_upload_png_at_path = lambda rgb_arr, job_id, fname, remote_path: _stub_upload(saved, remote_path)
    outcome = hair_render.run_avatar_plate_segmentation(
        worker,
        "job-1",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_u1_mode3a",
            "subject_id": "u1",
            "source_image_uri": "https://cdn.test/me.jpg",
            "outputs": {
                "head_plate_uri": "plates/auth_u1/head.png",
                "body_plate_uri": "plates/auth_u1/body.png",
            },
        },
    )
    assert outcome["status"] == "complete"
    plates = outcome["result"]["plates"]
    # app hairSegmentation reads these two keys
    assert "https://cdn.test/plates/auth_u1/head.png" == plates["head_plate_uri"]
    assert "https://cdn.test/plates/auth_u1/body.png" == plates["body_plate_uri"]
    assert "plates/auth_u1/head.png" in saved
    assert "plates/auth_u1/body.png" in saved


def test_segmentation_job_rejects_non_auth_user_ref():
    worker = FakeWorker()
    for bad_ref in ("", "u1", "subj_123", "iclawd", "anon_xyz", "auth_"):
        outcome = hair_render.run_avatar_plate_segmentation(
            worker,
            "job-anon-seg",
            {
                "user_ref": bad_ref,
                "avatar_id": "av_x",
                "subject_id": "subj_123",
                "source_image_uri": "https://cdn.test/me.jpg",
            },
        )
        assert outcome["status"] == "failed"
        assert outcome["error"] == "SEGMENT_AUTH_REQUIRED"


def test_segmentation_job_missing_source_fails_clean():
    worker = FakeWorker()
    outcome = hair_render.run_avatar_plate_segmentation(
        worker, "job-2", {"user_ref": "auth_u1", "avatar_id": "av_x", "subject_id": "", "source_image_uri": ""}
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "SEGMENT_MISSING_SOURCE_IMAGE"


# --- head_render ---------------------------------------------------------


def test_head_render_rejects_non_auth_user_ref():
    worker = FakeWorker()
    for bad_ref in ("", "u1", "subj_123", "iclawd", "anon_xyz", "auth_"):
        outcome = hair_render.run_head_render(
            worker,
            "job-anon-head",
            {
                "user_ref": bad_ref,
                "avatar_id": "av_u1_mode3a",
                "base_head_plate_uri": "https://cdn.test/base.png",
                "hairstyle_id": "high_and_tight",
                "hair_color": "black",
            },
        )
        assert outcome["status"] == "failed"
        assert outcome["error"] == "HEAD_RENDER_AUTH_REQUIRED"


def test_head_render_prompt_and_seam_pass_headshot_only():
    rgb = _person_rgb()
    worker = FakeWorker(images={"https://cdn.test/base.png": rgb, "https://cdn.test/exemplar.jpg": rgb})
    worker.perception = _person_perc()
    calls = {}

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        calls["prompt"] = prompt
        calls["refs"] = len(images)
        calls["ref_mode"] = worker.track1_qwen.debug_flags.get("ref_mode")
        # return the base itself -> identity cos 1.0 (mocked path below)
        return np.array(images[0], dtype=np.uint8)

    worker.track1_qwen = type("T", (), {"_run_multiref_edit": staticmethod(fake_edit), "debug_flags": {}})()
    saved: dict = {}
    worker._save_and_upload_png_at_path = lambda arr, job_id, fname, remote_path: _stub_upload(saved, remote_path)
    outcome = hair_render.run_head_render(
        worker,
        "job-3",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_ref_image_url": "https://cdn.test/exemplar.jpg",  # ignored (exemplars removed)
            "hairstyle_id": "high_and_tight",
            "hair_color": "platinum",
            "seam_check": True,
        },
    )
    assert outcome["status"] == "complete"
    assert "shaved or closely cut sides" in calls["prompt"].lower()
    assert calls["refs"] == 1  # headshot-only conditioning (exemplar ignored)
    assert calls["ref_mode"] == "single"
    res = outcome["result"]
    assert res["seam_check"] is True
    assert res["head_plate_uri"].endswith("hair_plates/auth_u1/high_and_tight@platinum.png")
    assert outcome["render_uri"] == res["head_plate_uri"]


def test_head_render_seam_fail_semantics():
    """Seam-fail = job failed with SEAM_CHECK_FAILED (app keeps previous head)."""
    rgb = _person_rgb()
    # output: totally different neck band -> gate fail
    bad = np.full_like(rgb, 255)
    bad[: rgb.shape[0] // 3] = (10, 250, 10)
    worker = FakeWorker(images={"https://cdn.test/base.png": rgb})

    class BoomPerc:
        foreground_matte = np.zeros(rgb.shape[:2], dtype=np.float32)
        keypoints = {}
        face_bbox = None

    worker.perception = BoomPerc()

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        return bad

    worker.track1_qwen = type("T", (), {"_run_multiref_edit": staticmethod(fake_edit)})()
    saved: dict = {}
    worker._save_and_upload_png_at_path = lambda arr, job_id, fname, remote_path: _stub_upload(saved, remote_path)
    outcome = hair_render.run_head_render(
        worker,
        "job-4",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "surfer_style",
            "hair_color": "black",
            "seam_check": True,
        },
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "SEAM_CHECK_FAILED"
    # Debug output must never create a non-auth hair_plates/_seam_debug/ prefix
    assert not any(k.startswith("hair_plates/_seam_debug/") for k in saved)


def test_long_hair_prompts_lock_framing_and_neckline():
    """Longer catalog styles must lock camera framing and keep neck/shoulders visible."""
    for sid in ("surfer_style", "bro_flow", "long_middle_part", "long_and_textured"):
        style = hair_styles.resolve_style(sid)
        assert style is not None
        prompt = hair_render._hair_prompt(style, "black")
        assert "no zoom-in" in prompt.lower() or "do not zoom in" in prompt.lower()
        assert "neck" in prompt.lower()


def test_head_render_retries_once_on_seam_fail_and_passes():
    """v107 regression: a single seam-check retry with fresh seed rescues a
    borderline drift without relaxing the 0.16 neckline gate."""
    rgb = _person_rgb()
    bad = np.full_like(rgb, 255)
    bad[: rgb.shape[0] // 3] = (10, 250, 10)
    worker = FakeWorker(images={"https://cdn.test/base.png": rgb})
    worker.perception = _person_perc()

    seen_seeds = []

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        seen_seeds.append(seed)
        if len(seen_seeds) == 1:
            return bad
        return np.array(images[0], dtype=np.uint8)

    worker.track1_qwen = type("T", (), {"_run_multiref_edit": staticmethod(fake_edit), "debug_flags": {}})()
    saved: dict = {}
    worker._save_and_upload_png_at_path = lambda arr, job_id, fname, remote_path: _stub_upload(saved, remote_path)
    outcome = hair_render.run_head_render(
        worker,
        "job-retry-pass",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "bro_flow",
            "hair_color": "black",
            "seam_check": True,
        },
    )
    assert outcome["status"] == "complete"
    assert outcome["result"]["seam_check"] is True
    assert outcome["result"]["attempts"] == 2
    assert len(seen_seeds) == 2
    assert seen_seeds[1] == seen_seeds[0] + hair_render.HEAD_RENDER_SEAM_RETRY_SEED_OFFSET


def test_head_render_unknown_style_fails_clean():
    worker = FakeWorker()
    outcome = hair_render.run_head_render(
        worker,
        "job-5",
        {
            "user_ref": "auth_u1",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "mohawk_v9",
            "hair_color": "black",
        },
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "HEAD_RENDER_UNKNOWN_HAIRSTYLE"


def test_head_render_marker_row_written():
    rgb = _person_rgb()
    worker = FakeWorker(images={"https://cdn.test/base.png": rgb})

    class PercOK:
        foreground_matte = _person_perc().foreground_matte
        keypoints = _person_perc().keypoints
        face_bbox = None

    worker.perception = PercOK()
    worker.track1_qwen = type(
        "T",
        (),
        {
            "_run_multiref_edit": staticmethod(
                lambda imgs, prompt, *, seed=42, width=1024, height=1024: np.array(imgs[0])
            )
        },
    )()
    worker._save_and_upload_png_at_path = (
        lambda arr, job_id, fname, remote_path: f"https://cdn.test/{remote_path}"
    )
    outcome = hair_render.run_head_render(
        worker,
        "job-6",
        {
            "user_ref": "auth_user9",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "fade",
            "hair_color": "chestnut",
            "seam_check": False,
        },
    )
    assert outcome["status"] == "complete"
    keys = [m[0] for m in worker.supa.markers]
    assert keys and keys[0].startswith("hair_auth_user9_fade_chestnut")


def test_engine_admission_rejects_non_auth_hair_enqueues():
    from fastapi.testclient import TestClient
    from approach2_engine.app import create_app

    client = TestClient(create_app())
    for bad_ref in ("", "subj_123", "iclawd", "anon_1", "auth_"):
        r_head = client.post(
            "/v2/avatar/av_1/head",
            json={
                "user_ref": bad_ref,
                "avatar_id": "av_1",
                "base_head_plate_uri": "https://cdn.test/base.png",
                "hairstyle_id": "high_and_tight",
                "hair_color": "black",
            },
        )
        assert r_head.status_code == 403
        assert "HEAD_RENDER_AUTH_REQUIRED" in r_head.text

        r_plates = client.post(
            "/v2/avatar/av_1/plates",
            json={
                "user_ref": bad_ref,
                "avatar_id": "av_1",
                "source_image_uri": "https://cdn.test/front.jpg",
            },
        )
        assert r_plates.status_code == 403
        assert "SEGMENT_AUTH_REQUIRED" in r_plates.text


def test_storage_gc_protects_auth_hair_headshot_crops():
    from approach2_engine.storage_gc import _is_protected_orphan_path

    assert _is_protected_orphan_path(
        "captures/auth_15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d/hair_headshot_av_auth_15cea000.jpg"
    )
    assert _is_protected_orphan_path("plates/auth_15cea000/head.png")
    assert _is_protected_orphan_path("hair_plates/auth_15cea000/quiff@dark_brown.png")
    assert _is_protected_orphan_path("worker/a2_worker_bundle_v108.zip")
    # Regular unreferenced anon captures are still eligible for orphan sweep
    assert not _is_protected_orphan_path("captures/subj_anon_123/front.jpg")
    assert not _is_protected_orphan_path("captures/auth_15cea000/trace_123_app_boot.json")


def test_engine_head_admission_substitutes_live_plate_when_base_missing_in_r2():
    from fastapi.testclient import TestClient
    from approach2_engine.app import create_app

    app = create_app()
    store = app.state.store

    class FakeR2:
        is_configured = True
        bucket = "ai-wardrobe"

        def head_object(self, key: str):
            if key == "plates/auth_u1/head.png":
                return {"content_length": 123456}
            return None

        def canonical_uri(self, key: str) -> str:
            return f"r2://{self.bucket}/{key.lstrip('/')}"

    store.r2 = FakeR2()
    client = TestClient(app)
    r = client.post(
        "/v2/avatar/av_auth_u1/head",
        json={
            "user_ref": "auth_u1",
            "avatar_id": "av_auth_u1",
            "base_head_plate_uri": "r2://ai-wardrobe/captures/auth_u1/hair_headshot_av_auth_u1.jpg",
            "hairstyle_id": "quiff",
            "hair_color": "dark_brown",
        },
    )
    assert r.status_code == 200
    jid = r.json()["job_id"]
    job = store.get_job(jid)
    assert job is not None
    assert job["payload"]["base_head_plate_uri"] == "r2://ai-wardrobe/plates/auth_u1/head.png"
