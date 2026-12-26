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
    app_locked_ids = [
        "buzz",
        "crop_fade",
        "curtains",
        "man_bun_long",
        "textured_quiff",
        "waves",
    ]
    assert sorted(hair_styles.HAIRSTYLES.keys()) == sorted(app_locked_ids)
    for sid in app_locked_ids:
        style = hair_styles.resolve_style(sid)
        assert style is not None and style.get("definition")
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
            "avatar_id": "av_u1_mode3a",
            "subject_id": "u1",
            "source_image_uri": "https://cdn.test/me.jpg",
            "outputs": {
                "head_plate_uri": "plates/av_u1_mode3a/head.png",
                "body_plate_uri": "plates/av_u1_mode3a/body.png",
            },
        },
    )
    assert outcome["status"] == "complete"
    plates = outcome["result"]["plates"]
    # app hairSegmentation reads these two keys
    assert "https://cdn.test/plates/av_u1_mode3a/head.png" == plates["head_plate_uri"]
    assert "https://cdn.test/plates/av_u1_mode3a/body.png" == plates["body_plate_uri"]
    assert "plates/av_u1_mode3a/head.png" in saved
    assert "plates/av_u1_mode3a/body.png" in saved


def test_segmentation_job_missing_source_fails_clean():
    worker = FakeWorker()
    outcome = hair_render.run_avatar_plate_segmentation(
        worker, "job-2", {"avatar_id": "av_x", "subject_id": "", "source_image_uri": ""}
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "SEGMENT_MISSING_SOURCE_IMAGE"


# --- head_render ---------------------------------------------------------


def test_head_render_prompt_and_seam_pass():
    rgb = _person_rgb()
    worker = FakeWorker(images={"https://cdn.test/base.png": rgb})
    worker.perception = _person_perc()
    calls = {}

    def fake_edit(images, prompt, *, seed=42, width=1024, height=1024):
        calls["prompt"] = prompt
        calls["refs"] = len(images)
        # return the base itself -> identity cos 1.0 (mocked path below)
        return np.array(images[0], dtype=np.uint8)

    worker.track1_qwen = type("T", (), {"_run_multiref_edit": staticmethod(fake_edit)})()
    saved: dict = {}
    worker._save_and_upload_png_at_path = lambda arr, job_id, fname, remote_path: _stub_upload(saved, remote_path)
    outcome = hair_render.run_head_render(
        worker,
        "job-3",
        {
            "user_ref": "u1",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "buzz",
            "hair_color": "platinum",
            "seam_check": True,
        },
    )
    assert outcome["status"] == "complete"
    assert "guard length" in calls["prompt"]  # buzz's locked definition
    assert calls["refs"] == 1
    res = outcome["result"]
    assert res["seam_check"] is True
    assert res["head_plate_uri"].endswith(".png")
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
    outcome = hair_render.run_head_render(
        worker,
        "job-4",
        {
            "user_ref": "u1",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "waves",
            "hair_color": "black",
            "seam_check": True,
        },
    )
    assert outcome["status"] == "failed"
    assert outcome["error"] == "SEAM_CHECK_FAILED"


def test_head_render_unknown_style_fails_clean():
    worker = FakeWorker()
    outcome = hair_render.run_head_render(
        worker,
        "job-5",
        {
            "user_ref": "u1",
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
            "user_ref": "user 9",
            "avatar_id": "av_u1_mode3a",
            "base_head_plate_uri": "https://cdn.test/base.png",
            "hairstyle_id": "crop_fade",
            "hair_color": "chestnut",
            "seam_check": False,
        },
    )
    assert outcome["status"] == "complete"
    keys = [m[0] for m in worker.supa.markers]
    assert keys and keys[0].startswith("hair_user 9_crop_fade_chestnut")
