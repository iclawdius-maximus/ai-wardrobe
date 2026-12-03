"""Unit tests for on-model vs flat-lay garment photo type threading (v36).

Covers:
  - normalize_garment_photo_type & resolve_layer_garment_photo_type (model / flat-lay / aliases / missing)
  - SinglePassVTONAdapter FASHN v1.5 kwargs (mock pipe, zero GPU)
  - Track2OcclusionDAG.render_outfit passes original capture in model mode and cutout in flat-lay mode
  - Approach2Worker garment_digitize persists garment_photo_type + original_image_uri
  - Engine POST /v2/garments/digitize and POST /v2/outfits -> /render passthrough
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from approach2_engine.config import EngineConfig
from approach2_engine.models import (
    GarmentDigitizeRequest,
    OutfitCreateRequest,
    OutfitLayerInput,
    OutfitRenderRequest,
)
from approach2_engine.storage import Approach2Repository
from approach2_worker.config import WorkerConfig
from approach2_worker.perception import PerceptionSuite
from approach2_worker.track2_dag import (
    SinglePassVTONAdapter,
    Track2OcclusionDAG,
    normalize_garment_photo_type,
    resolve_layer_garment_photo_type,
    resolve_layer_source_image_uri,
)
from approach2_worker.vram_manager import VRAMResidencyManager
from approach2_worker.worker import Approach2Worker


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("model", "model"),
        ("MODEL", "model"),
        ("  model  ", "model"),
        ("worn", "model"),
        ("WORN", "model"),
        ("on-model", "model"),
        ("on_model", "model"),
        ("person", "model"),
        ("flat-lay", "flat-lay"),
        ("FLAT-LAY", "flat-lay"),
        ("flat_lay", "flat-lay"),
        ("flatlay", "flat-lay"),
        ("flat", "flat-lay"),
        ("", "flat-lay"),
        (None, "flat-lay"),
        ("unknown-value", "flat-lay"),
    ],
)
def test_normalize_garment_photo_type(raw: Any, expected: str) -> None:
    assert normalize_garment_photo_type(raw) == expected


def test_resolve_layer_garment_photo_type_priority_and_fallbacks() -> None:
    # Top-level garment_photo_type wins
    assert resolve_layer_garment_photo_type({"garment_photo_type": "model"}) == "model"
    assert resolve_layer_garment_photo_type({"garment_photo_type": "worn"}) == "model"
    assert resolve_layer_garment_photo_type({"garment_photo_type": "flat-lay"}) == "flat-lay"

    # Top-level source fallback
    assert resolve_layer_garment_photo_type({"source": "model"}) == "model"

    # Nested garment dict fallback
    assert (
        resolve_layer_garment_photo_type({"garment": {"garment_photo_type": "model"}})
        == "model"
    )
    assert resolve_layer_garment_photo_type({"garment": {"source": "worn"}}) == "model"

    # Explicit top-level overrides nested garment dict
    assert (
        resolve_layer_garment_photo_type(
            {"garment_photo_type": "flat-lay", "garment": {"garment_photo_type": "model"}}
        )
        == "flat-lay"
    )

    # Missing / empty / non-dict defaults safely to flat-lay
    assert resolve_layer_garment_photo_type({}) == "flat-lay"
    assert resolve_layer_garment_photo_type({"garment": None}) == "flat-lay"
    assert resolve_layer_garment_photo_type(None) == "flat-lay"


def test_resolve_layer_source_image_uri() -> None:
    assert (
        resolve_layer_source_image_uri({"garment_source_image_uri": "https://cdn/orig.jpg"})
        == "https://cdn/orig.jpg"
    )
    assert (
        resolve_layer_source_image_uri({"garment": {"original_image_uri": "https://cdn/g.jpg"}})
        == "https://cdn/g.jpg"
    )
    assert (
        resolve_layer_source_image_uri({"garment": {"originalImageUri": "https://cdn/cam.jpg"}})
        == "https://cdn/cam.jpg"
    )
    assert resolve_layer_source_image_uri({}) is None


def test_fashn15_adapter_passes_resolved_garment_photo_type() -> None:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    captured_calls: List[Dict[str, Any]] = []

    def fake_pipe(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (64, 64), (120, 140, 160))])

    vram.acquire = MagicMock(return_value=fake_pipe)  # type: ignore[method-assign]
    adapter = SinglePassVTONAdapter("fashn15", vram, synthetic_mode=False)

    person = np.full((64, 64, 3), 200, dtype=np.uint8)
    garment = np.full((64, 64, 3), 50, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.float32)

    adapter.infer_single_pass(
        person,
        garment,
        mask,
        "bottom",
        seed=43,
        garment_photo_type="model",
        garment_image_kind="original",
    )
    adapter.infer_single_pass(
        person,
        garment,
        mask,
        "inner_top",
        seed=44,
        garment_photo_type="worn",
        garment_image_kind="original",
    )
    adapter.infer_single_pass(
        person,
        garment,
        mask,
        "inner_top",
        seed=45,
        garment_photo_type="flat-lay",
        garment_image_kind="cutout",
    )
    adapter.infer_single_pass(person, garment, mask, "outerwear", seed=46)

    assert len(captured_calls) == 4
    assert captured_calls[0]["category"] == "bottoms"
    assert captured_calls[0]["garment_photo_type"] == "model"
    assert captured_calls[0]["num_timesteps"] == 30
    assert captured_calls[0]["guidance_scale"] == 1.5
    assert captured_calls[0]["segmentation_free"] is True

    assert captured_calls[1]["category"] == "tops"
    assert captured_calls[1]["garment_photo_type"] == "model"

    assert captured_calls[2]["category"] == "tops"
    assert captured_calls[2]["garment_photo_type"] == "flat-lay"

    assert captured_calls[3]["category"] == "tops"
    assert captured_calls[3]["garment_photo_type"] == "flat-lay"


def _make_dag_with_mock_fashn_pipe(captured: List[Dict[str, Any]]) -> Track2OcclusionDAG:
    vram = VRAMResidencyManager(peak_limit_gb=21.5)
    perception = PerceptionSuite(vram, synthetic_mode=True)
    dag = Track2OcclusionDAG(vram, perception, backend="fashn15", synthetic_mode=False)

    def fake_pipe(**kwargs: Any) -> Any:
        captured.append(kwargs)
        w, h = kwargs["person_image"].size
        return SimpleNamespace(images=[Image.new("RGB", (w, h), (130, 130, 130))])

    dag.adapter.vram.acquire = MagicMock(return_value=fake_pipe)  # type: ignore[method-assign]
    return dag


def test_track2_dag_uses_original_photo_for_model_and_cutout_for_flatlay() -> None:
    avatar = np.full((128, 96, 3), 180, dtype=np.uint8)
    cutout_rgb = np.full((64, 64, 3), (10, 20, 30), dtype=np.uint8)
    original_rgb = np.full((64, 64, 3), (210, 150, 40), dtype=np.uint8)

    # 1) Model mode with original photo supplied -> FASHN gets original_rgb + garment_photo_type='model'
    calls_model: List[Dict[str, Any]] = []
    dag_model = _make_dag_with_mock_fashn_pipe(calls_model)
    res_model = dag_model.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans": cutout_rgb},
        garment_source_images_by_id={"g_jeans": original_rgb},
        raw_layers=[
            {
                "garment_id": "g_jeans",
                "slot": "bottom",
                "z_index": 10,
                "size": "32x30",
                "garment_photo_type": "model",
            }
        ],
        raw_styling={"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    assert calls_model
    assert calls_model[0]["garment_photo_type"] == "model"
    assert calls_model[0]["category"] == "bottoms"
    g_sent = np.array(calls_model[0]["garment_image"])
    assert np.allclose(g_sent[0, 0], [210, 150, 40])
    assert res_model.pass_telemetry[0]["garment_photo_type"] == "model"
    assert res_model.pass_telemetry[0]["garment_image_kind"] == "original"

    # 2) Model mode WITHOUT source image -> falls back to cutout_rgb, still passes garment_photo_type='model'
    calls_fallback: List[Dict[str, Any]] = []
    dag_fb = _make_dag_with_mock_fashn_pipe(calls_fallback)
    res_fb = dag_fb.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_jeans": cutout_rgb},
        raw_layers=[
            {
                "garment_id": "g_jeans",
                "slot": "bottom",
                "z_index": 10,
                "size": "32x30",
                "garment_photo_type": "worn",
            }
        ],
        raw_styling={},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    assert calls_fallback
    assert calls_fallback[0]["garment_photo_type"] == "model"
    assert np.allclose(np.array(calls_fallback[0]["garment_image"])[0, 0], [10, 20, 30])
    assert res_fb.pass_telemetry[0]["garment_image_kind"] == "cutout_fallback"

    # 3) Flat-lay mode -> ALWAYS passes cutout_rgb + garment_photo_type='flat-lay' even if source dict present
    calls_flat: List[Dict[str, Any]] = []
    dag_flat = _make_dag_with_mock_fashn_pipe(calls_flat)
    res_flat = dag_flat.render_outfit(
        avatar_rgb=avatar,
        garment_images_by_id={"g_tee": cutout_rgb},
        garment_source_images_by_id={"g_tee": original_rgb},
        raw_layers=[
            {
                "garment_id": "g_tee",
                "slot": "inner_top",
                "z_index": 20,
                "size": "M",
            }
        ],
        raw_styling={},
        width=96,
        height=128,
        allow_track1_escalation=False,
    )
    assert calls_flat
    assert calls_flat[0]["garment_photo_type"] == "flat-lay"
    assert np.allclose(np.array(calls_flat[0]["garment_image"])[0, 0], [10, 20, 30])
    assert res_flat.pass_telemetry[0]["garment_photo_type"] == "flat-lay"
    assert res_flat.pass_telemetry[0]["garment_image_kind"] == "cutout"


def test_worker_garment_digitize_persists_photo_type_and_original_uri(tmp_path: Path) -> None:
    img_path = tmp_path / "jeans_on_model.png"
    Image.new("RGB", (64, 96), (40, 60, 120)).save(img_path)

    cfg = WorkerConfig(
        cache_dir=tmp_path / "cache",
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    worker = Approach2Worker(cfg, supa=None)

    out_model = worker.process_job(
        {
            "id": "job-dig-model",
            "job_type": "garment_digitize",
            "payload": {
                "image_url": str(img_path),
                "slot": "bottom",
                "source": "model",
            },
        }
    )
    assert out_model["stage"] == "complete"
    assert out_model["result"]["garment_photo_type"] == "model"
    assert out_model["result"]["original_image_uri"] == str(img_path)

    out_default = worker.process_job(
        {
            "id": "job-dig-default",
            "job_type": "garment_digitize",
            "payload": {
                "image_url": str(img_path),
                "slot": "inner_top",
            },
        }
    )
    assert out_default["result"]["garment_photo_type"] == "flat-lay"
    assert out_default["result"]["original_image_uri"] == str(img_path)


def test_worker_outfit_render_loads_source_image_only_for_model_mode(tmp_path: Path, monkeypatch) -> None:
    avatar_path = tmp_path / "avatar.png"
    cutout_path = tmp_path / "cutout.png"
    orig_path = tmp_path / "original_model.png"
    Image.new("RGB", (64, 96), (180, 180, 180)).save(avatar_path)
    Image.new("RGB", (64, 64), (15, 25, 35)).save(cutout_path)
    Image.new("RGB", (64, 64), (220, 140, 50)).save(orig_path)

    cfg = WorkerConfig(
        cache_dir=tmp_path / "cache",
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    worker = Approach2Worker(cfg, supa=None)

    captured_kwargs: List[Dict[str, Any]] = []
    orig_render = Track2OcclusionDAG.render_outfit

    def spy_render(self, *args, **kwargs):
        captured_kwargs.append(kwargs)
        return orig_render(self, *args, **kwargs)

    monkeypatch.setattr(Track2OcclusionDAG, "render_outfit", spy_render)

    # Model-mode job -> garment_source_images_by_id populated with original photo
    worker.process_job(
        {
            "id": "job-render-model",
            "job_type": "outfit_render",
            "engine": "track2_vton",
            "payload": {
                "engine": "track2_vton",
                "avatar_uri": str(avatar_path),
                "layers": [
                    {
                        "garment_id": "g_jeans",
                        "slot": "bottom",
                        "z_index": 10,
                        "size": "32x30",
                        "image_uri": str(cutout_path),
                        "garment_photo_type": "model",
                        "garment_source_image_uri": str(orig_path),
                    }
                ],
            },
        }
    )
    assert len(captured_kwargs) == 1
    src_map = captured_kwargs[0]["garment_source_images_by_id"]
    assert "g_jeans" in src_map
    assert np.allclose(src_map["g_jeans"][0, 0], [220, 140, 50])

    # Flat-lay job -> garment_source_images_by_id stays empty (bit-identical flat-lay path)
    worker.process_job(
        {
            "id": "job-render-flat",
            "job_type": "outfit_render",
            "engine": "track2_vton",
            "payload": {
                "engine": "track2_vton",
                "avatar_uri": str(avatar_path),
                "layers": [
                    {
                        "garment_id": "g_tee",
                        "slot": "inner_top",
                        "z_index": 20,
                        "size": "M",
                        "image_uri": str(cutout_path),
                        "garment_photo_type": "flat-lay",
                        "garment_source_image_uri": str(orig_path),
                    }
                ],
            },
        }
    )
    assert len(captured_kwargs) == 2
    assert captured_kwargs[1]["garment_source_images_by_id"] == {}


def test_engine_passthrough_preserves_garment_photo_type_and_source_uri(monkeypatch) -> None:
    try:
        import fastapi  # type: ignore  # noqa: F401
        has_fastapi = True
    except ImportError:
        has_fastapi = False

    if not has_fastapi:
        fake_fastapi = types.ModuleType("fastapi")
        fake_cors = types.ModuleType("fastapi.middleware.cors")

        class _HTTPException(Exception):
            def __init__(self, status_code: int, detail: str) -> None:
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _FastAPI:
            def __init__(self, **kwargs: Any) -> None:
                self.routes_map: Dict[tuple[str, str], Any] = {}
                self.state = types.SimpleNamespace()

            def add_middleware(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get(self, path: str, **kwargs: Any):
                def _dec(fn):
                    self.routes_map[("GET", path)] = fn
                    return fn
                return _dec

            def post(self, path: str, **kwargs: Any):
                def _dec(fn):
                    self.routes_map[("POST", path)] = fn
                    return fn
                return _dec

        fake_fastapi.FastAPI = _FastAPI  # type: ignore[attr-defined]
        fake_fastapi.HTTPException = _HTTPException  # type: ignore[attr-defined]
        fake_cors.CORSMiddleware = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastapi", fake_fastapi)
        monkeypatch.setitem(sys.modules, "fastapi.middleware", types.ModuleType("fastapi.middleware"))
        monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", fake_cors)

    app_mod = importlib.import_module("approach2_engine.app")
    importlib.reload(app_mod)

    repo = Approach2Repository()
    cfg = EngineConfig(
        supabase_url="",
        supabase_service_key="",
        gemini_api_key="",
        vlm_provider="local_qwen25vl",
    )
    app = app_mod.create_app(config=cfg, repo=repo)

    def _route(method: str, path: str):
        if has_fastapi:
            return next(r.endpoint for r in app.routes if getattr(r, "path", None) == path and method in getattr(r, "methods", set()))
        return app.routes_map[(method, path)]

    digitize_fn = _route("POST", "/v2/garments/digitize")
    outfits_fn = _route("POST", "/v2/outfits")
    render_fn = _route("POST", "/v2/outfits/{outfit_id}/render")

    # Seed avatar so /render succeeds
    repo.save_subject(
        "subj_test",
        {
            "mode": "M-Blind",
            "avatar_id": "av_subj_test_mode3a",
            "avatar_preview_uri": "https://cdn.example/avatar.png",
        },
    )

    # 1) POST /v2/garments/digitize forwards source='model' into job payload
    dig_req = GarmentDigitizeRequest.model_validate(
        {
            "garment_id": "g_jeans_1",
            "name": "Jeans (32x30)",
            "image_url": "https://cdn.example/jeans_orig.jpg",
            "slot": "bottom",
            "size_label": "32x30",
            "source": "model",
        }
    )
    dig_body = digitize_fn(dig_req)
    assert dig_body.garment_photo_type == "model"
    assert dig_body.original_image_uri == "https://cdn.example/jeans_orig.jpg"
    assert dig_body.job_id is not None
    dig_job = repo.get_job(dig_body.job_id)
    assert dig_job is not None
    assert dig_job["payload"]["source"] == "model"

    # 2) POST /v2/outfits preserves garment_photo_type + garment_source_image_uri on layers
    out_req = OutfitCreateRequest.model_validate(
        {
            "outfit_id": "out_jeans_model",
            "avatar_id": "av_subj_test_mode3a",
            "layers": [
                {
                    "garment_id": "g_jeans_1",
                    "slot": "bottom",
                    "z_index": 10,
                    "size": "32x30",
                    "image_uri": "https://cdn.example/jeans_cutout.png",
                    "garment_photo_type": "model",
                    "garment_source_image_uri": "https://cdn.example/jeans_orig.jpg",
                }
            ],
        }
    )
    assert isinstance(out_req.layers[0], OutfitLayerInput)
    out_body = outfits_fn(out_req)
    assert out_body.layers[0].garment_photo_type == "model"
    assert out_body.layers[0].garment_source_image_uri == "https://cdn.example/jeans_orig.jpg"

    # 3) POST /v2/outfits/{id}/render enqueues outfit_render job with both keys intact
    ren_body = render_fn("out_jeans_model", OutfitRenderRequest(engine="track2_vton", seed=43))
    assert ren_body.job_id is not None
    ren_job = repo.get_job(ren_body.job_id)
    assert ren_job is not None
    layer0 = ren_job["payload"]["layers"][0]
    assert layer0["garment_photo_type"] == "model"
    assert layer0["garment_source_image_uri"] == "https://cdn.example/jeans_orig.jpg"
    assert layer0["image_uri"] == "https://cdn.example/jeans_cutout.png"
