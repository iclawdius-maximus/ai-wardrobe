"""Unit tests for Dec-3 onboarding outfit_render failure safeguards:
  1. Engine avatar_id -> avatar_uri resolution & fail-fast
  2. Worker avatar defense (Supabase resolution + never send grey placeholder to GPU)
  3. QA gate failing faceless/headless renders (ip1_arcface < 0.65 & ip4_head_height_px <= 2.0)
  4. Prompt decontamination (no jacket/cuffs/jeans clauses on inner_top-only outfits)
"""

from __future__ import annotations

import importlib
import io
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

from approach2_engine.config import DEFAULT_WORKER_BUNDLE_URL
from approach2_engine.storage import Approach2Repository, subject_id_from_avatar_id
from approach2_worker.config import WORKER_BUNDLE_VERSION, WorkerConfig
from approach2_worker.inter_pass_qa import IP4Result, IP5Result, VerticalProportions
from approach2_worker.metric_fit_guide import build_spatial_drape_prompt
from approach2_worker.supabase_client import Approach2SupabaseClient
from approach2_worker.track1_synth import Track1SynthesisResult, build_retry_amendment
from approach2_worker.track2_dag import _ensure_fashn15_weights
from approach2_worker.worker import (
    MISSING_AVATAR_ERROR,
    Approach2Worker,
    _load_image_rgb_strict,
    evaluate_qa_job_outcome,
    format_job_exception_patch,
    is_disk_quota_error,
)
from approach2_worker.zindex_compiler import StylingFlags


def _png_bytes(color: tuple[int, int, int] = (120, 140, 160), size: tuple[int, int] = (64, 96)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_ip4(passed: bool) -> IP4Result:
    vp = VerticalProportions(
        body_height_px=800.0,
        head_top_y=80.0,
        chin_y=190.0,
        shoulder_line_y=230.0,
        hip_y=470.0,
        head_height_px=110.0,
        head_height_ratio_pct=13.75,
        neck_visible_px=40.0,
        neck_visible_pct=5.0,
        shoulder_line_pct=18.75,
        leg_vs_torso_split_pct=48.75,
    )
    return IP4Result(
        ref=vp,
        cand=vp,
        head_drift_pct=0.0 if passed else 6.0,
        neck_drift_pct=0.0 if passed else 5.5,
        shoulder_drift_pct=0.0,
        hip_split_drift_pct=0.0,
        max_drift_pct=0.0 if passed else 6.0,
        passed=passed,
        reason="" if passed else "neck drift",
    )


def _make_ip5(
    *,
    hem_ok: bool = False,
    sleeve_ok: bool = False,
    width_ok: bool = False,
    pant_hem_ok: bool = False,
) -> IP5Result:
    passed = hem_ok and sleeve_ok and width_ok and pant_hem_ok
    return IP5Result(
        jacket_hem_y=520.0,
        target_hem_y=480.0,
        hem_err_px=0.0 if hem_ok else 40.0,
        hem_ok=hem_ok,
        sleeve_end_y=550.0,
        wrist_y=490.0,
        sleeve_err_px=0.0 if sleeve_ok else 60.0,
        sleeve_ok=sleeve_ok,
        chest_w_px=310.0,
        max_chest_w_px=280.0,
        waist_w_px=315.0,
        max_waist_w_px=290.0,
        width_ok=width_ok,
        pant_hem_y=890.0,
        ankle_y=840.0,
        pant_hem_err_px=0.0 if pant_hem_ok else 50.0,
        pant_hem_ok=pant_hem_ok,
        passed=passed,
        reason="" if passed else "fit err",
    )


# ---------------------------------------------------------------------------
# Fix 1: Engine avatar_id -> avatar_uri resolution & fail-fast
# ---------------------------------------------------------------------------


def test_subject_id_from_avatar_id_handles_underscored_subject_ids() -> None:
    assert subject_id_from_avatar_id("av_subj_mx6twnbe_pmvbohgs_mode3a") == "subj_mx6twnbe_pmvbohgs"
    assert subject_id_from_avatar_id("av_u1_mode3b") == "u1"
    assert subject_id_from_avatar_id("invalid") is None


def test_engine_resolve_avatar_uri_priority_order() -> None:
    repo = Approach2Repository()
    sid = "subj_mx6twnbe_pmvbohgs"
    aid = f"av_{sid}_mode3a"

    # Nothing stored -> None
    assert repo.resolve_avatar_uri(aid) is None

    # 3rd priority: subject.avatar_preview_uri
    repo.save_subject(sid, {"avatar_id": aid, "avatar_preview_uri": "https://cdn.test/front.jpg"})
    assert repo.resolve_avatar_uri(aid) == "https://cdn.test/front.jpg"

    # Pending avatar job should NOT override preview_uri
    pending_job = repo.enqueue_job(
        job_type="avatar",
        payload={"avatar_id": aid, "subject_id": sid, "front_image_url": "https://cdn.test/front.jpg"},
    )
    assert repo.resolve_avatar_uri(aid) == "https://cdn.test/front.jpg"

    # 2nd priority: completed avatar job's avatar_twin.png overrides avatar_preview_uri
    pending_job["status"] = "complete"
    pending_job["render_uri"] = f"https://cdn.test/jobs/{pending_job['id']}/avatar_twin.png"
    assert repo.resolve_avatar_uri(aid) == f"https://cdn.test/jobs/{pending_job['id']}/avatar_twin.png"

    # 1st priority: stored subject.avatar_twin_uri wins over all
    repo.save_subject(
        sid,
        {
            "avatar_id": aid,
            "avatar_preview_uri": "https://cdn.test/front.jpg",
            "avatar_twin_uri": "https://cdn.test/stored_twin.png",
        },
    )
    assert repo.resolve_avatar_uri(aid) == "https://cdn.test/stored_twin.png"


def test_engine_resolve_avatar_uri_supabase_postgrest_queries() -> None:
    repo = Approach2Repository(supabase_url="https://example.supabase.co", service_role_key="svc-key")
    seen_calls: List[tuple[str, Dict[str, str]]] = []

    def _fake_get(url: str, params: Dict[str, str], timeout: int = 30):
        seen_calls.append((url, dict(params)))
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if url.endswith("/approach2_subjects"):
            resp.json.return_value = [
                {
                    "subject_id": "subj_mx6twnbe_pmvbohgs",
                    "avatar_id": "av_subj_mx6twnbe_pmvbohgs_mode3a",
                    "avatar_preview_uri": "https://cdn.test/front.jpg",
                }
            ]
        elif url.endswith("/approach2_jobs") and params.get("payload->>avatar_id"):
            resp.json.return_value = [
                {
                    "id": "job-av-1",
                    "status": "complete",
                    "render_uri": "https://cdn.test/jobs/job-av-1/avatar_twin.png",
                }
            ]
        else:
            resp.json.return_value = []
        return resp

    repo.session = MagicMock()
    repo.session.get.side_effect = _fake_get

    resolved = repo.resolve_avatar_uri("av_subj_mx6twnbe_pmvbohgs_mode3a")
    assert resolved == "https://cdn.test/jobs/job-av-1/avatar_twin.png"
    job_queries = [p for u, p in seen_calls if u.endswith("/approach2_jobs")]
    assert len(job_queries) == 1
    assert job_queries[0]["job_type"] == "eq.avatar"
    assert job_queries[0]["status"] == "eq.complete"
    assert job_queries[0]["payload->>avatar_id"] == "eq.av_subj_mx6twnbe_pmvbohgs_mode3a"


def test_post_outfit_render_injects_avatar_uri_and_fails_fast_when_missing(monkeypatch) -> None:
    """Exercise `approach2_engine.app.create_app` route handler directly (works with or without fastapi installed)."""
    # Build minimal stub only if fastapi is absent in the local venv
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
    from approach2_engine.models import OutfitRenderRequest

    repo = Approach2Repository()
    app = app_mod.create_app(repo=repo)

    if has_fastapi:
        render_fn = next(
            r.endpoint for r in app.routes if getattr(r, "path", None) == "/v2/outfits/{outfit_id}/render"
        )
        http_exc_cls = app_mod.HTTPException
    else:
        render_fn = app.routes_map[("POST", "/v2/outfits/{outfit_id}/render")]
        http_exc_cls = app_mod.HTTPException

    aid = "av_subj_mx6twnbe_pmvbohgs_mode3a"
    repo.save_outfit(
        "out_missing",
        {
            "avatar_id": aid,
            "cache_key": "ck_missing",
            "styling": {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
            "layers": [{"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"}],
            "fit_report": {"layers": []},
        },
    )

    # Without any avatar image -> fail fast with HTTP 422 and zero jobs enqueued
    with pytest.raises(http_exc_cls) as exc_info:
        render_fn("out_missing", OutfitRenderRequest(engine="track1_qwen", seed=43))
    assert exc_info.value.status_code in (409, 422)
    assert len(repo._jobs) == 0

    # Once subject has avatar_preview_uri -> enqueues job with explicit avatar_uri in payload
    repo.save_subject(
        "subj_mx6twnbe_pmvbohgs",
        {"avatar_id": aid, "avatar_preview_uri": "https://cdn.test/front.jpg"},
    )
    resp = render_fn("out_missing", OutfitRenderRequest(engine="track1_qwen", seed=43))
    assert resp.job_id is not None
    enqueued = repo.get_job(resp.job_id)
    assert enqueued is not None
    assert enqueued["payload"]["avatar_uri"] == "https://cdn.test/front.jpg"
    assert enqueued["payload"]["avatar_id"] == aid


# ---------------------------------------------------------------------------
# Fix 2: Worker defense (Supabase resolution + never send grey placeholder to GPU)
# ---------------------------------------------------------------------------


def test_load_image_rgb_strict_never_returns_placeholder(tmp_path: Path) -> None:
    assert _load_image_rgb_strict(None, None) is None
    assert _load_image_rgb_strict("", None) is None
    assert _load_image_rgb_strict(str(tmp_path / "does_not_exist.png"), None) is None
    assert _load_image_rgb_strict("https://example.com/a.png", None) is None

    img_path = tmp_path / "avatar.png"
    img_path.write_bytes(_png_bytes((90, 110, 130)))
    arr = _load_image_rgb_strict(str(img_path), None)
    assert arr is not None
    assert arr.shape == (96, 64, 3)


def test_worker_fails_fast_without_calling_model_when_avatar_missing(tmp_path: Path) -> None:
    cfg = WorkerConfig(cache_dir=tmp_path, supabase_url="", supabase_service_key="", synthetic_mode=True)
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.resolve_avatar_uri.return_value = None
    worker = Approach2Worker(cfg, supa=supa)
    worker.track1_qwen.render_outfit = MagicMock(side_effect=AssertionError("GPU model must NOT be called"))

    outcome = worker.process_job(
        {
            "id": "19804c34-a0d5-4bab-a148-43e754539a27",
            "job_type": "outfit_render",
            "engine": "track1_qwen",
            "payload": {
                "outfit_id": "out_1",
                "avatar_id": "av_subj_mx6twnbe_pmvbohgs_mode3a",
                "avatar_uri": None,
                "layers": [{"garment_id": "g1", "slot": "inner_top", "z_index": 20, "size": "M"}],
            },
        }
    )

    supa.resolve_avatar_uri.assert_called_once_with(
        avatar_id="av_subj_mx6twnbe_pmvbohgs_mode3a",
        subject_id="subj_mx6twnbe_pmvbohgs",
    )
    worker.track1_qwen.render_outfit.assert_not_called()
    assert outcome["status"] == "failed"
    assert outcome["render_uri"] is None
    assert outcome["error"] == MISSING_AVATAR_ERROR
    assert outcome["result"]["progress_message"] == MISSING_AVATAR_ERROR


def test_worker_resolves_missing_avatar_uri_via_supabase_before_rendering(tmp_path: Path) -> None:
    cfg = WorkerConfig(cache_dir=tmp_path, supabase_url="", supabase_service_key="", synthetic_mode=True)
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.resolve_avatar_uri.return_value = "https://cdn.test/jobs/av1/avatar_twin.png"
    supa.download_bytes.return_value = _png_bytes((40, 80, 120))
    supa.upload_file.return_value = "https://cdn.test/jobs/j1/outfit_render.png"

    worker = Approach2Worker(cfg, supa=supa)
    worker.track1_qwen.render_outfit = MagicMock(
        return_value=Track1SynthesisResult(
            render_rgb=np.full((96, 64, 3), 100, dtype=np.uint8),
            engine_used="track1_qwen",
            stages_run=1,
            prompt_used="ok",
            inter_pass_qa={"passed": True, "ip1_arcface": 0.99, "ip4_head_height_px": 110.0, "warnings": []},
            pixel_lock_stats={},
            latency_sec=0.1,
        )
    )

    outcome = worker.process_job(
        {
            "id": "j1",
            "job_type": "outfit_render",
            "engine": "track1_qwen",
            "payload": {
                "outfit_id": "out_1",
                "cache_key": "ck_1",
                "avatar_id": "av_subj_mx6twnbe_pmvbohgs_mode3a",
                "layers": [{"garment_id": "g1", "slot": "inner_top", "z_index": 20, "size": "M"}],
            },
        }
    )

    assert outcome["status"] == "complete"
    assert outcome["render_uri"] == "https://cdn.test/jobs/j1/outfit_render.png"
    call_avatar = worker.track1_qwen.render_outfit.call_args.kwargs["avatar_rgb"]
    assert tuple(call_avatar[0, 0].tolist()) == (40, 80, 120)
    supa.upsert_render_cache.assert_called_once()


# ---------------------------------------------------------------------------
# Fix 3: QA gate failing faceless / headless renders
# ---------------------------------------------------------------------------


def test_qa_gate_fails_headless_render_and_skips_render_cache(tmp_path: Path) -> None:
    qa_headless = {
        "passed": False,
        "retried": True,
        "ip1_arcface": 0.0,
        "ip4_head_height_px": 1.0,
        "warnings": [
            "IP-1 failed: ArcFace 0.000 < 0.65",
            "IP-4 failed: head ratio drift 14.00% > 4.0%",
        ],
    }
    status, err = evaluate_qa_job_outcome(qa_headless)
    assert status == "failed"
    assert err is not None
    assert "IP-1 failed" in err and "IP-4 failed" in err

    # Clean retried render with intact face/head stays complete
    qa_soft = {
        "passed": False,
        "retried": True,
        "ip1_arcface": 0.9928,
        "ip4_head_height_px": 110.5,
        "warnings": ["IP-5 failed: width excess"],
    }
    assert evaluate_qa_job_outcome(qa_soft) == ("complete", None)

    # Passing QA stays complete
    qa_pass = {"passed": True, "retried": True, "ip1_arcface": 0.99, "ip4_head_height_px": 112.0, "warnings": []}
    assert evaluate_qa_job_outcome(qa_pass) == ("complete", None)

    # End-to-end process_job check: failed QA must NOT upsert render_cache and must return status="failed"
    avatar_path = tmp_path / "avatar.png"
    avatar_path.write_bytes(_png_bytes((50, 60, 70)))
    cfg = WorkerConfig(cache_dir=tmp_path, supabase_url="", supabase_service_key="", synthetic_mode=True)
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.upload_file.return_value = "https://cdn.test/jobs/j_bad/outfit_render.png"

    worker = Approach2Worker(cfg, supa=supa)
    worker.track1_qwen.render_outfit = MagicMock(
        return_value=Track1SynthesisResult(
            render_rgb=np.full((96, 64, 3), 30, dtype=np.uint8),
            engine_used="track1_qwen",
            stages_run=1,
            prompt_used="ok",
            inter_pass_qa=qa_headless,
            pixel_lock_stats={},
            latency_sec=0.1,
        )
    )

    outcome = worker.process_job(
        {
            "id": "j_bad",
            "job_type": "outfit_render",
            "engine": "track1_qwen",
            "payload": {
                "outfit_id": "out_bad",
                "cache_key": "ck_bad",
                "avatar_id": "av_u1_mode3a",
                "avatar_uri": str(avatar_path),
                "layers": [{"garment_id": "g1", "slot": "inner_top", "z_index": 20, "size": "M"}],
            },
        }
    )
    assert outcome["status"] == "failed"
    assert outcome["render_uri"] is None
    assert "IP-1 failed" in str(outcome["error"])
    assert outcome["result"]["progress_message"] == outcome["error"]
    supa.upsert_render_cache.assert_not_called()


# ---------------------------------------------------------------------------
# Fix 4: Prompt decontamination (tee-only vs outerwear outfits)
# ---------------------------------------------------------------------------


def test_base_prompt_decontaminated_for_tee_only_outfit() -> None:
    tee_layers = [{"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"}]
    styling = StylingFlags(tuck_mode="untucked", outerwear_closure="open", sleeve_style="full")

    # Non-keyed fallback prompt
    p_plain = build_spatial_drape_prompt(tee_layers, styling, fit_deltas=[])
    p_plain_l = p_plain.lower()
    assert "hip bone" in p_plain_l
    assert "jacket" not in p_plain_l
    assert "cuff" not in p_plain_l
    assert "wrist" not in p_plain_l
    assert "jeans" not in p_plain_l
    assert "thigh bagging" not in p_plain_l

    # Keyed prompt with landmark_pcts
    fit_deltas = [
        {
            "garment_id": "g_tee",
            "slot": "inner_top",
            "verdict": "Tailored",
            "fit_directive": "flush shoulders (~19%), close torso <2cm air gap, hem at hip bone (~48%)",
            "landmark_pcts": {"hip_pct": 48, "wrist_pct": 44, "waist_pct": 39, "ankle_pct": 88},
        }
    ]
    p_keyed = build_spatial_drape_prompt(tee_layers, styling, fit_deltas=fit_deltas)
    p_keyed_l = p_keyed.lower()
    assert "tee hem at hip bone (~48% body height)" in p_keyed_l
    assert "jacket" not in p_keyed_l
    assert "cuff" not in p_keyed_l
    assert "wrist" not in p_keyed_l
    assert "jeans" not in p_keyed_l


def test_base_prompt_retains_jacket_and_cuff_anchors_when_outerwear_present() -> None:
    layers_3 = [
        {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
        {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
        {"garment_id": "g_jkt", "slot": "outerwear", "z_index": 30, "size": "L"},
    ]
    styling = StylingFlags(tuck_mode="untucked", outerwear_closure="open", sleeve_style="full")
    fit_deltas = [
        {
            "garment_id": "g_jkt",
            "slot": "outerwear",
            "verdict": "Tailored",
            "fit_directive": "cropped jacket hem at hip bone (~48%), sleeve cuffs at wrist bone (~44%)",
            "landmark_pcts": {"hip_pct": 48, "wrist_pct": 44, "waist_pct": 39, "ankle_pct": 88},
        }
    ]
    prompt = build_spatial_drape_prompt(layers_3, styling, fit_deltas=fit_deltas).lower()
    assert "jacket hem at hip bone" in prompt
    assert "cuffs at wrist bone" in prompt
    assert "jeans at natural waist" in prompt


def test_retry_amendment_decontaminated_for_tee_only_and_kept_for_outerwear() -> None:
    ip4_fail = _make_ip4(passed=False)
    ip5_fail = _make_ip5(hem_ok=False, sleeve_ok=False, width_ok=False, pant_hem_ok=False)

    tee_only = [{"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"}]
    tee_amend = build_retry_amendment(tee_only, ip4_fail, ip5_fail)
    tee_amend_l = tee_amend.lower()
    assert "jacket" not in tee_amend_l
    assert "cuff" not in tee_amend_l
    assert "wrist" not in tee_amend_l
    assert "jeans" not in tee_amend_l
    assert "align tee hem at hip bone" in tee_amend_l
    assert "fix neck:" in tee_amend_l

    outer_layers = [
        {"garment_id": "g_jeans", "slot": "bottom", "z_index": 10, "size": "32x30"},
        {"garment_id": "g_tee", "slot": "inner_top", "z_index": 20, "size": "M"},
        {"garment_id": "g_jkt", "slot": "outerwear", "z_index": 30, "size": "L"},
    ]
    outer_amend = build_retry_amendment(outer_layers, ip4_fail, ip5_fail)
    outer_amend_l = outer_amend.lower()
    assert "lower jacket collar" in outer_amend_l
    assert "crop jacket hem to hip bone" in outer_amend_l
    assert "shorten sleeves to wrist bone" in outer_amend_l
    assert "slim-straight jeans" in outer_amend_l


def test_worker_supabase_client_resolve_avatar_uri_fallback_order() -> None:
    supa = Approach2SupabaseClient(url="https://example.supabase.co", service_role_key="svc-key")

    def _fake_get(url: str, params: Dict[str, str], timeout: int = 60):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if url.endswith("/approach2_subjects"):
            resp.json.return_value = [
                {
                    "subject_id": "subj_mx6twnbe_pmvbohgs",
                    "avatar_id": "av_subj_mx6twnbe_pmvbohgs_mode3a",
                    "avatar_preview_uri": "https://cdn.test/front.jpg",
                }
            ]
        elif url.endswith("/approach2_jobs") and params.get("payload->>subject_id"):
            resp.json.return_value = [
                {
                    "id": "job-av-subj",
                    "status": "complete",
                    "result": {"preview_uri": "https://cdn.test/jobs/job-av-subj/avatar_twin.png"},
                }
            ]
        else:
            resp.json.return_value = []
        return resp

    supa.session = MagicMock()
    supa.session.get.side_effect = _fake_get

    resolved = supa.resolve_avatar_uri("av_subj_mx6twnbe_pmvbohgs_mode3a")
    assert resolved == "https://cdn.test/jobs/job-av-subj/avatar_twin.png"


def test_worker_run_loop_persists_failed_status_and_error(tmp_path: Path) -> None:
    cfg = WorkerConfig(cache_dir=tmp_path, supabase_url="", supabase_service_key="", synthetic_mode=True)
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.recover_stale_running_jobs.return_value = 0
    job_row = {
        "id": "19804c34-a0d5-4bab-a148-43e754539a27",
        "job_type": "outfit_render",
        "engine": "track1_qwen",
        "payload": {
            "outfit_id": "out_1",
            "avatar_id": "av_subj_mx6twnbe_pmvbohgs_mode3a",
            "avatar_uri": None,
            "layers": [{"garment_id": "g1", "slot": "inner_top", "z_index": 20, "size": "M"}],
        },
    }
    supa.fetch_next_pending_job.return_value = job_row
    supa.claim_job.return_value = job_row
    supa.resolve_avatar_uri.return_value = None

    worker = Approach2Worker(cfg, supa=supa)
    worker.track1_qwen.render_outfit = MagicMock(side_effect=AssertionError("GPU model must NOT be called"))
    worker.run_loop(run_once=True)

    supa.update_job.assert_called_once()
    job_id_arg, patch = supa.update_job.call_args.args
    assert job_id_arg == "19804c34-a0d5-4bab-a148-43e754539a27"
    assert patch["status"] == "failed"
    assert patch["render_uri"] is None
    assert patch["error"] == MISSING_AVATAR_ERROR
    assert patch["result"]["progress_message"] == MISSING_AVATAR_ERROR


def test_worker_bundle_version_bumped_consistently() -> None:
    # v111 = cuff-edit policy split (strict_sleeve default + flag-gated roll_limit).
    assert WORKER_BUNDLE_VERSION == "v111"
    assert f"a2_worker_bundle_{WORKER_BUNDLE_VERSION}.zip" in DEFAULT_WORKER_BUNDLE_URL


def test_ensure_fashn15_weights_skips_when_nonempty_and_downloads_when_missing_or_empty(
    tmp_path: Path, monkeypatch
) -> None:
    weights_dir = tmp_path / "fashn_vton_15"
    dwpose_dir = weights_dir / "dwpose"
    dwpose_dir.mkdir(parents=True)

    # 1) All 3 files present and non-empty -> must NOT import/call hf_hub_download
    (weights_dir / "model.safetensors").write_bytes(b"weights-ok")
    (dwpose_dir / "yolox_l.onnx").write_bytes(b"yolox-ok")
    (dwpose_dir / "dw-ll_ucoco_384.onnx").write_bytes(b"dwpose-ok")

    calls: List[tuple[str, str, str]] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_download(*, repo_id: str, filename: str, local_dir: str) -> str:
        calls.append((repo_id, filename, local_dir))
        out = Path(local_dir) / filename
        out.write_bytes(b"downloaded")
        return str(out)

    fake_hf.hf_hub_download = _fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    ret = _ensure_fashn15_weights(str(weights_dir))
    assert ret == str(weights_dir)
    assert calls == []

    # 2) 0-byte model.safetensors + missing dwpose file -> downloads only those two
    (weights_dir / "model.safetensors").write_bytes(b"")
    (dwpose_dir / "yolox_l.onnx").unlink()

    _ensure_fashn15_weights(str(weights_dir))
    assert calls == [
        ("fashn-ai/fashn-vton-1.5", "model.safetensors", str(weights_dir)),
        ("fashn-ai/DWPose", "yolox_l.onnx", str(dwpose_dir)),
    ]


@pytest.mark.parametrize(
    "exc,expected",
    [
        (OSError(122, "Disk quota exceeded"), True),
        (RuntimeError("Task error: File reconstruction error: IO Error: Disk quota exceeded (os error 122)"), True),
        (RuntimeError("OSError: [Errno 122] Disk quota exceeded"), True),
        (RuntimeError("File reconstruction error during xet download"), True),
        (ValueError("unrelated validation error"), False),
    ],
)
def test_is_disk_quota_error(exc: BaseException, expected: bool) -> None:
    assert is_disk_quota_error(exc) is expected


def test_disk_quota_exception_patch_includes_progress_message_and_du_snapshot(tmp_path: Path) -> None:
    (tmp_path / "a2-cache").mkdir()
    (tmp_path / "a2-cache" / "blob.bin").write_bytes(b"x" * 2048)

    exc = RuntimeError(
        "Task error: File reconstruction error: IO Error: Disk quota exceeded (os error 122)"
    )
    patch = format_job_exception_patch(exc, workspace_root=str(tmp_path))
    assert patch["status"] == "failed"
    assert patch["stage"] == "failed"
    assert "DISK QUOTA" in patch["error"]
    assert "a2-cache" in patch["error"]
    assert "DISK QUOTA" in patch["result"]["progress_message"]
    assert "a2-cache" in patch["result"]["progress_message"]
    assert patch["result"]["disk_quota_exceeded"] is True
    assert "a2-cache" in patch["result"]["workspace_du"]


def test_worker_run_loop_reports_disk_quota_progress_message(tmp_path: Path) -> None:
    cfg = WorkerConfig(cache_dir=tmp_path, supabase_url="", supabase_service_key="", synthetic_mode=True)
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.recover_stale_running_jobs.return_value = 0
    job_row = {
        "id": "dd08fd21-0000-0000-0000-000000000000",
        "job_type": "outfit_render",
        "engine": "track2_vton",
        "payload": {},
    }
    supa.fetch_next_pending_job.return_value = job_row
    supa.claim_job.return_value = job_row

    worker = Approach2Worker(cfg, supa=supa)
    worker.process_job = MagicMock(side_effect=OSError(122, "Disk quota exceeded"))  # type: ignore[method-assign]
    worker.run_loop(run_once=True)

    supa.update_job.assert_called_once()
    job_id_arg, patch = supa.update_job.call_args.args
    assert job_id_arg == "dd08fd21-0000-0000-0000-000000000000"
    assert patch["status"] == "failed"
    assert "DISK QUOTA" in patch["error"]
    assert "DISK QUOTA" in patch["result"]["progress_message"]
    assert patch["result"]["disk_quota_exceeded"] is True
