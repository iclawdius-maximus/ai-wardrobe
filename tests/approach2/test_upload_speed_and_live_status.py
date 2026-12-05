"""Tests for Upload Speed-Up, Live Job Status, B1 Eager Fan-Out, B2 Async Digitize,
Always-Warm Pod Heartbeat/Release, and P2 Staged Worker Execution.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from approach2_engine.autoscaler import ManagedPod, RunPodAutoscaler
from approach2_engine.cache_key import (
    compute_avatar_hash,
    compute_layer_asset_cache_key,
    compute_outfit_cache_key,
)
from approach2_engine.config import EngineConfig
from approach2_engine.models import (
    AvatarRequest,
    FanoutReconcileRequest,
    GarmentDigitizeAdmission,
    GarmentDigitizeRequest,
    PrewarmRequest,
)
from approach2_engine.storage import Approach2Repository
from approach2_worker.config import WorkerConfig
from approach2_worker.poses import NEUTRAL_POSE_ID, P1_NON_NEUTRAL_POSE_IDS
from approach2_worker.supabase_client import Approach2SupabaseClient
from approach2_worker.worker import Approach2Worker, is_cutout_edges_clean


def _load_engine_app(monkeypatch):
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

    if "approach2_engine.app" in sys.modules:
        del sys.modules["approach2_engine.app"]
    return importlib.import_module("approach2_engine.app"), has_fastapi


def _route(app: Any, has_fastapi: bool, method: str, path: str):
    if has_fastapi:
        return next(
            r.endpoint
            for r in app.routes
            if getattr(r, "path", None) == path and method in getattr(r, "methods", set())
        )
    return app.routes_map[(method, path)]


def _seed_subject(repo: Approach2Repository, subject_id: str) -> str:
    avatar_id = f"av_{subject_id}_mode3a"
    repo.save_subject(
        subject_id,
        {
            "avatar_id": avatar_id,
            "avatar_twin_uri": f"https://cdn.example.com/{subject_id}/twin.png",
            "avatar_preview_uri": f"https://cdn.example.com/{subject_id}/front.jpg",
        },
    )
    return avatar_id


# ---------------------------------------------------------------------------
# 1. B1 Regression: digitize completion -> reconcile produces avatar_pose jobs
#    with ZERO GET /v2/jobs polls
# ---------------------------------------------------------------------------


def test_b1_digitize_completion_reconcile_route_produces_avatar_pose_with_zero_jobs_polls(
    monkeypatch,
) -> None:
    app_mod, has_fastapi = _load_engine_app(monkeypatch)
    repo = Approach2Repository()
    avatar_id = _seed_subject(repo, "subj_b1_route")
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )

    post_dig = _route(app, has_fastapi, "POST", "/v2/garments/digitize")
    post_reconcile = _route(app, has_fastapi, "POST", "/v2/fanout/reconcile")

    admission = post_dig(
        GarmentDigitizeRequest(
            subject_id="subj_b1_route",
            avatar_id=avatar_id,
            garment_id="g_b1_tee",
            name="B1 Tee",
            image_url="https://cdn.example.com/tee.jpg",
            slot="inner_top",
        )
    )
    assert isinstance(admission, GarmentDigitizeAdmission)
    assert admission.job_id

    # Simulate worker finishing digitize job directly in store (ZERO GET /v2/jobs calls!)
    repo.update_job(
        admission.job_id,
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": "https://cdn.example.com/tee_cutout.png",
            "result": {"cutout_uri": "https://cdn.example.com/tee_cutout.png"},
        },
    )

    # Worker calls POST /v2/fanout/reconcile -> avatar_pose jobs materialize immediately
    rec_resp = post_reconcile(
        FanoutReconcileRequest(subject_id="subj_b1_route", job_id=admission.job_id)
    )
    assert rec_resp.ok is True
    assert rec_resp.advanced >= 1

    pose_jobs = [
        j
        for j in repo.list_jobs_for_subject("subj_b1_route", limit=50)
        if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs) == 2
    assert {j["payload"]["pose_id"] for j in pose_jobs} == set(P1_NON_NEUTRAL_POSE_IDS)

    # Re-calling reconcile is strictly idempotent (zero duplicate pose jobs)
    rec_resp2 = post_reconcile(
        FanoutReconcileRequest(subject_id="subj_b1_route", job_id=admission.job_id)
    )
    assert rec_resp2.advanced == 0
    pose_jobs_after = [
        j
        for j in repo.list_jobs_for_subject("subj_b1_route", limit=50)
        if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs_after) == 2


def test_b1_autoscaler_tick_reconciles_completed_digitize_without_any_jobs_poll(
    monkeypatch,
) -> None:
    app_mod, has_fastapi = _load_engine_app(monkeypatch)
    repo = Approach2Repository()
    avatar_id = _seed_subject(repo, "subj_b1_tick")
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )

    # Complete a digitize job with zero active jobs remaining and zero GET /v2/jobs polls
    job = repo.enqueue_job(
        job_type="garment_digitize",
        engine="perception",
        payload={
            "garment_id": "g_tick_1",
            "subject_id": "subj_b1_tick",
            "avatar_id": avatar_id,
            "slot": "inner_top",
            "image_url": "https://cdn.example.com/t1.jpg",
        },
    )
    repo.update_job(
        str(job["id"]),
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": "https://cdn.example.com/t1_cutout.png",
            "result": {"cutout_uri": "https://cdn.example.com/t1_cutout.png"},
        },
    )

    # Autoscaler 15s tick reconciles subject automatically!
    tick_summary = app.state.autoscaler.reconcile_once_sync()
    assert tick_summary["fanout"]["advanced"] >= 1

    pose_jobs = [
        j
        for j in repo.list_jobs_for_subject("subj_b1_tick", limit=50)
        if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs) == 2
    assert {j["payload"]["pose_id"] for j in pose_jobs} == set(P1_NON_NEUTRAL_POSE_IDS)


def test_b1_worker_post_completion_hook_calls_engine_fanout_reconcile(
    tmp_path: Path, monkeypatch
) -> None:
    img_path = tmp_path / "tee.png"
    Image.new("RGB", (64, 64), (80, 120, 160)).save(img_path)

    cfg = WorkerConfig(
        cache_dir=tmp_path / "cache",
        supabase_url="https://supa.test",
        supabase_service_key="svc-secret-123",
        engine_url="https://engine.test",
        synthetic_mode=True,
    )
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.recover_stale_running_jobs.return_value = 0
    supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.test/{remote}"
    job_row = {
        "id": "job-dig-hook-1",
        "job_type": "garment_digitize",
        "engine": "perception",
        "payload": {
            "garment_id": "g_hook_1",
            "subject_id": "subj_hook",
            "avatar_id": "av_subj_hook_mode3a",
            "image_url": str(img_path),
            "slot": "inner_top",
        },
    }
    supa.fetch_next_pending_job.return_value = job_row
    supa.claim_job.return_value = job_row

    post_calls: List[Dict[str, Any]] = []

    def _fake_post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: int):
        post_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        resp = MagicMock()
        resp.ok = True
        return resp

    monkeypatch.setattr("approach2_worker.worker.requests.post", _fake_post)

    worker = Approach2Worker(cfg, supa=supa)
    worker.run_loop(run_once=True)

    # Fires at `usable` AND on terminal completion (both idempotent server-side)
    assert len(post_calls) >= 2
    assert all(c["url"] == "https://engine.test/v2/fanout/reconcile" for c in post_calls)
    assert all(c["headers"]["Authorization"] == "Bearer svc-secret-123" for c in post_calls)
    assert all(c["json"]["job_id"] == "job-dig-hook-1" for c in post_calls)
    assert all(c["json"]["subject_id"] == "subj_hook" for c in post_calls)


# ---------------------------------------------------------------------------
# 2. B2 Async digitize admission + GET /v2/jobs/{job_id} fields
# ---------------------------------------------------------------------------


def test_b2_async_digitize_admission_and_job_status_fields(monkeypatch) -> None:
    app_mod, has_fastapi = _load_engine_app(monkeypatch)
    repo = Approach2Repository()
    _seed_subject(repo, "subj_b2")
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )

    post_dig = _route(app, has_fastapi, "POST", "/v2/garments/digitize")
    get_job = _route(app, has_fastapi, "GET", "/v2/jobs/{job_id}")
    post_avatar = _route(app, has_fastapi, "POST", "/v2/avatar")

    # Cold pod -> pod_boot > 0 in stage_estimates
    cold_adm = post_dig(
        GarmentDigitizeRequest(
            subject_id="subj_b2",
            garment_id="g_cold",
            image_url="https://cdn.example.com/cold.jpg",
            slot="inner_top",
        )
    )
    assert cold_adm.garment_id == "g_cold"
    assert cold_adm.job_id
    assert cold_adm.stage_estimates["pod_boot"] > 0
    assert cold_adm.estimated_sec == sum(cold_adm.stage_estimates.values())

    # Simulate warm pod tracked by autoscaler -> pod_boot == 0
    app.state.autoscaler._managed_pods["pod_warm_1"] = ManagedPod(
        pod_id="pod_warm_1",
        name="a2-worker-as-warm",
        gpu_id="NVIDIA GeForce RTX 4090",
        spawned_at=1000.0,
    )
    warm_adm = post_dig(
        GarmentDigitizeRequest(
            subject_id="subj_b2",
            garment_id="g_warm",
            image_url="https://cdn.example.com/warm.jpg",
            slot="bottom",
        )
    )
    assert warm_adm.stage_estimates["pod_boot"] == 0
    assert warm_adm.estimated_sec < cold_adm.estimated_sec

    # Worker updates cutout_uri + stage_history -> GET /v2/jobs/{id} exposes both
    repo.update_job(
        warm_adm.job_id,
        {
            "status": "running",
            "stage": "usable",
            "render_uri": "https://cdn.example.com/warm_cutout.png",
            "result": {
                "cutout_uri": "https://cdn.example.com/warm_cutout.png",
                "stage_estimates": warm_adm.stage_estimates,
                "stage_history": [
                    {"stage": "cutout", "seconds": 17.2},
                    {"stage": "measure", "seconds": 11.4},
                ],
            },
        },
    )
    status_resp = get_job(warm_adm.job_id)
    assert status_resp.cutout_uri == "https://cdn.example.com/warm_cutout.png"
    assert status_resp.stage_estimates == warm_adm.stage_estimates
    assert len(status_resp.stage_history) == 2
    assert status_resp.stage_history[0]["stage"] == "cutout"

    # S2 avatar admission also includes stage_estimates + estimated_sec
    av_resp = post_avatar(
        AvatarRequest(subject_id="subj_b2", front_image_url="https://cdn.example.com/front.jpg")
    )
    assert av_resp.job_id
    assert av_resp.stage_estimates["pod_boot"] == 0
    assert av_resp.estimated_sec == sum(av_resp.stage_estimates.values())


# ---------------------------------------------------------------------------
# 3. Always-warm pod: heartbeat grant protection + release withdrawal + max_pods
# ---------------------------------------------------------------------------


def test_always_warm_heartbeat_protects_max_one_pod_and_release_withdraws_grace(
    monkeypatch,
) -> None:
    repo = Approach2Repository()
    repo.use_supabase = True  # Enable autoscaler with mocked RunPod + mocked repo calls
    repo.list_pending_queued_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]
    repo.list_active_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]
    repo.touch_subject_heartbeat = MagicMock()  # type: ignore[method-assign]

    cfg = EngineConfig(
        supabase_url="https://supa.test",
        supabase_service_key="svc-key",
        gemini_api_key="",
        vlm_provider="none",
        runpod_api_key="rp-test-key",
        autoscaler_idle_terminate_sec=60,
        autoscaler_prewarm_grace_sec=480,
        autoscaler_heartbeat_fresh_sec=180,
        autoscaler_max_pods=2,
    )
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)

    live_pods: List[Dict[str, Any]] = [
        {
            "id": "pod-1",
            "name": "a2-worker-as-1",
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": "NVIDIA GeForce RTX 4090"},
        }
    ]
    terminated: List[str] = []
    spawned_calls: List[str] = []

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (terminated.append(pid), live_pods[:] and None),
    )
    monkeypatch.setattr(
        "approach2_engine.autoscaler._spawn_runpod_worker",
        lambda _cfg, gpu, run_id, _b64: (
            spawned_calls.append(run_id),
            {"id": f"pod-new-{len(spawned_calls)}", "name": f"a2-worker-as-{run_id}", "costPerHr": 0.89},
        )[1],
    )

    t0 = 10_000.0
    # 1) Prewarm while pod-1 is already live -> no-op spawn, records fresh heartbeat
    pw = autoscaler.request_prewarm(subject_id="subj_warm", now=t0)
    assert pw["ok"] is True
    assert pw["result"] == "keepalive_noop"
    assert pw["heartbeat_fresh"] is True
    assert spawned_calls == []
    assert autoscaler.has_fresh_heartbeat(now=t0 + 100.0) is True

    # 2) Queue stays empty for 150s while heartbeat is fresh (<=180s) -> pod-1 MUST stay protected
    s1 = autoscaler.reconcile_once_sync(now=t0 + 10.0)
    assert s1["action"] == "keepalive_protected"
    assert s1["keepalive_protected"] is True
    s2 = autoscaler.reconcile_once_sync(now=t0 + 150.0)
    assert s2["action"] == "keepalive_protected"
    assert terminated == []

    # 3) If a 2nd pod exists alongside pod-1 while heartbeat is fresh -> max 1 pod protected;
    #    excess 2nd pod terminates after normal idle countdown!
    live_pods.append(
        {
            "id": "pod-2",
            "name": "a2-worker-as-2",
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": "NVIDIA GeForce RTX 4090"},
        }
    )
    autoscaler._managed_pods["pod-2"] = ManagedPod(
        pod_id="pod-2",
        name="a2-worker-as-2",
        gpu_id="NVIDIA GeForce RTX 4090",
        spawned_at=t0 - 10.0,  # older than pod-1
        adopted=True,
    )
    autoscaler._managed_pods["pod-1"].spawned_at = t0
    autoscaler.reconcile_once_sync(now=t0 + 155.0)  # starts 60s countdown for excess pod
    # Refresh heartbeat so pod-1 remains protected while pod-2 ages out
    autoscaler.request_prewarm(subject_id="subj_warm", now=t0 + 160.0)
    autoscaler.reconcile_once_sync(now=t0 + 220.0)  # 65s >= 60s idle
    assert terminated == ["pod-2"]
    assert "pod-1" in autoscaler._managed_pods
    live_pods[:] = [p for p in live_pods if p["id"] != "pod-2"]

    # 4) Release on AppState->background: NEVER spawns, marks heartbeat stale immediately,
    #    withdraws prewarm grace -> pod-1 falls back to normal 60s idle countdown and terminates!
    autoscaler._managed_pods["pod-1"].adopted = False
    autoscaler._managed_pods["pod-1"].spawned_at = t0 + 220.0  # fresh pod within 480s prewarm grace
    rel = autoscaler.release_prewarm(subject_id="subj_warm", now=t0 + 225.0)
    assert rel["ok"] is True
    assert rel["result"] == "released"
    assert rel["keepalive_protected"] is False
    assert spawned_calls == []

    autoscaler.reconcile_once_sync(now=t0 + 230.0)  # starts normal 60s countdown (NOT 480s!)
    assert "pod-1" in autoscaler._managed_pods
    autoscaler.reconcile_once_sync(now=t0 + 295.0)  # 65s >= 60s idle -> terminated!
    assert terminated == ["pod-2", "pod-1"]
    assert len(autoscaler._managed_pods) == 0


def test_prewarm_release_route_wired_and_never_spawns(monkeypatch) -> None:
    app_mod, has_fastapi = _load_engine_app(monkeypatch)
    repo = Approach2Repository()
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )
    post_prewarm = _route(app, has_fastapi, "POST", "/v2/prewarm")
    post_release = _route(app, has_fastapi, "POST", "/v2/prewarm/release")

    pw = post_prewarm(PrewarmRequest(subject_id="subj_rel"))
    assert pw["heartbeat_fresh"] is True
    assert app.state.autoscaler.has_fresh_heartbeat() is True

    rel = post_release(PrewarmRequest(subject_id="subj_rel"))
    assert rel["ok"] is True
    assert rel["result"] == "released"
    assert app.state.autoscaler.has_fresh_heartbeat() is False


# ---------------------------------------------------------------------------
# 4. P2 Staged Worker Execution: stage_history, cutout_uri before heavy work,
#    usable state, skip-normalize fast path, parallel measure || normalize
# ---------------------------------------------------------------------------


def test_p2_worker_staged_digitize_writes_cutout_early_and_skips_normalize_when_flatlay_confident(
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "flat_tee.png"
    Image.new("RGB", (64, 64), (200, 50, 60)).save(img_path)

    cfg = WorkerConfig(
        cache_dir=tmp_path / "cache",
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    stage_updates: List[Dict[str, Any]] = []
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.test/{remote}"
    supa.update_job.side_effect = lambda _jid, patch: stage_updates.append(dict(patch))

    worker = Approach2Worker(cfg, supa=supa)
    worker.track1_qwen.normalize_garment_flatlay = MagicMock(  # type: ignore[method-assign]
        side_effect=AssertionError("normalize_garment_flatlay must be skipped for confident clean flat-lay!")
    )

    out = worker.process_job(
        {
            "id": "job-p2-fast",
            "job_type": "garment_digitize",
            "payload": {
                "garment_id": "g_fast",
                "subject_id": "subj_p2",
                "image_url": str(img_path),
                "slot": "inner_top",
                "source": "flat-lay",
                "normalize_flatlay": True,
            },
        }
    )

    assert out["stage"] == "complete"
    assert out["result"]["normalize_skipped"] is True
    assert out["result"]["normalize_skip_reason"] == "high_confidence_clean_flatlay"
    assert out["result"]["usable"] is True
    assert "attributes" in out["result"]
    assert out["result"]["attributes"]["color_family"]

    # Verify ordered live stage emissions: cutout -> measure (with cutout_uri already!) -> usable -> enrich
    emitted_stages = [u["stage"] for u in stage_updates]
    assert emitted_stages == ["cutout", "measure", "usable", "enrich"]
    measure_update = stage_updates[1]
    assert measure_update["result"]["cutout_uri"].endswith("garment_cutout.png")
    assert measure_update["render_uri"].endswith("garment_cutout.png")

    # Verify stage_history contains cutout, measure, skipped normalize, enrich with timing
    hist_stages = [h["stage"] for h in out["result"]["stage_history"]]
    assert hist_stages == ["cutout", "measure", "normalize", "enrich"]
    assert out["result"]["stage_history"][2]["skipped"] is True


def test_p2_worker_parallel_measure_and_normalize_for_model_photo(tmp_path: Path) -> None:
    img_path = tmp_path / "model_jacket.png"
    Image.new("RGB", (64, 64), (40, 60, 90)).save(img_path)

    cfg = WorkerConfig(
        cache_dir=tmp_path / "cache",
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    worker = Approach2Worker(cfg, supa=None)

    norm_called = {"n": 0}
    orig_norm = worker.track1_qwen.normalize_garment_flatlay

    def _spy_norm(rgb, slot):
        norm_called["n"] += 1
        return orig_norm(rgb, slot)

    worker.track1_qwen.normalize_garment_flatlay = _spy_norm  # type: ignore[method-assign]

    out = worker.process_job(
        {
            "id": "job-p2-model",
            "job_type": "garment_digitize",
            "payload": {
                "garment_id": "g_model",
                "image_url": str(img_path),
                "slot": "outerwear",
                "source": "model",
                "normalize_flatlay": True,
            },
        }
    )

    assert out["stage"] == "complete"
    assert norm_called["n"] == 1
    assert out["result"]["normalize_skipped"] is False
    assert out["result"]["normalized_flatlay_uri"] is not None
    hist_stages = [h["stage"] for h in out["result"]["stage_history"]]
    assert hist_stages == ["cutout", "measure", "normalize", "enrich"]


def test_p2_fanout_starts_from_usable_stage_and_stays_idempotent() -> None:
    repo = Approach2Repository()
    avatar_id = _seed_subject(repo, "subj_usable")
    from approach2_engine.fanout import PoseFanoutOrchestrator

    orch = PoseFanoutOrchestrator(repo)
    job = repo.enqueue_job(
        job_type="garment_digitize",
        engine="perception",
        payload={
            "garment_id": "g_usable",
            "subject_id": "subj_usable",
            "avatar_id": avatar_id,
            "slot": "inner_top",
            "image_url": "https://cdn.example.com/u.jpg",
        },
    )
    usable_job = repo.update_job(
        str(job["id"]),
        {
            "status": "running",
            "stage": "usable",
            "render_uri": "https://cdn.example.com/u_cutout.png",
            "result": {"cutout_uri": "https://cdn.example.com/u_cutout.png", "usable": True},
        },
    )
    assert usable_job is not None

    # Pose fan-out fires right at `usable` (before `enrich` finishes)
    res_usable = orch.on_job_observed(usable_job)
    assert len(res_usable["enqueued"]) == 2

    # When job transitions to `complete`, fanout_dispatched guard prevents double-enqueue
    complete_job = repo.update_job(
        str(job["id"]),
        {"status": "complete", "stage": "complete"},
    )
    assert complete_job is not None
    res_complete = orch.on_job_observed(complete_job)
    assert res_complete["enqueued"] == []
    assert res_complete["skipped"] == ["already_dispatched"]


def test_cutout_edges_clean_helper_and_neutral_cache_key_unchanged() -> None:
    clean_rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    clean_rgba[6:26, 6:26, :3] = 120
    clean_rgba[6:26, 6:26, 3] = 255
    assert is_cutout_edges_clean(clean_rgba) is True

    solid_rgba = np.full((32, 32, 4), 255, dtype=np.uint8)
    assert is_cutout_edges_clean(solid_rgba) is False

    # Neutral cache key byte-for-byte invariant check
    av = "av_subj_inv_mode3a"
    import hashlib

    av_hash = compute_avatar_hash(av)
    expected = hashlib.sha256(f"{av_hash}:g1:20".encode("utf-8")).hexdigest() + "-layer"
    assert compute_layer_asset_cache_key(av, "g1", 20, NEUTRAL_POSE_ID) == expected
    assert compute_outfit_cache_key(
        av, [{"garment_id": "g1", "slot": "inner_top", "z_index": 20, "size": "M"}], {}
    ) == compute_outfit_cache_key(
        av,
        [{"garment_id": "g1", "slot": "inner_top", "z_index": 20, "size": "M"}],
        {},
        pose_id=NEUTRAL_POSE_ID,
    )
