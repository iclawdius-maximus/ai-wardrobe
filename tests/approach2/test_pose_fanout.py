"""Tests for Addendum A — Proactive garment-pose fan-out, dedup, concurrency cap,
pose-scoped caching, GET /v2/jobs, and worker `avatar_pose` / `garment_pose_render` QA.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import numpy as np

from approach2_engine.cache_key import (
    compute_avatar_hash,
    compute_avatar_pose_cache_key,
    compute_layer_asset_cache_key as engine_layer_key,
    compute_layer_context_cache_key as engine_ctx_key,
    compute_outfit_cache_key as engine_outfit_key,
)
from approach2_engine.config import EngineConfig
from approach2_engine.fanout import PoseFanoutOrchestrator
from approach2_engine.models import (
    AvatarRequest,
    FanoutReconcileRequest,
    GarmentDigitizeRequest,
    OutfitCreateRequest,
    OutfitLayerInput,
    OutfitRenderRequest,
)
from approach2_engine.storage import Approach2Repository
from approach2_worker.config import DEFAULT_STORAGE_BUCKET, WorkerConfig
from approach2_worker.perception import PerceptionBundle, pose_distinctness_diff
from approach2_worker.poses import (
    FANOUT_MAX_CONCURRENT_PER_SUBJECT,
    NEUTRAL_POSE_ID,
    P1_ACTIVE_POSE_IDS,
    P1_NON_NEUTRAL_POSE_IDS,
    POSE_CATALOG,
    POSE_MAX_SEED_RETRIES,
    POSE_MIN_DISTINCTNESS_DIFF,
    STAGE_QUEUED,
    STAGE_WAITING_SLOT,
    get_active_non_neutral_poses,
    pose_avatar_storage_path,
    pose_layer_storage_path,
)
from approach2_worker.supabase_client import Approach2SupabaseClient
from approach2_worker.track2_dag import (
    LAYER_ASSET_ENGINE,
    compute_avatar_pose_cache_key as worker_pose_key,
    compute_layer_asset_cache_key as worker_layer_key,
    compute_layer_context_cache_key as worker_ctx_key,
    compute_outfit_cache_key as worker_outfit_key,
)
from approach2_worker.worker import Approach2Worker, scale_normalize_pose_height


def _load_engine_app(monkeypatch):
    """Import `approach2_engine.app` cleanly even when FastAPI isn't installed in local venv."""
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
    return importlib.import_module("approach2_engine.app")


def _seed_subject_with_avatar(repo: Approach2Repository, subject_id: str = "subj_fan") -> str:
    avatar_id = f"av_{subject_id}_mode3a"
    repo.save_subject(
        subject_id,
        {
            "avatar_id": avatar_id,
            "avatar_twin_uri": f"https://cdn.example.com/captures/{subject_id}/twin.png",
            "avatar_preview_uri": f"https://cdn.example.com/captures/{subject_id}/front.jpg",
            "measurements_cm": {"chest_cm": 98.0, "waist_cm": 82.0},
        },
    )
    return avatar_id


def _create_completed_avatar_job(
    repo: Approach2Repository,
    *,
    subject_id: str,
    avatar_id: str,
    mode: str = "mode3a",
    render_uri: Optional[str] = None,
    status: str = "complete",
) -> Dict[str, Any]:
    job = repo.enqueue_job(
        job_type="avatar",
        engine="track1_qwen" if mode == "mode3b" else "perception",
        payload={
            "avatar_id": avatar_id,
            "subject_id": subject_id,
            "front_image_url": f"https://cdn.example.com/captures/{subject_id}/front.jpg",
            "mode": mode,
        },
    )
    resolved_uri = (
        render_uri
        if render_uri is not None
        else f"https://cdn.example.com/jobs/{job['id']}/avatar_twin.png"
    )
    result: Dict[str, Any] = {"avatar_id": avatar_id, "method": f"{mode}-real-matte"}
    if resolved_uri:
        result["preview_uri"] = resolved_uri
    updated = repo.update_job(
        str(job["id"]),
        {
            "status": status,
            "stage": status,
            "render_uri": resolved_uri or None,
            "result": result,
        },
    )
    assert updated is not None
    return updated


def _create_completed_digitize_job(
    repo: Approach2Repository,
    *,
    subject_id: str,
    avatar_id: str,
    garment_id: str,
    slot: str = "inner_top",
    name: str = "White Tee",
) -> Dict[str, Any]:
    job = repo.enqueue_job(
        job_type="garment_digitize",
        engine="perception",
        payload={
            "garment_id": garment_id,
            "subject_id": subject_id,
            "avatar_id": avatar_id,
            "name": name,
            "slot": slot,
            "z_index": 20 if slot == "inner_top" else 10,
            "size_label": "M",
            "image_url": f"https://cdn.example.com/{garment_id}_orig.jpg",
            "source": "flat-lay",
        },
    )
    updated = repo.update_job(
        str(job["id"]),
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": f"https://cdn.example.com/{garment_id}_cutout.png",
            "result": {
                "cutout_uri": f"https://cdn.example.com/{garment_id}_cutout.png",
                "garment_photo_type": "flat-lay",
                "original_image_uri": f"https://cdn.example.com/{garment_id}_orig.jpg",
            },
        },
    )
    assert updated is not None
    return updated


# ---------------------------------------------------------------------------
# 1. Pose catalog & cache key parity / neutral immutability
# ---------------------------------------------------------------------------


def test_p1_pose_catalog_and_neutral_cache_key_immutability() -> None:
    assert P1_ACTIVE_POSE_IDS == ("neutral_standing", "three_quarter_turn", "hand_on_hip")
    assert P1_NON_NEUTRAL_POSE_IDS == ("three_quarter_turn", "hand_on_hip")
    assert all(not p.is_neutral for p in get_active_non_neutral_poses())
    assert POSE_CATALOG["three_quarter_turn"].arcface_min_cosine == 0.45
    assert POSE_CATALOG["hand_on_hip"].arcface_min_cosine == 0.65

    avatar_id = "av_subj_cache_mode3a"
    av_hash = compute_avatar_hash(avatar_id)
    gid = "g_tee_1"
    z = 20

    # Neutral key MUST remain byte-identical to pre-pose formula: sha256(avatar_hash:garment_id:z_index) + '-layer'
    expected_legacy_neutral = (
        hashlib.sha256(f"{av_hash}:{gid}:{z}".encode("utf-8")).hexdigest() + "-layer"
    )
    assert engine_layer_key(avatar_id, gid, z) == expected_legacy_neutral
    assert engine_layer_key(avatar_id, gid, z, NEUTRAL_POSE_ID) == expected_legacy_neutral
    assert worker_layer_key(avatar_id, gid, z) == expected_legacy_neutral
    assert worker_layer_key(avatar_id, gid, z, NEUTRAL_POSE_ID) == expected_legacy_neutral

    # Non-neutral pose key MUST follow Addendum A formula: avatar_hash:garment_id:pose_id:z_index
    expected_34 = (
        hashlib.sha256(f"{av_hash}:{gid}:three_quarter_turn:{z}".encode("utf-8")).hexdigest()
        + "-layer"
    )
    assert engine_layer_key(avatar_id, gid, z, "three_quarter_turn") == expected_34
    assert worker_layer_key(avatar_id, gid, z, "three_quarter_turn") == expected_34
    assert expected_34 != expected_legacy_neutral

    # Context keys & outfit keys parity + neutral stability
    assert engine_ctx_key(av_hash, gid, z, ["g_bot"]) == worker_ctx_key(av_hash, gid, z, ["g_bot"])
    assert engine_ctx_key(av_hash, gid, z, ["g_bot"], "hand_on_hip") == worker_ctx_key(
        av_hash, gid, z, ["g_bot"], "hand_on_hip"
    )
    assert engine_ctx_key(av_hash, gid, z, ["g_bot"], "hand_on_hip") != engine_ctx_key(
        av_hash, gid, z, ["g_bot"], NEUTRAL_POSE_ID
    )

    layers = [{"garment_id": gid, "slot": "inner_top", "z_index": 20, "size": "M"}]
    styling = {"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"}
    assert engine_outfit_key(avatar_id, layers, styling) == worker_outfit_key(
        avatar_id, layers, styling
    )
    assert engine_outfit_key(avatar_id, layers, styling, pose_id=NEUTRAL_POSE_ID) == engine_outfit_key(
        avatar_id, layers, styling
    )
    assert engine_outfit_key(avatar_id, layers, styling, pose_id="three_quarter_turn") != engine_outfit_key(
        avatar_id, layers, styling
    )
    assert compute_avatar_pose_cache_key(avatar_id, "hand_on_hip") == worker_pose_key(
        avatar_id, "hand_on_hip"
    )


# ---------------------------------------------------------------------------
# 2. Fan-out enqueue, ordering (avatar_pose -> garment_pose_render), and dedup
# ---------------------------------------------------------------------------


def test_fanout_enqueues_avatar_poses_first_and_chains_garment_renders_after_pose_exists() -> None:
    repo = Approach2Repository()
    avatar_id = _seed_subject_with_avatar(repo, "subj_chain")
    nudges: List[int] = []
    orch = PoseFanoutOrchestrator(repo, on_nudge=lambda: nudges.append(1))

    dig1 = _create_completed_digitize_job(
        repo, subject_id="subj_chain", avatar_id=avatar_id, garment_id="g_tee_1"
    )
    res1 = orch.on_garment_digitize_complete(dig1)

    # Exactly 2 `avatar_pose` jobs enqueued (three_quarter_turn, hand_on_hip); ZERO neutral jobs;
    # ZERO `garment_pose_render` jobs yet because posed twins do not exist!
    all_jobs = repo.list_jobs_for_subject("subj_chain", limit=50)
    pose_jobs = [j for j in all_jobs if j["job_type"] == "avatar_pose"]
    render_jobs = [j for j in all_jobs if j["job_type"] == "garment_pose_render"]

    assert len(res1["enqueued"]) == 2
    assert len(pose_jobs) == 2
    assert {j["payload"]["pose_id"] for j in pose_jobs} == {"three_quarter_turn", "hand_on_hip"}
    assert NEUTRAL_POSE_ID not in {j["payload"]["pose_id"] for j in pose_jobs}
    assert len(render_jobs) == 0

    # Digitize a SECOND garment while both `avatar_pose` jobs are still pending -> MUST dedup `avatar_pose`!
    dig2 = _create_completed_digitize_job(
        repo,
        subject_id="subj_chain",
        avatar_id=avatar_id,
        garment_id="g_jeans_1",
        slot="bottom",
        name="Black Jeans",
    )
    res2 = orch.on_garment_digitize_complete(dig2)
    assert len(res2["enqueued"]) == 0  # Both avatar_pose jobs deduped!

    pose_jobs_after = [
        j for j in repo.list_jobs_for_subject("subj_chain", limit=50) if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs_after) == 2
    for pj in pose_jobs_after:
        chained_ids = [g["garment_id"] for g in pj["payload"]["chained_garments"]]
        assert chained_ids == ["g_tee_1", "g_jeans_1"]

    # Complete `three_quarter_turn` avatar_pose -> chains `garment_pose_render` for BOTH garments!
    tq_job = next(j for j in pose_jobs_after if j["payload"]["pose_id"] == "three_quarter_turn")
    tq_done = repo.update_job(
        str(tq_job["id"]),
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": "https://cdn.example.com/captures/subj_chain/poses/three_quarter_turn/avatar_pose.png",
        },
    )
    assert tq_done is not None
    chain_res = orch.on_avatar_pose_finished(tq_done)
    assert len(chain_res["enqueued"]) == 2
    for rj in chain_res["enqueued"]:
        assert rj["job_type"] == "garment_pose_render"
        assert rj["payload"]["pose_id"] == "three_quarter_turn"
    assert {rj["payload"]["garment_id"] for rj in chain_res["enqueued"]} == {"g_tee_1", "g_jeans_1"}


def test_fanout_skips_avatar_pose_when_cached_and_enqueues_garment_pose_render_directly() -> None:
    repo = Approach2Repository()
    avatar_id = _seed_subject_with_avatar(repo, "subj_cached")
    orch = PoseFanoutOrchestrator(repo)

    # Pre-populate both non-neutral pose twins in cache
    av_hash = compute_avatar_hash(avatar_id)
    for pid in P1_NON_NEUTRAL_POSE_IDS:
        repo.save_cached_render(
            cache_key=compute_avatar_pose_cache_key(avatar_id, pid),
            outfit_id=f"pose:{av_hash}:{pid}",
            engine="track1_qwen",
            render_uri=f"https://cdn.example.com/captures/subj_cached/poses/{pid}/avatar_pose.png",
            inter_pass_qa={
                "asset_kind": "avatar_pose",
                "avatar_id": avatar_id,
                "avatar_hash": av_hash,
                "pose_id": pid,
            },
        )

    dig = _create_completed_digitize_job(
        repo, subject_id="subj_cached", avatar_id=avatar_id, garment_id="g_coat_1", slot="outerwear"
    )
    res = orch.on_garment_digitize_complete(dig)
    assert len(res["enqueued"]) == 2
    assert all(j["job_type"] == "garment_pose_render" for j in res["enqueued"])
    assert {j["payload"]["pose_id"] for j in res["enqueued"]} == set(P1_NON_NEUTRAL_POSE_IDS)

    # Zero `avatar_pose` jobs created
    pose_jobs = [
        j for j in repo.list_jobs_for_subject("subj_cached", limit=50) if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs) == 0


# ---------------------------------------------------------------------------
# 3. Concurrency cap (max 2 fan-out in flight per subject; interactive never blocked)
# ---------------------------------------------------------------------------


def test_concurrency_cap_limits_fanout_to_two_in_flight_and_never_blocks_interactive(
    monkeypatch,
) -> None:
    repo = Approach2Repository()
    avatar_id = _seed_subject_with_avatar(repo, "subj_cap")
    av_hash = compute_avatar_hash(avatar_id)
    for pid in P1_NON_NEUTRAL_POSE_IDS:
        repo.save_cached_render(
            cache_key=compute_avatar_pose_cache_key(avatar_id, pid),
            outfit_id=f"pose:{av_hash}:{pid}",
            engine="track1_qwen",
            render_uri=f"https://cdn.example.com/captures/subj_cap/poses/{pid}/avatar_pose.png",
            inter_pass_qa={
                "asset_kind": "avatar_pose",
                "avatar_id": avatar_id,
                "avatar_hash": av_hash,
                "pose_id": pid,
            },
        )

    app_mod = _load_engine_app(monkeypatch)
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )
    orch: PoseFanoutOrchestrator = app.state.fanout

    # Digitize 3 garments -> 6 `garment_pose_render` fan-out jobs total
    for idx in range(1, 4):
        dig = _create_completed_digitize_job(
            repo,
            subject_id="subj_cap",
            avatar_id=avatar_id,
            garment_id=f"g_item_{idx}",
            name=f"Tee {idx}",
        )
        orch.on_garment_digitize_complete(dig)

    fanout_jobs = [
        j
        for j in repo.list_jobs_for_subject("subj_cap", limit=50)
        if j["job_type"] == "garment_pose_render"
    ]
    assert len(fanout_jobs) == 6
    queued_in_flight = [j for j in fanout_jobs if j["stage"] == STAGE_QUEUED]
    waiting_slot = [j for j in fanout_jobs if j["stage"] == STAGE_WAITING_SLOT]
    assert len(queued_in_flight) == FANOUT_MAX_CONCURRENT_PER_SUBJECT == 2
    assert len(waiting_slot) == 4
    assert repo.count_in_flight_fanout_jobs("subj_cap") == 2

    # Interactive job (`outfit_render` & `garment_digitize`) MUST enqueue immediately with `stage='queued'`
    post_outfits = app.routes_map[("POST", "/v2/outfits")]
    post_render = app.routes_map[("POST", "/v2/outfits/{outfit_id}/render")]
    post_dig = app.routes_map[("POST", "/v2/garments/digitize")]

    out_spec = post_outfits(
        OutfitCreateRequest(
            outfit_id="out_interactive_1",
            avatar_id=avatar_id,
            layers=[OutfitLayerInput(garment_id="g_item_1", slot="inner_top", z_index=20)],
        )
    )
    render_resp = post_render(out_spec.outfit_id, OutfitRenderRequest(engine="track2_vton"))
    assert render_resp.job_id is not None
    interactive_render = repo.get_job(render_resp.job_id)
    assert interactive_render is not None
    assert interactive_render["stage"] == STAGE_QUEUED

    dig_resp = post_dig(
        GarmentDigitizeRequest(
            subject_id="subj_cap",
            avatar_id=avatar_id,
            garment_id="g_interactive_4",
            image_url="https://cdn.example.com/g4.jpg",
            slot="bottom",
        )
    )
    assert dig_resp.job_id is not None
    interactive_dig = repo.get_job(dig_resp.job_id)
    assert interactive_dig is not None
    assert interactive_dig["stage"] == STAGE_QUEUED

    # Completing 1 in-flight fan-out job promotes exactly 1 `waiting_slot` job to `queued`
    first_in_flight = queued_in_flight[0]
    done_fanout = repo.update_job(
        str(first_in_flight["id"]),
        {"status": "complete", "stage": "complete", "render_uri": "https://cdn.example.com/layer1.png"},
    )
    assert done_fanout is not None
    promoted = orch.on_job_observed(done_fanout)["promoted"]
    assert len(promoted) == 1
    assert promoted[0]["stage"] == STAGE_QUEUED
    assert repo.count_in_flight_fanout_jobs("subj_cap") == 2

    # Failing 1 in-flight fan-out job also frees the slot and promotes next waiting job
    second_in_flight = queued_in_flight[1]
    failed_fanout = repo.update_job(
        str(second_in_flight["id"]),
        {"status": "failed", "stage": "failed", "error": "QA gate failed"},
    )
    assert failed_fanout is not None
    promoted2 = orch.on_job_observed(failed_fanout)["promoted"]
    assert len(promoted2) == 1
    assert repo.count_in_flight_fanout_jobs("subj_cap") == 2


def test_worker_supabase_client_prioritizes_interactive_jobs_over_fanout() -> None:
    supa = Approach2SupabaseClient(url="https://supa.example.com", service_role_key="secret")
    calls: List[Dict[str, str]] = []

    def _fake_get(url: str, params: Dict[str, str], timeout: int):
        calls.append(dict(params))
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        # First query checks interactive jobs; return one interactive job
        if "not.in.(avatar_pose,garment_pose_render)" in params.get("job_type", ""):
            resp.json.return_value = [{"id": "job_interactive", "job_type": "outfit_render"}]
        else:
            resp.json.return_value = [{"id": "job_fanout", "job_type": "avatar_pose"}]
        return resp

    supa.session.get = _fake_get  # type: ignore[method-assign]
    picked = supa.fetch_next_pending_job()
    assert picked is not None
    assert picked["id"] == "job_interactive"
    assert len(calls) == 1
    assert calls[0]["stage"] == "in.(queued,requeued_after_restart)"


# ---------------------------------------------------------------------------
# 4. Engine endpoints: GET /v2/jobs?subject_id=... & pose-scoped /layers
# ---------------------------------------------------------------------------


def test_engine_get_jobs_and_pose_scoped_layers_isolation(monkeypatch) -> None:
    repo = Approach2Repository()
    avatar_id = _seed_subject_with_avatar(repo, "subj_api")
    av_hash = compute_avatar_hash(avatar_id)

    app_mod = _load_engine_app(monkeypatch)
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )

    # Store a neutral layer and a three_quarter_turn layer for the same garment
    neutral_key = engine_layer_key(avatar_id, "g_tee", 20, NEUTRAL_POSE_ID)
    pose_key = engine_layer_key(avatar_id, "g_tee", 20, "three_quarter_turn")
    repo.save_cached_render(
        cache_key=neutral_key,
        outfit_id=f"layer:{av_hash}:g_tee",
        engine=LAYER_ASSET_ENGINE,
        render_uri="https://cdn.example.com/neutral_tee.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "variant": "plain",
            "avatar_hash": av_hash,
            "garment_id": "g_tee",
            "slot": "inner_top",
            "z_index": 20,
        },
    )
    repo.save_cached_render(
        cache_key=pose_key,
        outfit_id=f"layer:{av_hash}:g_tee:three_quarter_turn",
        engine=LAYER_ASSET_ENGINE,
        render_uri="https://cdn.example.com/poses/three_quarter_turn/tee.png",
        inter_pass_qa={
            "asset_kind": "layer",
            "variant": "plain",
            "pose_id": "three_quarter_turn",
            "avatar_hash": av_hash,
            "garment_id": "g_tee",
            "slot": "inner_top",
            "z_index": 20,
        },
    )

    get_layers = app.routes_map[("GET", "/v2/avatar/{avatar_id}/layers")]
    neutral_resp = get_layers(avatar_id)
    assert len(neutral_resp.layers) == 1
    assert neutral_resp.layers[0].uri == "https://cdn.example.com/neutral_tee.png"
    assert neutral_resp.layers[0].pose_id == NEUTRAL_POSE_ID

    pose_resp = get_layers(avatar_id, pose_id="three_quarter_turn")
    assert len(pose_resp.layers) == 1
    assert pose_resp.layers[0].uri == "https://cdn.example.com/poses/three_quarter_turn/tee.png"
    assert pose_resp.layers[0].pose_id == "three_quarter_turn"

    # Enqueue jobs of multiple types and query GET /v2/jobs?subject_id=...
    repo.enqueue_job(
        job_type="avatar",
        payload={"subject_id": "subj_api", "avatar_id": avatar_id, "mode": "mode3a"},
    )
    dig = _create_completed_digitize_job(
        repo, subject_id="subj_api", avatar_id=avatar_id, garment_id="g_hoodie", name="Grey Hoodie"
    )
    # Querying GET /v2/jobs also reconciles the completed digitize job and returns friendly titles
    list_jobs = app.routes_map[("GET", "/v2/jobs")]
    jobs_resp = list_jobs(subject_id="subj_api")
    types_returned = {j.job_type for j in jobs_resp.jobs}
    assert "avatar" in types_returned
    assert "garment_digitize" in types_returned
    assert "avatar_pose" in types_returned
    dig_row = next(j for j in jobs_resp.jobs if j.id == str(dig["id"]))
    assert dig_row.title == "Digitize · Grey Hoodie"
    pose_rows = [j for j in jobs_resp.jobs if j.job_type == "avatar_pose"]
    assert {r.pose_id for r in pose_rows} == {"three_quarter_turn", "hand_on_hip"}
    assert any("3/4 Turn" in r.title for r in pose_rows)
    assert any("Hand on Hip" in r.title for r in pose_rows)


# ---------------------------------------------------------------------------
# 5. Worker `avatar_pose` QA guardrails & `garment_pose_render` processing
# ---------------------------------------------------------------------------


def _make_fake_perc(
    h: int,
    w: int,
    *,
    body_height_px: float = 100.0,
    face_vec: Optional[np.ndarray] = None,
) -> PerceptionBundle:
    vec = face_vec if face_vec is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return PerceptionBundle(
        foreground_matte=np.ones((h, w), dtype=np.float32),
        parsing_map=np.zeros((h, w), dtype=np.uint8),
        identity_lock_mask=np.zeros((h, w), dtype=np.float32),
        garment_mask=np.zeros((h, w), dtype=np.float32),
        keypoints={"nose": (w / 2.0, h * 0.12), "left_ankle": (w * 0.45, h * 0.92)},
        face_embedding=vec,
        body_height_px=body_height_px,
        silhouette_widths_px={"shoulder": 40.0, "waist": 30.0},
    )


def _make_distinct_pose_rgb(neutral_rgb: np.ndarray) -> np.ndarray:
    """Return a visually distinct posed studio frame (diff >> POSE_MIN_DISTINCTNESS_DIFF)."""
    out = neutral_rgb.copy()
    h, w = out.shape[:2]
    # Shift/repose silhouette across torso & limb area so distinctness diff comfortably exceeds 8.0
    out[int(h * 0.15) : int(h * 0.88), int(w * 0.12) : int(w * 0.56)] = (55, 65, 80)
    return out


def test_worker_avatar_pose_qa_thresholds_seed_retry_and_storage_path(tmp_path: Path) -> None:
    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    uploaded: List[tuple[str, bytes]] = []
    cached_rows: Dict[str, Dict[str, Any]] = {}

    fake_supa = MagicMock()
    fake_supa.get_render_cache.side_effect = lambda ck, engine=None: cached_rows.get(ck)

    def _upload(local_path: Path, remote_path: str) -> str:
        uploaded.append((remote_path, local_path.read_bytes()))
        return f"https://cdn.example.com/{remote_path}"

    def _upsert(cache_key: str, outfit_id: str, engine: str, render_uri: str, inter_pass_qa: Dict[str, Any]) -> None:
        cached_rows[cache_key] = {
            "cache_key": cache_key,
            "outfit_id": outfit_id,
            "engine": engine,
            "render_uri": render_uri,
            "inter_pass_qa": inter_pass_qa,
        }

    fake_supa.upload_file.side_effect = _upload
    fake_supa.upsert_render_cache.side_effect = _upsert

    worker = Approach2Worker(cfg, supa=fake_supa)

    # Save a local neutral twin PNG
    neutral_path = tmp_path / "neutral.png"
    from PIL import Image

    neutral_arr = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    neutral_arr[14:114, 28:68] = (120, 110, 105)
    Image.fromarray(neutral_arr).save(neutral_path)

    # Case A: three_quarter_turn succeeds on 2nd attempt (seed retry) with ArcFace=0.60 (>=0.45 yaw threshold!)
    base_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    low_vec = np.array([0.40, 0.9165, 0.0, 0.0], dtype=np.float32)  # cos = 0.40 < 0.45
    yaw_ok_vec = np.array([0.60, 0.80, 0.0, 0.0], dtype=np.float32)  # cos = 0.60 >= 0.45

    seen_seeds: List[int] = []

    def _fake_gen_pose(rgb: np.ndarray, spec: Any, *, seed: int = 42) -> np.ndarray:
        seen_seeds.append(seed)
        return _make_distinct_pose_rgb(rgb)

    worker.track1_qwen.generate_avatar_pose = _fake_gen_pose  # type: ignore[method-assign]
    worker.perception.analyze_person = lambda rgb: _make_fake_perc(128, 96, body_height_px=100.0, face_vec=base_vec)  # type: ignore[method-assign]

    compose_call = {"n": 0}

    def _fake_compose(rgb: np.ndarray):
        compose_call["n"] += 1
        vec = low_vec if compose_call["n"] == 1 else yaw_ok_vec
        return rgb.copy(), _make_fake_perc(128, 96, body_height_px=101.0, face_vec=vec)

    worker.perception.compose_mode3a_studio_twin = _fake_compose  # type: ignore[method-assign]

    out = worker.process_job(
        {
            "id": "job_pose_34",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_w_mode3a",
                "subject_id": "subj_w",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )
    assert out["status"] == "complete"
    assert seen_seeds == [42, 59]  # Initial seed 42 + 1 retry seed 42+17=59
    assert out["result"]["retried"] is True
    assert out["inter_pass_qa"]["arcface_cosine"] == 0.6
    assert out["inter_pass_qa"]["pose_distinctness"] >= POSE_MIN_DISTINCTNESS_DIFF
    expected_path = pose_avatar_storage_path("subj_w", "three_quarter_turn")
    assert expected_path == "captures/subj_w/poses/three_quarter_turn/avatar_pose.png"
    assert uploaded[-1][0] == expected_path

    # Case B: hand_on_hip (frontal threshold >= 0.65) MUST FAIL when ArcFace=0.60 across all 3 attempts
    seen_seeds.clear()
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=yaw_ok_vec),
    )
    out_fail = worker.process_job(
        {
            "id": "job_pose_hip",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_w_mode3a",
                "subject_id": "subj_w",
                "avatar_uri": str(neutral_path),
                "pose_id": "hand_on_hip",
                "seed": 42,
            },
        }
    )
    assert out_fail["status"] == "failed"
    assert out_fail["stage"] == "failed_qa"
    assert seen_seeds == [42, 59, 76]  # Initial + POSE_MAX_SEED_RETRIES=2 retries (3 attempts total)
    assert compute_avatar_pose_cache_key("av_subj_w_mode3a", "hand_on_hip") not in cached_rows

    # Helper check: height normalization brings out-of-range height within +/-2%
    tall_img = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    tall_img[10:120, 30:66] = (90, 80, 70)
    norm_img = scale_normalize_pose_height(tall_img, current_height_px=110.0, target_height_px=100.0)
    assert norm_img.shape == tall_img.shape


def test_worker_avatar_pose_qa_failure_uploads_debug_artifact_and_resists_upload_error(
    tmp_path: Path,
) -> None:
    from PIL import Image

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="https://supa.example.com",
        supabase_service_key="secret-key",
        synthetic_mode=True,
    )
    supa = Approach2SupabaseClient(
        url="https://supa.example.com",
        service_role_key="secret-key",
        bucket=DEFAULT_STORAGE_BUCKET,
    )
    supa.get_render_cache = MagicMock(return_value=None)  # type: ignore[method-assign]

    upload_posts: List[Dict[str, Any]] = []

    def _fake_post(url: str, headers: Dict[str, str], data: bytes, timeout: int):
        upload_posts.append({"url": url, "headers": headers, "data": data, "timeout": timeout})
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        return resp

    supa.session.post = _fake_post  # type: ignore[method-assign]

    worker = Approach2Worker(cfg, supa=supa)

    neutral_path = tmp_path / "neutral_ref.png"
    neutral_arr = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    neutral_arr[14:114, 28:68] = (120, 110, 105)
    Image.fromarray(neutral_arr).save(neutral_path)

    base_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    low_vec = np.array([0.07, float(np.sqrt(1.0 - 0.07**2)), 0.0, 0.0], dtype=np.float32)

    worker.track1_qwen.generate_avatar_pose = lambda rgb, spec, *, seed=42: rgb.copy()  # type: ignore[method-assign]
    worker.perception.analyze_person = lambda rgb: _make_fake_perc(  # type: ignore[method-assign]
        128, 96, body_height_px=100.0, face_vec=base_vec
    )
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=low_vec),
    )

    out_fail = worker.process_job(
        {
            "id": "job_pose_qa_dbg",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_dbg_mode3a",
                "subject_id": "subj_dbg",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )

    assert out_fail["status"] == "failed"
    assert out_fail["stage"] == "failed_qa"
    assert out_fail["render_uri"] is None

    expected_remote_path = "jobs/job_pose_qa_dbg/avatar_pose_debug_seed42.png"
    expected_upload_url = (
        f"https://supa.example.com/storage/v1/object/{DEFAULT_STORAGE_BUCKET}/{expected_remote_path}"
    )
    expected_public_uri = (
        f"https://supa.example.com/storage/v1/object/authenticated/{DEFAULT_STORAGE_BUCKET}/{expected_remote_path}"
    )
    assert len(upload_posts) == 1
    assert upload_posts[0]["url"] == expected_upload_url
    assert upload_posts[0]["headers"]["Content-Type"] == "image/png"
    assert upload_posts[0]["data"].startswith(b"\x89PNG\r\n\x1a\n")

    assert out_fail["result"]["pose_debug_uri"] == expected_public_uri
    assert out_fail["result"]["pose_debug_size"] == "96x128"
    assert out_fail["result"]["pose_input_uri"] == str(neutral_path)

    qa = out_fail["inter_pass_qa"]
    assert qa["pose_id"] == "three_quarter_turn"
    assert qa["passed"] is False
    assert qa["retried"] is True
    assert qa["seed"] == 42
    assert qa["arcface_cosine"] == 0.07
    assert qa["ip1_arcface"] == 0.07
    assert qa["arcface_threshold"] == 0.45

    # Upload failure MUST NOT crash the QA-failure path
    supa.upload_file = MagicMock(side_effect=RuntimeError("storage timeout"))  # type: ignore[method-assign]
    out_fail_no_upload = worker.process_job(
        {
            "id": "job_pose_qa_dbg_err",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_dbg_mode3a",
                "subject_id": "subj_dbg",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )
    assert out_fail_no_upload["status"] == "failed"
    assert out_fail_no_upload["stage"] == "failed_qa"
    assert out_fail_no_upload["result"]["pose_debug_uri"] is None
    assert out_fail_no_upload["result"]["pose_debug_size"] == "96x128"
    assert out_fail_no_upload["result"]["pose_input_uri"] == str(neutral_path)
    assert out_fail_no_upload["inter_pass_qa"]["passed"] is False
    assert out_fail_no_upload["inter_pass_qa"]["arcface_cosine"] == 0.07
    supa.upload_file.assert_called_once()
    assert supa.upload_file.call_args.args[1] == "jobs/job_pose_qa_dbg_err/avatar_pose_debug_seed42.png"


def test_worker_garment_pose_render_writes_pose_scoped_layer_asset(tmp_path: Path) -> None:
    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    uploaded: List[tuple[str, Path]] = []
    cached_rows: Dict[str, Dict[str, Any]] = {}

    fake_supa = MagicMock()
    fake_supa.get_render_cache.side_effect = lambda ck, engine=None: cached_rows.get(ck)

    def _upload(local_path: Path, remote_path: str) -> str:
        uploaded.append((remote_path, local_path))
        return f"https://cdn.example.com/{remote_path}"

    def _upsert(cache_key: str, outfit_id: str, engine: str, render_uri: str, inter_pass_qa: Dict[str, Any]) -> None:
        cached_rows[cache_key] = {
            "cache_key": cache_key,
            "outfit_id": outfit_id,
            "engine": engine,
            "render_uri": render_uri,
            "inter_pass_qa": inter_pass_qa,
        }

    fake_supa.upload_file.side_effect = _upload
    fake_supa.upsert_render_cache.side_effect = _upsert

    worker = Approach2Worker(cfg, supa=fake_supa)

    from PIL import Image

    pose_twin_path = tmp_path / "pose_twin.png"
    garment_path = tmp_path / "garment.png"
    Image.fromarray(np.full((128, 96, 3), (210, 200, 195), dtype=np.uint8)).save(pose_twin_path)
    Image.fromarray(np.full((64, 64, 3), (40, 90, 150), dtype=np.uint8)).save(garment_path)

    out = worker.process_job(
        {
            "id": "job_gpr_1",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": "av_subj_r_mode3a",
                "subject_id": "subj_r",
                "pose_id": "three_quarter_turn",
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": "g_tee_9",
                "slot": "inner_top",
                "z_index": 20,
                "size": "M",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )

    assert out["status"] == "complete"
    assert out["result"]["pose_id"] == "three_quarter_turn"
    expected_key = engine_layer_key("av_subj_r_mode3a", "g_tee_9", 20, "three_quarter_turn")
    assert out["result"]["layer_cache_key"] == expected_key
    assert expected_key in cached_rows
    assert cached_rows[expected_key]["inter_pass_qa"]["pose_id"] == "three_quarter_turn"
    assert cached_rows[expected_key]["inter_pass_qa"]["asset_kind"] == "layer"

    expected_storage = pose_layer_storage_path(
        "subj_r", "three_quarter_turn", "g_tee_9", 20, slot="inner_top"
    )
    assert expected_storage == "captures/subj_r/poses/three_quarter_turn/layer_20_inner_top_g_tee_9.png"
    assert any(path == expected_storage for path, _ in uploaded)


# ---------------------------------------------------------------------------
# 6. Avatar completion -> proactive P1 pose fan-out (garment-less)
# ---------------------------------------------------------------------------


def test_avatar_complete_enqueues_non_neutral_p1_poses_only_and_is_idempotent(
    monkeypatch,
) -> None:
    repo = Approach2Repository()
    app_mod = _load_engine_app(monkeypatch)
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )
    post_avatar = app.routes_map[("POST", "/v2/avatar")]
    post_reconcile = app.routes_map[("POST", "/v2/fanout/reconcile")]

    # Admit avatar via POST /v2/avatar
    twin = post_avatar(
        AvatarRequest(
            subject_id="subj_av_fan",
            front_image_url="https://cdn.example.com/captures/subj_av_fan/front.jpg",
            mode="mode3a",
        )
    )
    assert twin.job_id is not None

    # Pending avatar job must NOT dispatch any pose fan-out yet
    orch: PoseFanoutOrchestrator = app.state.fanout
    pending_job = repo.get_job(twin.job_id)
    assert pending_job is not None
    assert orch.on_job_observed(pending_job) == {}
    assert [
        j for j in repo.list_jobs_for_subject("subj_av_fan", limit=50) if j["job_type"] == "avatar_pose"
    ] == []

    # Simulate worker completing the avatar job
    twin_uri = f"https://cdn.example.com/jobs/{twin.job_id}/avatar_twin.png"
    repo.update_job(
        twin.job_id,
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": twin_uri,
            "result": {
                "avatar_id": twin.avatar_id,
                "preview_uri": twin_uri,
                "method": "mode3a-real-matte",
            },
        },
    )

    # Subject with newly completed avatar job is discovered by reconcile scan
    assert "subj_av_fan" in repo.list_subjects_needing_reconcile(limit=10)

    # POST /v2/fanout/reconcile immediately enqueues the 2 P1 non-neutral avatar_pose jobs
    rec1 = post_reconcile(
        FanoutReconcileRequest(subject_id="subj_av_fan", job_id=twin.job_id)
    )
    assert rec1.ok is True
    assert rec1.advanced == 1

    all_jobs = repo.list_jobs_for_subject("subj_av_fan", limit=50)
    pose_jobs = [j for j in all_jobs if j["job_type"] == "avatar_pose"]
    render_jobs = [j for j in all_jobs if j["job_type"] == "garment_pose_render"]

    assert len(pose_jobs) == 2
    assert {j["payload"]["pose_id"] for j in pose_jobs} == set(P1_NON_NEUTRAL_POSE_IDS)
    assert NEUTRAL_POSE_ID not in {j["payload"]["pose_id"] for j in pose_jobs}
    assert all(j["payload"]["avatar_id"] == twin.avatar_id for j in pose_jobs)
    assert all(j["payload"]["avatar_uri"] == twin_uri for j in pose_jobs)
    assert all(j["payload"]["chained_garments"] == [] for j in pose_jobs)
    # Garment-less: zero garment_pose_render jobs enqueued
    assert render_jobs == []

    # Dedup flag persisted on the avatar job
    refreshed_av = repo.get_job(twin.job_id)
    assert refreshed_av is not None
    assert refreshed_av["result"].get("pose_fanout_dispatched") is True

    # Strictly idempotent on re-reconcile (direct, on_job_observed, reconcile_subject, and route)
    assert orch.on_avatar_complete(refreshed_av) == {
        "enqueued": [],
        "skipped": ["already_dispatched"],
    }
    assert orch.reconcile_subject("subj_av_fan") == {"advanced": 0, "promoted": 0}
    rec2 = post_reconcile(
        FanoutReconcileRequest(subject_id="subj_av_fan", job_id=twin.job_id)
    )
    assert rec2.advanced == 0
    pose_jobs_after = [
        j for j in repo.list_jobs_for_subject("subj_av_fan", limit=50) if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs_after) == 2


def test_avatar_complete_chains_later_digitize_without_duplicate_pose_generation() -> None:
    repo = Approach2Repository()
    subject_id = "subj_av_chain"
    avatar_id = f"av_{subject_id}_mode3a"
    orch = PoseFanoutOrchestrator(repo)

    av_job = _create_completed_avatar_job(
        repo, subject_id=subject_id, avatar_id=avatar_id
    )
    av_res = orch.reconcile_subject(subject_id)
    assert av_res["advanced"] == 1

    pose_jobs = [
        j for j in repo.list_jobs_for_subject(subject_id, limit=50) if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs) == 2

    # Case A: Garment digitized while avatar_pose jobs are still pending -> dedups & chains (0 new pose jobs)
    dig1 = _create_completed_digitize_job(
        repo, subject_id=subject_id, avatar_id=avatar_id, garment_id="g_tee_pending"
    )
    res_dig1 = orch.on_job_observed(dig1)
    assert res_dig1["enqueued"] == []
    assert set(res_dig1["chained"]) == set(P1_NON_NEUTRAL_POSE_IDS)

    pose_jobs_still = [
        j for j in repo.list_jobs_for_subject(subject_id, limit=50) if j["job_type"] == "avatar_pose"
    ]
    assert len(pose_jobs_still) == 2
    for pj in pose_jobs_still:
        assert [g["garment_id"] for g in pj["payload"]["chained_garments"]] == ["g_tee_pending"]

    # Complete both avatar_pose jobs -> caches pose twins and chains g_tee_pending renders
    for pj in pose_jobs_still:
        pid = pj["payload"]["pose_id"]
        done_pj = repo.update_job(
            str(pj["id"]),
            {
                "status": "complete",
                "stage": "complete",
                "render_uri": f"https://cdn.example.com/captures/{subject_id}/poses/{pid}/avatar_pose.png",
            },
        )
        assert done_pj is not None
        orch.on_job_observed(done_pj)

    # Case B: Second garment digitized after pose twins are cached -> skips pose gen & enqueues renders directly
    dig2 = _create_completed_digitize_job(
        repo,
        subject_id=subject_id,
        avatar_id=avatar_id,
        garment_id="g_jacket_cached",
        slot="outerwear",
    )
    res_dig2 = orch.on_job_observed(dig2)
    assert len(res_dig2["enqueued"]) == 2
    assert all(j["job_type"] == "garment_pose_render" for j in res_dig2["enqueued"])
    assert {j["payload"]["pose_id"] for j in res_dig2["enqueued"]} == set(P1_NON_NEUTRAL_POSE_IDS)

    # Still exactly 2 avatar_pose jobs total across the entire lifecycle
    all_pose_jobs = [
        j for j in repo.list_jobs_for_subject(subject_id, limit=50) if j["job_type"] == "avatar_pose"
    ]
    assert len(all_pose_jobs) == 2


def test_avatar_complete_missing_avatar_uri_skips_cleanly() -> None:
    repo = Approach2Repository()
    subject_id = "subj_av_missing"
    avatar_id = f"av_{subject_id}_mode3a"
    orch = PoseFanoutOrchestrator(repo)

    # Completed avatar job with NO render_uri / preview_uri and NO subject record
    av_job = _create_completed_avatar_job(
        repo,
        subject_id=subject_id,
        avatar_id=avatar_id,
        render_uri="",
    )

    res = orch.on_avatar_complete(av_job)
    assert res == {"enqueued": [], "skipped": ["missing_avatar"]}
    assert orch.reconcile_subject(subject_id) == {"advanced": 0, "promoted": 0, "backfilled": 0}

    all_jobs = repo.list_jobs_for_subject(subject_id, limit=50)
    assert [j for j in all_jobs if j["job_type"] == "avatar_pose"] == []
    assert [j for j in all_jobs if j["job_type"] == "garment_pose_render"] == []

    # Failed avatar job also skipped cleanly
    failed_av = _create_completed_avatar_job(
        repo,
        subject_id="subj_av_failed",
        avatar_id="av_subj_av_failed_mode3a",
        status="failed",
    )
    assert orch.on_job_observed(failed_av) == {}
    assert [
        j
        for j in repo.list_jobs_for_subject("subj_av_failed", limit=50)
        if j["job_type"] == "avatar_pose"
    ] == []


def test_reconcile_backfills_missing_garment_pose_renders_for_cached_poses() -> None:
    """Incident 2026-12-24: pose twins completed with stale `chained_garments` (subject
    purge) leave completed poses with ZERO pose-scoped garment layers. Reconcile must
    re-chain `garment_pose_render` for the subject's CURRENT digitize jobs, idempotently.
    """
    repo = Approach2Repository()
    subject_id = "subj_backfill"
    avatar_id = _seed_subject_with_avatar(repo, subject_id)
    orch = PoseFanoutOrchestrator(repo)

    # Stale chained garment (purged) + a CURRENT digitized garment that never chained
    pose_job = repo.enqueue_job(
        job_type="avatar_pose",
        engine="track1_qwen",
        payload={
            "avatar_id": avatar_id,
            "subject_id": subject_id,
            "pose_id": "three_quarter_turn",
            "chained_garments": [{"garment_id": "g_purged_old"}],
        },
    )
    repo.update_job(
        str(pose_job["id"]),
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": "https://cdn.example.com/captures/subj_backfill/poses/three_quarter_turn/avatar_pose.png",
            "result": {"chain_dispatched": True, "pose_uri": "https://cdn.example.com/captures/subj_backfill/poses/three_quarter_turn/avatar_pose.png"},
        },
    )
    dig = _create_completed_digitize_job(
        repo, subject_id=subject_id, avatar_id=avatar_id, garment_id="g_tee_now"
    )
    # Simulate the incident state: the digitize job's own fan-out hook already fired
    # (marked dispatched) but chained against a stale/purged pose state, so the
    # pose-scoped layer was never rendered. The backfill must catch this case.
    repo.update_job(str(dig["id"]), {"result": {"fanout_dispatched": True}})
    # Closet gate (v2.5): the garment must be a live closet member —
    # i.e. it owns a cached NEUTRAL layer for this avatar.
    repo.save_cached_render(
        cache_key=engine_layer_key(avatar_id, "g_tee_now", 20, NEUTRAL_POSE_ID),
        outfit_id="closet:g_tee_now",
        engine=LAYER_ASSET_ENGINE,
        render_uri="https://cdn.example.com/g_tee_now_neutral.png",
        inter_pass_qa={"asset_kind": "layer"},
    )

    res = orch.reconcile_subject(subject_id)
    assert res["backfilled"] == 1
    renders = [
        j
        for j in repo.list_jobs_for_subject(subject_id, limit=50)
        if j["job_type"] == "garment_pose_render"
    ]
    assert len(renders) == 1
    assert renders[0]["payload"]["garment_id"] == "g_tee_now"
    assert renders[0]["payload"]["pose_id"] == "three_quarter_turn"

    # Idempotent: a second reconcile enqueues nothing new (layer in-flight dedup)
    assert orch.reconcile_subject(subject_id)["backfilled"] == 0


def test_reconcile_skips_garments_without_neutral_closet_layer() -> None:
    """v2.5 closet gate: purged/test garments (no cached neutral layer) must NOT be
    re-chained for pose renders — they are not displayable closet members.
    """
    repo = Approach2Repository()
    subject_id = "subj_skips_stale"
    avatar_id = _seed_subject_with_avatar(repo, subject_id)
    orch = PoseFanoutOrchestrator(repo)

    pose_job = repo.enqueue_job(
        job_type="avatar_pose",
        engine="track1_qwen",
        payload={
            "avatar_id": avatar_id,
            "subject_id": subject_id,
            "pose_id": "three_quarter_turn",
            "chained_garments": [],
        },
    )
    repo.update_job(
        str(pose_job["id"]),
        {
            "status": "complete",
            "stage": "complete",
            "render_uri": "https://cdn.example.com/captures/subj_skips_stale/poses/three_quarter_turn/avatar_pose.png",
        },
    )
    # A completed digitize job for a garment NOT in the closet (no neutral layer),
    # whose original fan-out hook already fired — the exact incident state. (Otherwise
    # the digitize-advance chain would legitimately re-chain it; the closet gate
    # belongs on the backfill path, not the live chain.)
    stale_dig = _create_completed_digitize_job(
        repo, subject_id=subject_id, avatar_id=avatar_id, garment_id="g_purged_test"
    )
    repo.update_job(str(stale_dig["id"]), {"result": {"fanout_dispatched": True}})

    assert orch.reconcile_subject(subject_id)["backfilled"] == 0
    assert [
        j
        for j in repo.list_jobs_for_subject(subject_id, limit=50)
        if j["job_type"] == "garment_pose_render"
    ] == []


def test_worker_reconcile_hook_fires_on_avatar_job_completion(
    tmp_path: Path, monkeypatch
) -> None:
    from PIL import Image

    img_path = tmp_path / "front.png"
    Image.new("RGB", (64, 96), (120, 140, 160)).save(img_path)

    cfg = WorkerConfig(
        cache_dir=tmp_path / "cache",
        supabase_url="https://supa.test",
        supabase_service_key="svc-secret-av",
        engine_url="https://engine.test",
        synthetic_mode=True,
    )
    supa = MagicMock(spec=Approach2SupabaseClient)
    supa.recover_stale_running_jobs.return_value = 0
    supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.test/{remote}"
    avatar_job_row = {
        "id": "job-avatar-hook-1",
        "job_type": "avatar",
        "engine": "perception",
        "payload": {
            "avatar_id": "av_subj_avhook_mode3a",
            "subject_id": "subj_avhook",
            "front_image_url": str(img_path),
            "mode": "mode3a",
        },
    }
    supa.fetch_next_pending_job.return_value = avatar_job_row
    supa.claim_job.return_value = avatar_job_row

    post_calls: List[Dict[str, Any]] = []

    def _fake_post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: int):
        post_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        resp = MagicMock()
        resp.ok = True
        return resp

    monkeypatch.setattr("approach2_worker.worker.requests.post", _fake_post)

    worker = Approach2Worker(cfg, supa=supa)
    worker.run_loop(run_once=True)

    assert len(post_calls) == 1
    assert post_calls[0]["url"] == "https://engine.test/v2/fanout/reconcile"
    assert post_calls[0]["json"] == {
        "job_id": "job-avatar-hook-1",
        "subject_id": "subj_avhook",
    }


def test_generate_avatar_pose_pillarboxes_input_and_preserves_aspect_on_return() -> None:
    """FIX 1: generate_avatar_pose uses _pillarbox_avatar (zero aspect stretch) and un-pads
    before resizing back to the neutral frame dimensions.
    """
    from approach2_worker.perception import PerceptionSuite
    from approach2_worker.track1_synth import Track1QwenEngine
    from approach2_worker.vram_manager import VRAMResidencyManager

    vram = VRAMResidencyManager()
    engine = Track1QwenEngine(
        vram,
        PerceptionSuite(vram, synthetic_mode=True),
        synthetic_mode=False,
    )

    # 9:16 portrait input (576x1024) on #EEF0F3 studio bg with a centered 200x200 red square
    bg = (238, 240, 243)
    src_h, src_w = 1024, 576
    neutral = np.full((src_h, src_w, 3), bg, dtype=np.uint8)
    neutral[412:612, 188:388] = (200, 40, 40)

    captured: Dict[str, Any] = {}

    def _fake_multiref(images, prompt, *, seed=42, width=768, height=1024):
        captured["images"] = images
        captured["prompt"] = prompt
        captured["seed"] = seed
        captured["size"] = (width, height)
        # Identity echo of the 768x1024 pillarboxed canvas
        return np.array(images[0], dtype=np.uint8)

    engine._run_multiref_edit = _fake_multiref  # type: ignore[method-assign]

    out = engine.generate_avatar_pose(neutral, POSE_CATALOG["three_quarter_turn"], seed=77)

    assert captured["size"] == (768, 1024)
    assert captured["seed"] == 77
    assert "Picture 1" in captured["prompt"]
    assert len(captured["images"]) == 1
    in_arr = np.array(captured["images"][0], dtype=np.uint8)
    assert in_arr.shape == (1024, 768, 3)

    # Left/right pillarbox margins (pad_x = (768-576)//2 = 96) carry sampled studio bg
    assert tuple(in_arr[500, 10].tolist()) == bg
    assert tuple(in_arr[500, 757].tolist()) == bg

    # Square inside pillarboxed canvas MUST keep 1:1 aspect ratio (200x200, zero stretch)
    red_in = (in_arr[:, :, 0] > 180) & (in_arr[:, :, 1] < 80)
    ys_in, xs_in = np.where(red_in)
    assert (xs_in.max() - xs_in.min() + 1) == 200
    assert (ys_in.max() - ys_in.min() + 1) == 200

    # Output MUST match neutral frame dims AND preserve the 200x200 square un-squashed
    assert out.shape == (src_h, src_w, 3)
    red_out = (out[:, :, 0] > 180) & (out[:, :, 1] < 80)
    ys_out, xs_out = np.where(red_out)
    assert (xs_out.max() - xs_out.min() + 1) == 200
    assert (ys_out.max() - ys_out.min() + 1) == 200

    # Also verify non-canvas source resolution (e.g. 1080x1920) scales isotropically back
    hi_h, hi_w = 1920, 1080
    neutral_hi = np.full((hi_h, hi_w, 3), bg, dtype=np.uint8)
    neutral_hi[760:1160, 340:740] = (40, 180, 60)  # 400x400 green square
    out_hi = engine.generate_avatar_pose(neutral_hi, {}, seed=11)
    assert "Picture 1" in captured["prompt"]  # fallback prompt also uses Picture 1
    assert out_hi.shape == (hi_h, hi_w, 3)
    green_out = (out_hi[:, :, 1] > 150) & (out_hi[:, :, 0] < 90)
    ys_hi, xs_hi = np.where(green_out)
    w_hi = int(xs_hi.max() - xs_hi.min() + 1)
    h_hi = int(ys_hi.max() - ys_hi.min() + 1)
    assert abs(w_hi - h_hi) <= 4  # preserves 1:1 aspect ratio after uniform down+up scale


def test_pose_prompt_templates_align_with_qwen_picture1_convention() -> None:
    """FIX 2 + Pose Quality: Non-neutral pose prompt templates follow the repo's
    Qwen-Image-Edit-2511 `Picture 1` VLM conditioning convention, enforce clothing
    retention, explicit head-turn / weight-shift directives, and forbid ankle crossing.
    """
    assert POSE_MAX_SEED_RETRIES == 2
    assert POSE_MIN_DISTINCTNESS_DIFF == 8.0

    for pose_id in P1_NON_NEUTRAL_POSE_IDS:
        spec = POSE_CATALOG[pose_id]
        tmpl = spec.prompt_template
        tmpl_l = tmpl.lower()
        assert "Picture 1" in tmpl
        assert "verbatim" in tmpl_l
        # Clothing-retention guardrails on every non-neutral pose
        assert "exact clothing worn in picture 1" in tmpl_l
        assert "t-shirt/top and pants" in tmpl_l
        assert "do not remove or change any clothing" in tmpl_l
        assert "do not cross the legs/ankles unless specified" in tmpl_l
        assert "distinctly different from picture 1 in pose" in tmpl_l

    # three_quarter_turn: full-body + head turning together, face visible, both feet planted
    tq_l = POSE_CATALOG["three_quarter_turn"].prompt_template.lower()
    assert "turn the entire body" in tq_l
    assert "30-degree" in tq_l
    assert "including the head turning with the body" in tq_l
    assert "face must remain clearly visible" in tq_l
    assert "both feet planted" in tq_l

    # hand_on_hip: firm hand on hip, bent elbow, weight visibly shifted, hip tilt, no ankle crossing
    hip_l = POSE_CATALOG["hand_on_hip"].prompt_template.lower()
    assert "one hand firmly on the hip" in hip_l
    assert "bend that arm at the elbow" in hip_l
    assert "shift body weight visibly onto the opposite leg" in hip_l
    assert "hip line tilts" in hip_l
    assert "do not cross the ankles" in hip_l


def test_worker_avatar_pose_distinctness_gate_fails_too_similar_and_uses_three_attempts(
    tmp_path: Path,
) -> None:
    """Distinctness QA gate rejects candidates nearly identical to neutral (even with
    perfect ArcFace & height), logs `pose_distinctness`, retries across all 3 attempts
    (`POSE_MAX_SEED_RETRIES=2`), and passes once a genuinely distinct pose is rendered.
    """
    from PIL import Image

    neutral_arr = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    neutral_arr[14:114, 28:68] = (120, 110, 105)
    distinct_arr = _make_distinct_pose_rgb(neutral_arr)

    # Helper sanity checks (identical -> 0.0; distinct -> >= threshold; RGBA/size mismatch safe)
    assert pose_distinctness_diff(neutral_arr, neutral_arr) == 0.0
    assert pose_distinctness_diff(neutral_arr, distinct_arr) >= POSE_MIN_DISTINCTNESS_DIFF
    rgba_neutral = np.dstack([neutral_arr, np.full((128, 96, 1), 255, dtype=np.uint8)])
    assert pose_distinctness_diff(rgba_neutral, neutral_arr) == 0.0

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    fake_supa = MagicMock()
    fake_supa.get_render_cache.return_value = None
    fake_supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.example.com/{remote}"
    worker = Approach2Worker(cfg, supa=fake_supa)

    neutral_path = tmp_path / "neutral_dist.png"
    Image.fromarray(neutral_arr).save(neutral_path)

    base_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    worker.perception.analyze_person = lambda rgb: _make_fake_perc(  # type: ignore[method-assign]
        128, 96, body_height_px=100.0, face_vec=base_vec
    )
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=base_vec),
    )

    # Case 1: Mock cand == neutral on every attempt (both hand_on_hip & three_quarter_turn)
    for pose_id in P1_NON_NEUTRAL_POSE_IDS:
        seen_seeds: List[int] = []

        def _same_as_neutral(rgb: np.ndarray, spec: Any, *, seed: int = 42) -> np.ndarray:
            seen_seeds.append(seed)
            return rgb.copy()

        worker.track1_qwen.generate_avatar_pose = _same_as_neutral  # type: ignore[method-assign]
        out_fail = worker.process_job(
            {
                "id": f"job_too_similar_{pose_id}",
                "job_type": "avatar_pose",
                "payload": {
                    "avatar_id": "av_subj_dist_mode3a",
                    "subject_id": "subj_dist",
                    "avatar_uri": str(neutral_path),
                    "pose_id": pose_id,
                    "seed": 42,
                },
            }
        )
        assert out_fail["status"] == "failed"
        assert out_fail["stage"] == "failed_qa"
        assert seen_seeds == [42, 59, 76]  # 3 attempts total (POSE_MAX_SEED_RETRIES=2)
        assert "too similar" in str(out_fail["error"]).lower()
        assert "pose too similar to neutral" in str(out_fail["error"]).lower()
        assert out_fail["inter_pass_qa"]["pose_distinctness"] == 0.0
        assert out_fail["inter_pass_qa"]["pose_distinctness_threshold"] == POSE_MIN_DISTINCTNESS_DIFF
        assert out_fail["inter_pass_qa"]["retried"] is True
        assert out_fail["inter_pass_qa"]["passed"] is False

    # Case 2: Attempts 0 & 1 return neutral copy, 3rd attempt (seed 76) returns distinct pose -> passes!
    seen_seeds_rec: List[int] = []

    def _third_time_charm(rgb: np.ndarray, spec: Any, *, seed: int = 42) -> np.ndarray:
        seen_seeds_rec.append(seed)
        if len(seen_seeds_rec) < 3:
            return rgb.copy()
        return _make_distinct_pose_rgb(rgb)

    worker.track1_qwen.generate_avatar_pose = _third_time_charm  # type: ignore[method-assign]
    out_ok = worker.process_job(
        {
            "id": "job_dist_recover_3rd",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_dist_mode3a",
                "subject_id": "subj_dist",
                "avatar_uri": str(neutral_path),
                "pose_id": "hand_on_hip",
                "seed": 42,
            },
        }
    )
    assert out_ok["status"] == "complete"
    assert seen_seeds_rec == [42, 59, 76]
    assert out_ok["inter_pass_qa"]["seed"] == 76
    assert out_ok["inter_pass_qa"]["retried"] is True
    assert out_ok["inter_pass_qa"]["passed"] is True
    assert out_ok["inter_pass_qa"]["pose_distinctness"] >= POSE_MIN_DISTINCTNESS_DIFF


def test_worker_avatar_pose_keeps_highest_arcface_attempt_and_seed(tmp_path: Path) -> None:
    """FIX 3: When multiple avatar_pose attempts fail QA, keep the attempt with the HIGHEST
    arcface (its RGB, QA metrics, and seed for the debug artifact filename).
    """
    import io
    from PIL import Image

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="https://supa.example.com",
        supabase_service_key="secret-key",
        synthetic_mode=True,
    )
    uploaded: List[tuple[str, bytes]] = []
    fake_supa = MagicMock()
    fake_supa.get_render_cache.return_value = None

    def _upload(local_path: Path, remote_path: str) -> str:
        uploaded.append((remote_path, local_path.read_bytes()))
        return f"https://cdn.example.com/{remote_path}"

    fake_supa.upload_file.side_effect = _upload
    worker = Approach2Worker(cfg, supa=fake_supa)

    neutral_path = tmp_path / "neutral_best.png"
    neutral_arr = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    Image.fromarray(neutral_arr).save(neutral_path)

    base_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _vec(cos_val: float) -> np.ndarray:
        return np.array([cos_val, float(np.sqrt(max(0.0, 1.0 - cos_val**2))), 0.0, 0.0], dtype=np.float32)

    worker.perception.analyze_person = lambda rgb: _make_fake_perc(  # type: ignore[method-assign]
        128, 96, body_height_px=100.0, face_vec=base_vec
    )

    # Case A: attempt 0 (seed=42, arcface=0.46) beats attempt 1 (seed=59, arcface=0.07)
    def _gen_by_seed(rgb: np.ndarray, spec: Any, *, seed: int = 42) -> np.ndarray:
        color = (10, 20, 30) if seed == 42 else (210, 220, 230)
        return np.full_like(rgb, color, dtype=np.uint8)

    worker.track1_qwen.generate_avatar_pose = _gen_by_seed  # type: ignore[method-assign]
    scores_a = iter([0.46, 0.07])
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=_vec(next(scores_a))),
    )

    out_a = worker.process_job(
        {
            "id": "job_best_first",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_b_mode3a",
                "subject_id": "subj_b",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )
    # With the 0.45 yaw threshold, attempt 0 (0.46) passes outright — no retry needed.
    assert out_a["status"] == "complete"
    assert out_a["inter_pass_qa"]["seed"] == 42
    assert out_a["inter_pass_qa"]["arcface_cosine"] == 0.46
    assert out_a["inter_pass_qa"]["retried"] is False

    # Case B: attempt 1 (seed=59, arcface=0.51) beats attempt 0 (seed=42, arcface=0.08)
    scores_b = iter([0.08, 0.51])
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=_vec(next(scores_b))),
    )

    out_b = worker.process_job(
        {
            "id": "job_best_second",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_b_mode3a",
                "subject_id": "subj_b",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )
    # Case B: attempt 0 fails (0.08 < 0.45), attempt 1 (0.51) passes -> complete with retried=True
    assert out_b["status"] == "complete"
    assert out_b["inter_pass_qa"]["seed"] == 59
    assert out_b["inter_pass_qa"]["arcface_cosine"] == 0.51
    assert out_b["inter_pass_qa"]["retried"] is True


# ---------------------------------------------------------------------------
# 7. Mosaic-free Track-1 precision & Lightning scheduler steering for pose jobs
# ---------------------------------------------------------------------------


def test_worker_avatar_pose_sets_mosaic_free_precision_and_lightning_steering(
    tmp_path: Path, monkeypatch
) -> None:
    """avatar_pose MUST steer Track1QwenEngine away from plain NF4 (mosaic corruption)
    onto the repo's proven mosaic-free config (`int8` w/ BF16 sensitive skip-modules
    + `lightning_scheduler=True`) via APPROACH2_QWEN_PRECISION and debug_flags,
    while honoring explicit payload overrides.
    """
    import os
    from PIL import Image
    from approach2_worker.track1_synth import (
        POSE_TRACK1_DEFAULT_LIGHTNING_SCHEDULER,
        POSE_TRACK1_DEFAULT_QUANT_MODE,
    )

    monkeypatch.setenv("APPROACH2_QWEN_PRECISION", "nf4")

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    fake_supa = MagicMock()
    fake_supa.get_render_cache.return_value = None
    fake_supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.example.com/{remote}"
    worker = Approach2Worker(cfg, supa=fake_supa)

    neutral_path = tmp_path / "neutral_steer.png"
    Image.fromarray(np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)).save(neutral_path)

    base_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    worker.perception.analyze_person = lambda rgb: _make_fake_perc(  # type: ignore[method-assign]
        128, 96, body_height_px=100.0, face_vec=base_vec
    )
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=base_vec),
    )

    observed: List[Dict[str, Any]] = []

    def _spy_gen_pose(rgb: np.ndarray, spec: Any, *, seed: int = 42) -> np.ndarray:
        observed.append(
            {
                "env_precision": os.environ.get("APPROACH2_QWEN_PRECISION"),
                "debug_flags": dict(worker.track1_qwen.debug_flags),
                "resolved_quant_mode": worker.track1_qwen._resolve_quant_mode(),
            }
        )
        return _make_distinct_pose_rgb(rgb)

    worker.track1_qwen.generate_avatar_pose = _spy_gen_pose  # type: ignore[method-assign]

    # Case A: Default payload (no precision/quant_mode/lightning_scheduler keys) -> mosaic-free defaults
    out = worker.process_job(
        {
            "id": "job_pose_steer_default",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_steer_mode3a",
                "subject_id": "subj_steer",
                "avatar_uri": str(neutral_path),
                "pose_id": "hand_on_hip",
                "seed": 42,
            },
        }
    )
    assert out["status"] == "complete"
    assert len(observed) == 1
    assert observed[0]["env_precision"] == POSE_TRACK1_DEFAULT_QUANT_MODE == "int8"
    assert observed[0]["debug_flags"]["quant_mode"] == "int8"
    assert observed[0]["debug_flags"]["lightning_scheduler"] is POSE_TRACK1_DEFAULT_LIGHTNING_SCHEDULER
    assert observed[0]["debug_flags"]["lightning_scheduler"] is True
    assert observed[0]["resolved_quant_mode"] == "int8"

    # Case B: Explicit payload override (e.g. H3 bf16 40-step oracle control) MUST be honored
    observed.clear()
    out_h3 = worker.process_job(
        {
            "id": "job_pose_steer_h3",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_steer_mode3a",
                "subject_id": "subj_steer",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "precision": "bf16",
                "lora_off_40step": True,
                "lightning_scheduler": False,
                "seed": 42,
            },
        }
    )
    assert out_h3["status"] == "complete"
    assert len(observed) == 1
    assert observed[0]["env_precision"] == "bf16"
    assert observed[0]["debug_flags"]["quant_mode"] == "bf16"
    assert observed[0]["debug_flags"]["lora_off_40step"] is True
    assert observed[0]["debug_flags"]["lightning_scheduler"] is False
    assert observed[0]["resolved_quant_mode"] == "bf16"


def test_worker_garment_pose_render_sets_identical_track1_pose_steering(
    tmp_path: Path, monkeypatch
) -> None:
    """garment_pose_render MUST apply the identical Track-1 precision + lightning_scheduler
    steering on self.track1_qwen (passed as track1_fallback into Track2OcclusionDAG).
    """
    import os
    from PIL import Image
    from approach2_worker import worker as worker_mod

    monkeypatch.setenv("APPROACH2_QWEN_PRECISION", "nf4")

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    fake_supa = MagicMock()
    fake_supa.get_render_cache.return_value = None
    fake_supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.example.com/{remote}"
    worker = Approach2Worker(cfg, supa=fake_supa)

    pose_twin_path = tmp_path / "pose_twin_steer.png"
    garment_path = tmp_path / "garment_steer.png"
    Image.fromarray(np.full((128, 96, 3), (210, 200, 195), dtype=np.uint8)).save(pose_twin_path)
    Image.fromarray(np.full((64, 64, 3), (40, 90, 150), dtype=np.uint8)).save(garment_path)

    captured_dag_steering: List[Dict[str, Any]] = []
    orig_dag_cls = worker_mod.Track2OcclusionDAG

    class _SpyDAG(orig_dag_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            t1 = self.track1_fallback
            captured_dag_steering.append(
                {
                    "env_precision": os.environ.get("APPROACH2_QWEN_PRECISION"),
                    "debug_flags": dict(getattr(t1, "debug_flags", {}) or {}),
                    "resolved_quant_mode": t1._resolve_quant_mode(),
                }
            )

    monkeypatch.setattr(worker_mod, "Track2OcclusionDAG", _SpyDAG)

    out = worker.process_job(
        {
            "id": "job_gpr_steer_1",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": "av_subj_gs_mode3a",
                "subject_id": "subj_gs",
                "pose_id": "hand_on_hip",
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": "g_legwear_1",
                "slot": "legwear",
                "z_index": 15,
                "size": "M",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )

    assert out["status"] == "complete"
    assert len(captured_dag_steering) == 1
    assert captured_dag_steering[0]["env_precision"] == "int8"
    assert captured_dag_steering[0]["debug_flags"]["quant_mode"] == "int8"
    assert captured_dag_steering[0]["debug_flags"]["lightning_scheduler"] is True
    assert captured_dag_steering[0]["resolved_quant_mode"] == "int8"


def test_generate_avatar_pose_direct_and_multiref_edit_steering_contract(monkeypatch) -> None:
    """Verify:
    1. Direct generate_avatar_pose() upgrades plain NF4/empty debug_flags to mosaic-free
       `int8` + `lightning_scheduler=True` for the pass and restores debug_flags after.
    2. _run_multiref_edit configures FlowMatchEulerDiscreteScheduler when lightning_scheduler=True,
       passes negative_prompt=' ' whenever lora_off_40step=True OR true_cfg_scale > 1.0,
       and falls back cleanly from int8 -> nf4_safe_all on CUDA OOM.
    """
    import math
    from PIL import Image
    from approach2_worker.perception import PerceptionSuite
    from approach2_worker.track1_synth import Track1QwenEngine
    from approach2_worker.vram_manager import VRAMResidencyManager

    monkeypatch.setenv("APPROACH2_QWEN_PRECISION", "nf4")
    monkeypatch.setenv("APPROACH2_QWEN_CFG", "1.0")

    vram = VRAMResidencyManager()
    engine = Track1QwenEngine(
        vram,
        PerceptionSuite(vram, synthetic_mode=True),
        synthetic_mode=False,
    )
    assert engine.debug_flags == {}

    # Part 1: direct generate_avatar_pose enforces mosaic-free steering & restores debug_flags
    seen_inside: Dict[str, Any] = {}

    def _spy_multiref(images, prompt, *, seed=42, width=768, height=1024):
        seen_inside["debug_flags"] = dict(engine.debug_flags)
        seen_inside["resolved_quant_mode"] = engine._resolve_quant_mode()
        return np.array(images[0], dtype=np.uint8)

    engine._run_multiref_edit = _spy_multiref  # type: ignore[method-assign]
    neutral = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    engine.generate_avatar_pose(neutral, POSE_CATALOG["hand_on_hip"], seed=42)

    assert seen_inside["debug_flags"]["quant_mode"] == "int8"
    assert seen_inside["debug_flags"]["lightning_scheduler"] is True
    assert seen_inside["resolved_quant_mode"] == "int8"
    assert engine.debug_flags == {}  # cleanly restored

    # Part 2: exercise real _run_multiref_edit with mocked diffusers/torch
    vram2 = VRAMResidencyManager()
    engine2 = Track1QwenEngine(
        vram2,
        PerceptionSuite(vram2, synthetic_mode=True),
        synthetic_mode=False,
    )

    scheduler_configs: List[Dict[str, Any]] = []
    pipe_calls: List[Dict[str, Any]] = []
    load_modes: List[str] = []

    class _FakeScheduler:
        def __init__(self, cfg: Dict[str, Any]) -> None:
            self.config = dict(cfg)

        @classmethod
        def from_config(cls, cfg: Dict[str, Any]) -> "_FakeScheduler":
            scheduler_configs.append(dict(cfg))
            return cls(cfg)

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.FlowMatchEulerDiscreteScheduler = _FakeScheduler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    class _FakeGen:
        def manual_seed(self, _s: int) -> "_FakeGen":
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
    )
    fake_torch.Generator = lambda device="cpu": _FakeGen()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakePipe:
        def __init__(self) -> None:
            self.scheduler = _FakeScheduler({"default": True})
            self.lora_enabled = True

        def disable_lora(self) -> None:
            self.lora_enabled = False

        def enable_lora(self) -> None:
            self.lora_enabled = True

        def __call__(self, **kwargs: Any) -> Any:
            pipe_calls.append(dict(kwargs))
            out_img = Image.new("RGB", (kwargs["width"], kwargs["height"]), (180, 185, 190))
            return types.SimpleNamespace(images=[out_img])

    oom_once = {"armed": False}

    def _fake_load_pipeline() -> _FakePipe:
        qm = engine2._resolve_quant_mode()
        load_modes.append(qm)
        if oom_once["armed"] and qm == "int8":
            oom_once["armed"] = False
            raise RuntimeError("CUDA out of memory. Tried to allocate 5.29 GiB")
        engine2._loaded_quant_mode = qm
        engine2._default_scheduler_config = {"default": True}
        engine2.last_lora_note = "loaded:lightning8"
        return _FakePipe()

    engine2._load_pipeline = _fake_load_pipeline  # type: ignore[method-assign]
    sample_pil = Image.new("RGB", (64, 96), (238, 240, 243))

    # Case A: Pose default (int8 + lightning_scheduler=True, cfg=1.0)
    engine2.debug_flags = {"quant_mode": "int8", "lightning_scheduler": True}
    engine2._run_multiref_edit([sample_pil], "Repose Picture 1", seed=42, width=64, height=96)
    assert load_modes[-1] == "int8"
    assert scheduler_configs[-1]["shift_terminal"] is None
    assert math.isclose(scheduler_configs[-1]["base_shift"], math.log(3))
    assert math.isclose(scheduler_configs[-1]["max_shift"], math.log(3))
    assert pipe_calls[-1]["num_inference_steps"] == 8
    assert pipe_calls[-1]["true_cfg_scale"] == 1.0
    assert pipe_calls[-1]["negative_prompt"] is None

    # Case B: H3 control (lora_off_40step=True) -> 40 steps, cfg=4.0, negative_prompt=" "
    engine2.debug_flags = {"quant_mode": "int8", "lora_off_40step": True, "lightning_scheduler": True}
    engine2._run_multiref_edit([sample_pil], "Repose Picture 1", seed=42, width=64, height=96)
    assert scheduler_configs[-1] == {"default": True}
    assert pipe_calls[-1]["num_inference_steps"] == 40
    assert pipe_calls[-1]["true_cfg_scale"] == 4.0
    assert pipe_calls[-1]["negative_prompt"] == " "

    # Case C: Non-control true_cfg_scale > 1.0 -> negative_prompt=" " MUST still be passed
    monkeypatch.setenv("APPROACH2_QWEN_CFG", "2.5")
    engine2.debug_flags = {"quant_mode": "int8", "lightning_scheduler": True}
    engine2._run_multiref_edit([sample_pil], "Repose Picture 1", seed=42, width=64, height=96)
    assert pipe_calls[-1]["true_cfg_scale"] == 2.5
    assert pipe_calls[-1]["negative_prompt"] == " "

    # Case D: CUDA OOM loading int8 (e.g. 24GB 4090) -> falls back cleanly to nf4_safe_all
    monkeypatch.setenv("APPROACH2_QWEN_CFG", "1.0")
    vram2.evict(engine2.group_name)
    engine2._loaded_quant_mode = None
    oom_once["armed"] = True
    load_modes.clear()
    engine2.debug_flags = {"quant_mode": "int8", "lightning_scheduler": True}
    engine2._run_multiref_edit([sample_pil], "Repose Picture 1", seed=42, width=64, height=96)
    assert load_modes == ["int8", "nf4_safe_all"]
    assert engine2._loaded_quant_mode == "nf4_safe_all"


# ---------------------------------------------------------------------------
# 8. GPU routing for pose jobs (L40 48GB), no-L40 wait, & worker pose_requires_l40
# ---------------------------------------------------------------------------


def test_choose_gpu_for_pending_routes_pose_jobs_to_l40_and_preserves_4090_jobs() -> None:
    from approach2_engine.autoscaler import (
        GPU_4090,
        GPU_L40,
        choose_gpu_for_pending,
    )

    assert GPU_L40 == "NVIDIA L40"
    assert GPU_4090 == "NVIDIA GeForce RTX 4090"

    # Pose jobs MUST resolve to NVIDIA L40 (even when garment_pose_render uses engine='track2_vton')
    assert choose_gpu_for_pending([{"job_type": "avatar_pose", "engine": "track1_qwen"}]) == GPU_L40
    assert choose_gpu_for_pending([{"job_type": "avatar_pose"}]) == GPU_L40
    assert (
        choose_gpu_for_pending([{"job_type": "garment_pose_render", "engine": "track2_vton"}])
        == GPU_L40
    )
    assert choose_gpu_for_pending([{"job_type": "garment_pose_render"}]) == GPU_L40
    assert (
        choose_gpu_for_pending(
            [
                {"job_type": "garment_digitize", "engine": "perception"},
                {"job_type": "avatar_pose", "engine": "track1_qwen"},
            ]
        )
        == GPU_L40
    )

    # Track-1 outfit_render still resolves to L40
    assert choose_gpu_for_pending([{"job_type": "outfit_render", "engine": "track1_qwen"}]) == GPU_L40
    assert choose_gpu_for_pending([{"job_type": "outfit_render", "engine": "auto"}]) == GPU_L40

    # Avatar, perception, digitize, vlm_audit, and track2_* outfit_render stay on RTX 4090
    assert choose_gpu_for_pending([{"job_type": "avatar", "engine": "perception"}]) == GPU_4090
    assert choose_gpu_for_pending([{"job_type": "avatar", "engine": "track1_qwen"}]) == GPU_4090
    assert choose_gpu_for_pending([{"job_type": "garment_digitize", "engine": "perception"}]) == GPU_4090
    assert choose_gpu_for_pending([{"job_type": "measure", "engine": "perception"}]) == GPU_4090
    assert choose_gpu_for_pending([{"job_type": "vlm_audit", "engine": "perception"}]) == GPU_4090
    assert (
        choose_gpu_for_pending([{"job_type": "outfit_render", "engine": "track2_vton"}])
        == GPU_4090
    )
    assert (
        choose_gpu_for_pending([{"job_type": "outfit_render", "engine": "track2_dag_fashn15"}])
        == GPU_4090
    )
    assert choose_gpu_for_pending([]) == GPU_4090


def test_autoscaler_waits_without_spawning_4090_when_l40_unavailable_for_pose_jobs(
    monkeypatch,
) -> None:
    from approach2_engine.autoscaler import (
        GPU_4090,
        GPU_A100_80,
        GPU_L40,
        ManagedPod,
        RunPodAutoscaler,
    )

    repo = Approach2Repository()
    repo.use_supabase = True
    pending_box: Dict[str, List[Dict[str, Any]]] = {
        "jobs": [
            {"id": "p1", "job_type": "avatar_pose", "engine": "track1_qwen"},
            {"id": "p2", "job_type": "avatar_pose", "engine": "track1_qwen"},
        ]
    }
    repo.list_pending_queued_jobs = MagicMock(side_effect=lambda: list(pending_box["jobs"]))  # type: ignore[method-assign]
    repo.list_active_jobs = MagicMock(side_effect=lambda: list(pending_box["jobs"]))  # type: ignore[method-assign]

    cfg = EngineConfig(
        supabase_url="https://supa.test",
        supabase_service_key="svc-key",
        gemini_api_key="",
        vlm_provider="none",
        runpod_api_key="rp-test-key",
        autoscaler_max_pods=2,
        autoscaler_gpu_cooldown_sec=600,
        autoscaler_pose_wait_telemetry_sec=300,
    )
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)
    autoscaler._bootstrap_b64 = "ZHVtbXk="

    live_pods: List[Dict[str, Any]] = []
    spawn_attempts: List[str] = []
    gpu_available = {GPU_L40: False, GPU_A100_80: False, GPU_4090: True}

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _fake_spawn(_cfg, gpu_id: str, run_id: str, _b64: str) -> Dict[str, Any]:
        spawn_attempts.append(gpu_id)
        if not gpu_available.get(gpu_id, True):
            raise RuntimeError(
                f"RunPod GraphQL error: [{{\"message\": \"no {gpu_id} supply\", "
                f"\"extensions\": {{\"code\": \"SUPPLY_CONSTRAINT\"}}}}]"
            )
        cost = {GPU_L40: 0.82, GPU_A100_80: 1.19, GPU_4090: 0.89}.get(gpu_id, 0.89)
        pod = {
            "id": f"pod-{len(spawn_attempts)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": cost,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _fake_spawn)

    # Tick 1: L40 dry + A100-80 dry -> tries L40 then A100-80 same tick, NEVER 4090 -> waiting_l40
    t0 = 20_000.0
    s1 = autoscaler.reconcile_once_sync(now=t0)
    assert s1["action"] == "waiting_l40"
    assert s1["waiting_gpu"] == GPU_L40
    assert s1["pods"] == 0
    assert spawn_attempts == [GPU_L40, GPU_A100_80]
    assert GPU_4090 not in spawn_attempts
    assert len(autoscaler._managed_pods) == 0

    # Tick 2 (15s later, inside 10-min cooldown): skips both known-dry tiers -> 0 GraphQL calls
    pending_box["jobs"] = [{"id": "gpr1", "job_type": "garment_pose_render", "engine": "track2_vton"}]
    s2 = autoscaler.reconcile_once_sync(now=t0 + 15.0)
    assert s2["action"] == "waiting_l40"
    assert spawn_attempts == [GPU_L40, GPU_A100_80]
    assert s2["tiers_tried"] == []
    assert s2["tiers_skipped_cooldown"] == [GPU_L40, GPU_A100_80]
    assert len(autoscaler._managed_pods) == 0

    # Tick 3 (after 10-min cooldown expires): L40 becomes available -> spawns L40 first
    gpu_available[GPU_L40] = True
    s3 = autoscaler.reconcile_once_sync(now=t0 + 605.0)
    assert s3["action"].startswith("spawned:")
    assert s3["pods"] == 1
    assert spawn_attempts == [GPU_L40, GPU_A100_80, GPU_L40]
    spawned_mp = next(iter(autoscaler._managed_pods.values()))
    assert spawned_mp.gpu_id == GPU_L40
    assert spawned_mp.cost_per_hr == 0.82

    # Tick 4: When a 4090 is ALREADY running and pose jobs arrive, L40 + A100-80 dry
    # MUST NOT spawn a duplicate 4090
    live_pods[:] = [
        {
            "id": "pod-4090",
            "name": "a2-worker-as-4090",
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": GPU_4090},
        }
    ]
    autoscaler._managed_pods = {
        "pod-4090": ManagedPod(
            pod_id="pod-4090",
            name="a2-worker-as-4090",
            gpu_id=GPU_4090,
            spawned_at=t0 + 605.0,
            cost_per_hr=0.89,
        )
    }
    autoscaler._last_spawn_ts = t0 + 605.0
    gpu_available[GPU_L40] = False
    gpu_available[GPU_A100_80] = False
    spawn_attempts.clear()
    pending_box["jobs"] = [
        {"id": "p3", "job_type": "avatar_pose", "engine": "track1_qwen"},
        {"id": "d1", "job_type": "garment_digitize", "engine": "perception"},
    ]
    s4 = autoscaler.reconcile_once_sync(now=t0 + 660.0)
    assert s4["action"] == "waiting_l40"
    assert spawn_attempts == [GPU_L40, GPU_A100_80]
    assert set(autoscaler._managed_pods.keys()) == {"pod-4090"}

    # Tick 5: Non-pose Track-1 outfit_render after cooldown expires still falls back L40 -> 4090
    live_pods.clear()
    autoscaler._managed_pods.clear()
    autoscaler._last_spawn_ts = 0.0
    spawn_attempts.clear()
    pending_box["jobs"] = [{"id": "or1", "job_type": "outfit_render", "engine": "track1_qwen"}]
    s5 = autoscaler.reconcile_once_sync(now=t0 + 1300.0)
    assert s5["action"].startswith("spawned:")
    assert spawn_attempts == [GPU_L40, GPU_4090]


def test_pose_gpu_ladder_a100_same_tick_fallback_cooldown_and_wait_telemetry(
    monkeypatch,
) -> None:
    """Verify full 3-tier pose availability strategy:
    1. L40 SUPPLY_CONSTRAINT -> A100-80GB tried on the SAME tick and spawned.
    2. Cooldown skips known-dry L40 within 10 min while STILL trying A100-80GB.
    3. Both L40 + A100-80 dry -> settles into `waiting_l40`; emits telemetry log line
       once wait exceeds threshold with per-tier status; retries L40 after 10-min cooldown.
    4. `_spawn_runpod_worker` injects `GPU_LABEL` (`L40`, `A100-80`, `RTX-4090`) and
       scaled VRAM env limits into the RunPod mutation payload.
    """
    from approach2_engine.autoscaler import (
        GPU_4090,
        GPU_A100_80,
        GPU_L40,
        POSE_GPU_LADDER,
        RunPodAutoscaler,
        _spawn_runpod_worker,
        gpu_label_for_type,
    )

    assert GPU_A100_80 == "NVIDIA A100 80GB PCIe"
    assert POSE_GPU_LADDER == (GPU_L40, GPU_A100_80)
    assert gpu_label_for_type(GPU_L40) == "L40"
    assert gpu_label_for_type(GPU_A100_80) == "A100-80"
    assert gpu_label_for_type(GPU_4090) == "RTX-4090"

    repo = Approach2Repository()
    repo.use_supabase = True
    pending_box: Dict[str, List[Dict[str, Any]]] = {
        "jobs": [{"id": "pose_1", "job_type": "avatar_pose", "engine": "track1_qwen"}]
    }
    repo.list_pending_queued_jobs = MagicMock(side_effect=lambda: list(pending_box["jobs"]))  # type: ignore[method-assign]
    repo.list_active_jobs = MagicMock(side_effect=lambda: list(pending_box["jobs"]))  # type: ignore[method-assign]

    cfg = EngineConfig(
        supabase_url="https://supa.test",
        supabase_service_key="svc-key",
        gemini_api_key="",
        vlm_provider="none",
        runpod_api_key="rp-test-key",
        autoscaler_max_pods=2,
        autoscaler_gpu_cooldown_sec=600,
        autoscaler_pose_wait_telemetry_sec=300,
    )
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)
    autoscaler._bootstrap_b64 = "ZHVtbXk="

    live_pods: List[Dict[str, Any]] = []
    spawn_attempts: List[str] = []
    gpu_available = {GPU_L40: False, GPU_A100_80: True}

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _fake_spawn(_cfg, gpu_id: str, run_id: str, _b64: str) -> Dict[str, Any]:
        spawn_attempts.append(gpu_id)
        if not gpu_available.get(gpu_id, False):
            raise RuntimeError(
                f"RunPod GraphQL error: [{{\"message\": \"There are no longer any instances available\", "
                f"\"extensions\": {{\"code\": \"SUPPLY_CONSTRAINT\"}}}}]"
            )
        pod = {
            "id": f"pod-{len(spawn_attempts)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": 0.82 if gpu_id == GPU_L40 else 1.19,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _fake_spawn)

    # 1) L40 dry with SUPPLY_CONSTRAINT -> A100-80GB tried SAME tick and spawned
    t0 = 50_000.0
    s1 = autoscaler.reconcile_once_sync(now=t0)
    assert s1["action"].startswith("spawned:")
    assert s1["spawned_gpu"] == GPU_A100_80
    assert s1["gpu_label"] == "A100-80"
    assert spawn_attempts == [GPU_L40, GPU_A100_80]
    assert autoscaler.is_gpu_in_cooldown(GPU_L40, now=t0 + 1.0) is True
    assert autoscaler.is_gpu_in_cooldown(GPU_A100_80, now=t0 + 1.0) is False

    # While the A100-80 pod is running, a subsequent tick MUST NOT spawn a 2nd pose pod
    spawn_attempts.clear()
    s1b = autoscaler.reconcile_once_sync(now=t0 + 60.0)
    assert s1b["action"] == "noop"
    assert spawn_attempts == []

    # 2) Pod finishes & exits; 3 min later (< 10 min L40 cooldown) a new pose job arrives ->
    #    L40 is skipped via cooldown cache, A100-80GB is tried directly!
    live_pods.clear()
    autoscaler._managed_pods.clear()
    spawn_attempts.clear()
    s2 = autoscaler.reconcile_once_sync(now=t0 + 180.0)
    assert s2["action"].startswith("spawned:")
    assert s2["spawned_gpu"] == GPU_A100_80
    assert s2["tiers_skipped_cooldown"] == [GPU_L40]
    assert s2["tiers_tried"] == [GPU_A100_80]
    assert spawn_attempts == [GPU_A100_80]

    # 3) Now BOTH tiers are dry (L40 still in cooldown, A100-80 hits SUPPLY_CONSTRAINT) -> waiting_l40
    live_pods.clear()
    autoscaler._managed_pods.clear()
    gpu_available[GPU_A100_80] = False
    spawn_attempts.clear()
    s3 = autoscaler.reconcile_once_sync(now=t0 + 240.0)
    assert s3["action"] == "waiting_l40"
    assert s3["tiers_skipped_cooldown"] == [GPU_L40]
    assert s3["tiers_tried"] == [GPU_A100_80]
    assert spawn_attempts == [GPU_A100_80]
    assert s3["pose_wait_sec"] == 0.0
    assert not s3.get("pose_wait_telemetry_emitted")

    # 4) 5+ minutes later (t0 + 550, wait = 310s >= 300s threshold):
    #    Both still in cooldown (L40 expires at t0+600, A100 at t0+840) -> 0 spawn calls,
    #    and TELEMETRY pose_wait_exceeded log line is emitted with tier status!
    spawn_attempts.clear()
    s4 = autoscaler.reconcile_once_sync(now=t0 + 550.0)
    assert s4["action"] == "waiting_l40"
    assert spawn_attempts == []
    assert s4["pose_wait_sec"] == 310.0
    assert s4.get("pose_wait_telemetry_emitted") is True
    telemetry_lines = [ev for ev in autoscaler._events if "TELEMETRY pose_wait_exceeded" in ev]
    assert len(telemetry_lines) == 1
    assert "L40=" in telemetry_lines[0]
    assert "A100-80=" in telemetry_lines[0]

    # 5) At t0 + 605s: L40 cooldown expired (605 >= 600), A100-80 STILL in cooldown (605 - 240 = 365 < 600)
    #    -> L40 is probed again while A100-80 is skipped!
    gpu_available[GPU_L40] = True
    spawn_attempts.clear()
    s5 = autoscaler.reconcile_once_sync(now=t0 + 605.0)
    assert s5["action"].startswith("spawned:")
    assert s5["spawned_gpu"] == GPU_L40
    assert spawn_attempts == [GPU_L40]
    assert autoscaler._pose_wait_since is None

    # 6) Verify `_spawn_runpod_worker` passes `GPU_LABEL` and VRAM ceiling env vars in GraphQL input
    captured_inputs: List[Dict[str, Any]] = []

    def _fake_gql(_key: str, _q: str, variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        assert variables is not None
        captured_inputs.append(variables["input"])
        return {"data": {"podFindAndDeployOnDemand": {"id": "pod-gql-1", "costPerHr": 1.19}}}

    monkeypatch.setattr("approach2_engine.autoscaler._runpod_gql", _fake_gql)
    _spawn_runpod_worker(cfg, GPU_A100_80, "run_a100", "ZHVtbXk=")
    _spawn_runpod_worker(cfg, GPU_L40, "run_l40", "ZHVtbXk=")
    _spawn_runpod_worker(cfg, GPU_4090, "run_4090", "ZHVtbXk=")

    env_a100 = {e["key"]: e["value"] for e in captured_inputs[0]["env"]}
    env_l40 = {e["key"]: e["value"] for e in captured_inputs[1]["env"]}
    env_4090 = {e["key"]: e["value"] for e in captured_inputs[2]["env"]}

    assert captured_inputs[0]["gpuTypeId"] == GPU_A100_80
    assert env_a100["GPU_LABEL"] == "A100-80"
    assert env_a100["APPROACH2_TOTAL_VRAM_GB"] == "80.0"
    assert env_a100["APPROACH2_PEAK_VRAM_GB"] == "75.0"

    assert captured_inputs[1]["gpuTypeId"] == GPU_L40
    assert env_l40["GPU_LABEL"] == "L40"
    assert env_l40["APPROACH2_TOTAL_VRAM_GB"] == "48.0"

    assert captured_inputs[2]["gpuTypeId"] == GPU_4090
    assert env_4090["GPU_LABEL"] == "RTX-4090"
    assert env_4090["APPROACH2_TOTAL_VRAM_GB"] == "24.0"


def test_worker_pose_precision_steering_selects_bf16_on_a100_80_and_int8_on_l40(
    tmp_path: Path, monkeypatch
) -> None:
    """Worker pose handler MUST read `GPU_LABEL` env var to pick `quant_mode='bf16'`
    on A100-80 (H3 oracle config) and `quant_mode='int8'` on L40, while preserving
    the mosaic-free floor assert (`pose_requires_l40` only below `int8`).
    """
    import os
    from PIL import Image
    from approach2_worker.track1_synth import default_pose_quant_mode_for_gpu

    assert default_pose_quant_mode_for_gpu("A100-80") == "bf16"
    assert default_pose_quant_mode_for_gpu("NVIDIA A100 80GB PCIe") == "bf16"
    assert default_pose_quant_mode_for_gpu("L40") == "int8"
    assert default_pose_quant_mode_for_gpu("NVIDIA L40") == "int8"
    assert default_pose_quant_mode_for_gpu("") == "int8"

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    fake_supa = MagicMock()
    fake_supa.get_render_cache.return_value = None
    fake_supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.example.com/{remote}"
    worker = Approach2Worker(cfg, supa=fake_supa)

    neutral_path = tmp_path / "neutral_gpu_label.png"
    Image.fromarray(np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)).save(neutral_path)

    base_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    worker.perception.analyze_person = lambda rgb: _make_fake_perc(  # type: ignore[method-assign]
        128, 96, body_height_px=100.0, face_vec=base_vec
    )
    worker.perception.compose_mode3a_studio_twin = lambda rgb: (  # type: ignore[method-assign]
        rgb.copy(),
        _make_fake_perc(128, 96, body_height_px=100.0, face_vec=base_vec),
    )

    observed: List[Dict[str, Any]] = []

    def _spy_gen_pose(rgb: np.ndarray, spec: Any, *, seed: int = 42) -> np.ndarray:
        observed.append(
            {
                "gpu_label": os.environ.get("GPU_LABEL"),
                "env_precision": os.environ.get("APPROACH2_QWEN_PRECISION"),
                "quant_mode": worker.track1_qwen.debug_flags.get("quant_mode"),
                "resolved_quant_mode": worker.track1_qwen._resolve_quant_mode(),
                "pose_require_mosaic_free": worker.track1_qwen.debug_flags.get("pose_require_mosaic_free"),
            }
        )
        return _make_distinct_pose_rgb(rgb)

    worker.track1_qwen.generate_avatar_pose = _spy_gen_pose  # type: ignore[method-assign]

    # Case 1: GPU_LABEL=A100-80 -> selects bf16 steering (with mosaic-free floor still enforced)
    monkeypatch.setenv("APPROACH2_QWEN_PRECISION", "nf4")
    monkeypatch.setenv("GPU_LABEL", "A100-80")
    out_a100 = worker.process_job(
        {
            "id": "job_pose_a100",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_gl_mode3a",
                "subject_id": "subj_gl",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )
    assert out_a100["status"] == "complete"
    assert observed[-1]["gpu_label"] == "A100-80"
    assert observed[-1]["env_precision"] == "bf16"
    assert observed[-1]["quant_mode"] == "bf16"
    assert observed[-1]["resolved_quant_mode"] == "bf16"
    assert observed[-1]["pose_require_mosaic_free"] is True

    # Case 2: GPU_LABEL=L40 -> selects int8 steering (with mosaic-free floor still enforced)
    monkeypatch.setenv("APPROACH2_QWEN_PRECISION", "nf4")
    monkeypatch.setenv("GPU_LABEL", "L40")
    out_l40 = worker.process_job(
        {
            "id": "job_pose_l40",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_gl_mode3a",
                "subject_id": "subj_gl",
                "avatar_uri": str(neutral_path),
                "pose_id": "hand_on_hip",
                "seed": 42,
            },
        }
    )
    assert out_l40["status"] == "complete"
    assert observed[-1]["gpu_label"] == "L40"
    assert observed[-1]["env_precision"] == "int8"
    assert observed[-1]["quant_mode"] == "int8"
    assert observed[-1]["resolved_quant_mode"] == "int8"
    assert observed[-1]["pose_require_mosaic_free"] is True


def test_worker_pose_path_fails_fast_with_pose_requires_l40_below_int8(
    tmp_path: Path, monkeypatch
) -> None:
    """On the pose path (`avatar_pose` and `garment_pose_render`), Track-1 MUST fail fast
    with `error == 'pose_requires_l40'` whenever quantization or CUDA OOM fallback would
    land below the mosaic-free `int8` floor (e.g. `nf4` / `nf4_safe_all`), without wasting
    seed retries or QA cycles.
    """
    import pytest
    from PIL import Image
    from approach2_worker import worker as worker_mod
    from approach2_worker.perception import PerceptionSuite
    from approach2_worker.track1_synth import (
        POSE_REQUIRES_L40_ERROR,
        PoseRequiresL40Error,
        Track1QwenEngine,
    )
    from approach2_worker.vram_manager import VRAMResidencyManager

    class _FakeScheduler:
        def __init__(self, cfg: Dict[str, Any]) -> None:
            self.config = dict(cfg)

        @classmethod
        def from_config(cls, cfg: Dict[str, Any]) -> "_FakeScheduler":
            return cls(cfg)

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.FlowMatchEulerDiscreteScheduler = _FakeScheduler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    class _FakeGen:
        def manual_seed(self, _s: int) -> "_FakeGen":
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
    )
    fake_torch.Generator = lambda device="cpu": _FakeGen()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # --- Part A: Direct generate_avatar_pose OOM & floor checks ---
    vram = VRAMResidencyManager()
    engine = Track1QwenEngine(
        vram,
        PerceptionSuite(vram, synthetic_mode=True),
        synthetic_mode=False,
    )
    neutral = np.full((128, 96, 3), (238, 240, 243), dtype=np.uint8)
    load_modes: List[str] = []
    oom_load_modes: set[str] = {"int8"}
    oom_forward = {"armed": False}

    class _FakePipe:
        def __init__(self) -> None:
            self.scheduler = _FakeScheduler({"default": True})

        def enable_lora(self) -> None:
            pass

        def __call__(self, **kwargs: Any) -> Any:
            if oom_forward["armed"]:
                raise RuntimeError("CUDA out of memory during transformer forward")
            return types.SimpleNamespace(
                images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (200, 200, 200))]
            )

    def _fake_load() -> _FakePipe:
        qm = engine._resolve_quant_mode()
        load_modes.append(qm)
        if qm in oom_load_modes:
            raise RuntimeError("CUDA out of memory. Tried to allocate 5.29 GiB")
        engine._loaded_quant_mode = qm
        engine._default_scheduler_config = {"default": True}
        engine.last_lora_note = "loaded:lightning8"
        return _FakePipe()

    engine._load_pipeline = _fake_load  # type: ignore[method-assign]

    # A1: int8 load OOM -> MUST raise PoseRequiresL40Error and NEVER load nf4_safe_all
    with pytest.raises(PoseRequiresL40Error) as exc_info:
        engine.generate_avatar_pose(neutral, POSE_CATALOG["three_quarter_turn"], seed=42)
    assert exc_info.value.error_code == POSE_REQUIRES_L40_ERROR == "pose_requires_l40"
    assert load_modes == ["int8"]

    # A2: int8 forward OOM -> MUST raise PoseRequiresL40Error and NEVER retry nf4_safe_all
    load_modes.clear()
    oom_load_modes.clear()
    oom_forward["armed"] = True
    vram.evict(engine.group_name)
    with pytest.raises(PoseRequiresL40Error):
        engine.generate_avatar_pose(neutral, POSE_CATALOG["three_quarter_turn"], seed=42)
    assert load_modes == ["int8"]

    # A3: bf16 load OOM -> steps down to int8 (still mosaic-free) and succeeds
    load_modes.clear()
    oom_forward["armed"] = False
    oom_load_modes.update({"bf16"})
    vram.evict(engine.group_name)
    engine.debug_flags = {"quant_mode": "bf16"}
    out_bf16_stepdown = engine.generate_avatar_pose(neutral, POSE_CATALOG["hand_on_hip"], seed=42)
    assert out_bf16_stepdown.shape == neutral.shape
    assert load_modes == ["bf16", "int8"]

    # A4: Explicit quant_mode below int8 (`nf4_safe_all` / `nf4`) -> fails fast before loading
    load_modes.clear()
    vram.evict(engine.group_name)
    engine.debug_flags = {"quant_mode": "nf4_safe_all"}
    with pytest.raises(PoseRequiresL40Error):
        engine.generate_avatar_pose(neutral, POSE_CATALOG["hand_on_hip"], seed=42)
    assert load_modes == []

    # --- Part B: Worker `avatar_pose` job fails fast with error='pose_requires_l40' ---
    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="https://supa.example.com",
        supabase_service_key="secret",
        synthetic_mode=True,
    )
    fake_supa = MagicMock()
    fake_supa.get_render_cache.return_value = None
    worker = Approach2Worker(cfg, supa=fake_supa)
    worker.track1_qwen.synthetic_mode = False

    neutral_path = tmp_path / "neutral_l40_guard.png"
    Image.fromarray(neutral).save(neutral_path)

    worker.perception.analyze_person = lambda rgb: _make_fake_perc(128, 96)  # type: ignore[method-assign]
    compose_spy = MagicMock()
    worker.perception.compose_mode3a_studio_twin = compose_spy  # type: ignore[method-assign]

    worker_load_modes: List[str] = []

    def _worker_oom_load() -> Any:
        qm = worker.track1_qwen._resolve_quant_mode()
        worker_load_modes.append(qm)
        raise RuntimeError("CUDA out of memory. Tried to allocate 5.29 GiB")

    worker.track1_qwen._load_pipeline = _worker_oom_load  # type: ignore[method-assign]

    out_pose = worker.process_job(
        {
            "id": "job_pose_4090_oom",
            "job_type": "avatar_pose",
            "payload": {
                "avatar_id": "av_subj_l40_mode3a",
                "subject_id": "subj_l40",
                "avatar_uri": str(neutral_path),
                "pose_id": "three_quarter_turn",
                "seed": 42,
            },
        }
    )
    assert out_pose["status"] == "failed"
    assert out_pose["stage"] == "failed"
    assert out_pose["error"] == "pose_requires_l40"
    assert out_pose["render_uri"] is None
    assert out_pose["result"]["error_code"] == "pose_requires_l40"
    assert worker_load_modes == ["int8"]  # single attempt; no nf4_safe_all, no seed+17 retry
    compose_spy.assert_not_called()
    fake_supa.upload_file.assert_not_called()

    # --- Part C: Worker `garment_pose_render` job fails fast with error='pose_requires_l40' ---
    garment_path = tmp_path / "garment_l40_guard.png"
    Image.fromarray(np.full((64, 64, 3), (40, 80, 120), dtype=np.uint8)).save(garment_path)

    orig_dag_cls = worker_mod.Track2OcclusionDAG

    class _OomPoseDAG(orig_dag_cls):
        def render_outfit(self, *args, **kwargs):
            raise PoseRequiresL40Error("QUANT_MODE=int8 OOM during load on 24GB 4090")

    monkeypatch.setattr(worker_mod, "Track2OcclusionDAG", _OomPoseDAG)
    out_gpr = worker.process_job(
        {
            "id": "job_gpr_4090_oom",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": "av_subj_l40_mode3a",
                "subject_id": "subj_l40",
                "pose_id": "hand_on_hip",
                "pose_avatar_uri": str(neutral_path),
                "garment_id": "g_acc_1",
                "slot": "accessories",
                "z_index": 50,
                "size": "M",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )
    assert out_gpr["status"] == "failed"
    assert out_gpr["stage"] == "failed"
    assert out_gpr["error"] == "pose_requires_l40"
    assert out_gpr["render_uri"] is None
    assert out_gpr["result"]["error_code"] == "pose_requires_l40"


# ---------------------------------------------------------------------------
# 9. Pose-scoped `garment_pose_render` cache-write guarantees (plain + context)
# ---------------------------------------------------------------------------


def test_worker_garment_pose_render_caches_plain_and_context_on_soft_qa_fail_and_shoes(
    tmp_path: Path, monkeypatch
) -> None:
    """Reproduces the prod bug: a pose-scoped garment render (e.g. hand_on_hip + shoes)
    that soft-fails neutral IP-3/IP-5 geometry QA on both attempts (pass_ok=False,
    allow_track1_escalation=False, face/head intact) completes and MUST write BOTH plain
    and context rows to approach2_render_cache with the exact schema GET /v2/avatar/{id}/layers
    filters on. Also verifies shoes post-lock mask extraction includes SegFormer shoe classes.
    """
    from PIL import Image
    from approach2_engine.cache_key import compute_context_hash
    from approach2_worker import track2_dag as dag_mod
    from approach2_worker.inter_pass_qa import (
        IP1Result,
        IP2Result,
        IP3Result,
        IP4Result,
        IP5Result,
        InterPassQAReport,
        VerticalProportions,
    )
    from approach2_worker.perception import SEGFORMER_LEFT_SHOE, SEGFORMER_RIGHT_SHOE

    avatar_id = "av_subj_shoes_mode3a"
    subject_id = "subj_shoes"
    pose_id = "hand_on_hip"
    garment_id = "g_shoes_5"
    av_hash = compute_avatar_hash(avatar_id)

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    uploaded: Dict[str, bytes] = {}
    cached_rows: Dict[str, Dict[str, Any]] = {}

    fake_supa = MagicMock()
    fake_supa.get_render_cache.side_effect = lambda ck, engine=None: cached_rows.get(ck)

    def _upload(local_path: Path, remote_path: str) -> str:
        uploaded[remote_path] = local_path.read_bytes()
        return f"https://cdn.example.com/{remote_path}"

    def _upsert(
        cache_key: str,
        outfit_id: str,
        engine: str,
        render_uri: str,
        inter_pass_qa: Dict[str, Any],
    ) -> None:
        cached_rows[cache_key] = {
            "cache_key": cache_key,
            "outfit_id": outfit_id,
            "engine": engine,
            "render_uri": render_uri,
            "inter_pass_qa": inter_pass_qa,
        }

    fake_supa.upload_file.side_effect = _upload
    fake_supa.upsert_render_cache.side_effect = _upsert

    worker = Approach2Worker(cfg, supa=fake_supa)

    # Simulate real SegFormer perception where garment_mask omits shoes (GARMENT_CLASSES
    # excludes SEGFORMER_LEFT_SHOE=9 / SEGFORMER_RIGHT_SHOE=10), while parsing_map marks shoes.
    orig_analyze = worker.perception.analyze_person

    def _shoes_analyze(rgb: np.ndarray) -> PerceptionBundle:
        base = orig_analyze(rgb)
        h, w = base.parsing_map.shape[:2]
        parsing = np.zeros((h, w), dtype=np.uint8)
        parsing[int(h * 0.86) : int(h * 0.96), int(w * 0.35) : int(w * 0.48)] = SEGFORMER_LEFT_SHOE
        parsing[int(h * 0.86) : int(h * 0.96), int(w * 0.52) : int(w * 0.65)] = SEGFORMER_RIGHT_SHOE
        return PerceptionBundle(
            foreground_matte=base.foreground_matte,
            parsing_map=parsing,
            identity_lock_mask=base.identity_lock_mask,
            garment_mask=np.zeros((h, w), dtype=np.float32),
            keypoints=base.keypoints,
            face_embedding=base.face_embedding,
            body_height_px=base.body_height_px,
            silhouette_widths_px=base.silhouette_widths_px,
            neck_mask=base.neck_mask,
            face_bbox=base.face_bbox,
        )

    worker.perception.analyze_person = _shoes_analyze  # type: ignore[method-assign]

    # Force soft QA failure (face/head intact, IP-5 fails on posed arm/foot geometry ->
    # pass_ok=False on both attempts, yet evaluate_qa_job_outcome == 'complete').
    ok_ip1 = IP1Result(arcface_cosine=0.91, keypoint_drift_pct=0.4, anatomy_ok=True, passed=True)
    ok_ip2 = IP2Result(psnr_db=45.0, l1_error=0.004, protected_pixel_count=500, passed=True)
    soft_ip3 = IP3Result(
        metric_boundary_err_pct=11.5,
        seam_halo_score=0.05,
        passed=False,
        reason="metric boundary err 11.50% > 4.0%",
    )
    ok_vp = VerticalProportions(
        body_height_px=110.0,
        head_top_y=8.0,
        chin_y=24.0,
        shoulder_line_y=32.0,
        hip_y=64.0,
        head_height_px=16.0,
        head_height_ratio_pct=14.5,
        neck_visible_px=8.0,
        neck_visible_pct=7.3,
        shoulder_line_pct=21.8,
        leg_vs_torso_split_pct=50.9,
    )
    ok_ip4 = IP4Result(
        ref=ok_vp,
        cand=ok_vp,
        head_drift_pct=0.5,
        neck_drift_pct=0.5,
        shoulder_drift_pct=0.5,
        hip_split_drift_pct=0.5,
        max_drift_pct=0.5,
        passed=True,
    )
    soft_ip5 = IP5Result(
        jacket_hem_y=60.0,
        target_hem_y=62.0,
        hem_err_px=2.0,
        hem_ok=True,
        sleeve_end_y=55.0,
        wrist_y=40.0,
        sleeve_err_px=15.0,
        sleeve_ok=False,
        chest_w_px=30.0,
        max_chest_w_px=40.0,
        waist_w_px=28.0,
        max_waist_w_px=38.0,
        width_ok=True,
        pant_hem_y=105.0,
        ankle_y=112.0,
        pant_hem_err_px=7.0,
        pant_hem_ok=False,
        passed=False,
        reason="sleeve end y=55 vs wrist 40 (hand on hip)",
    )
    soft_report = InterPassQAReport(
        ip1=ok_ip1,
        ip2=ok_ip2,
        ip3=soft_ip3,
        ip4=ok_ip4,
        ip5=soft_ip5,
        passed=False,
        warnings=["IP-3 failed: metric boundary err 11.50% > 4.0%", "IP-5 failed: sleeve end"],
        recommended_action="escalate_track1",
    )
    monkeypatch.setattr(dag_mod, "evaluate_ip4_vertical_proportions", lambda *_a, **_kw: ok_ip4)
    monkeypatch.setattr(dag_mod, "evaluate_ip5_garment_fit", lambda *_a, **_kw: soft_ip5)
    monkeypatch.setattr(dag_mod, "evaluate_inter_pass_gates", lambda **_kw: soft_report)

    pose_twin_path = tmp_path / "pose_hip.png"
    shoes_path = tmp_path / "shoes.png"
    Image.fromarray(np.full((128, 96, 3), (210, 200, 195), dtype=np.uint8)).save(pose_twin_path)
    Image.fromarray(np.full((64, 64, 3), (35, 35, 45), dtype=np.uint8)).save(shoes_path)

    out = worker.process_job(
        {
            "id": "job_gpr_shoes_soft",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": avatar_id,
                "subject_id": subject_id,
                "pose_id": pose_id,
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": garment_id,
                "slot": "shoes",
                "z_index": 5,
                "size": "10",
                "image_uri": str(shoes_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )

    assert out["status"] == "complete"
    assert out["stage"] == "complete"

    plain_key = engine_layer_key(avatar_id, garment_id, 5, pose_id)
    ctx_key = engine_ctx_key(av_hash, garment_id, 5, [], pose_id)
    ctx_hash = compute_context_hash([])

    assert plain_key in cached_rows, "plain pose-scoped layer row MUST be written on soft QA fail"
    assert ctx_key in cached_rows, "context pose-scoped layer row MUST be written on soft QA fail"

    plain_row = cached_rows[plain_key]
    assert plain_row["outfit_id"] == f"layer:{av_hash}:{garment_id}:{pose_id}"
    assert plain_row["engine"] == LAYER_ASSET_ENGINE
    assert (
        plain_row["render_uri"]
        == f"https://cdn.example.com/captures/{subject_id}/poses/{pose_id}/layer_5_shoes_{garment_id}.png"
    )
    plain_qa = plain_row["inter_pass_qa"]
    assert plain_qa["asset_kind"] == "layer"
    assert plain_qa["variant"] == "plain"
    assert plain_qa["pose_id"] == pose_id
    assert plain_qa["avatar_hash"] == av_hash
    assert plain_qa["avatar_id"] == avatar_id
    assert plain_qa["garment_id"] == garment_id
    assert plain_qa["slot"] == "shoes"
    assert plain_qa["z_index"] == 5
    assert plain_qa["rendered_over"] == []

    ctx_row = cached_rows[ctx_key]
    assert ctx_row["outfit_id"] == f"layer:{av_hash}:{garment_id}:{pose_id}:ctx:{ctx_hash}"
    assert ctx_row["engine"] == LAYER_ASSET_ENGINE
    ctx_qa = ctx_row["inter_pass_qa"]
    assert ctx_qa["asset_kind"] == "layer"
    assert ctx_qa["variant"] == "context"
    assert ctx_qa["pose_id"] == pose_id
    assert ctx_qa["avatar_hash"] == av_hash
    assert ctx_qa["avatar_id"] == avatar_id
    assert ctx_qa["garment_id"] == garment_id
    assert ctx_qa["slot"] == "shoes"
    assert ctx_qa["z_index"] == 5
    assert ctx_qa["rendered_over"] == []

    # Verify uploaded plain PNG is a real RGBA layer asset (transparent outside shoe pixels)
    import io

    plain_rpath = f"captures/{subject_id}/poses/{pose_id}/layer_5_shoes_{garment_id}.png"
    assert plain_rpath in uploaded
    uploaded_img = Image.open(io.BytesIO(uploaded[plain_rpath]))
    assert uploaded_img.mode == "RGBA"
    alpha_arr = np.array(uploaded_img)[:, :, 3]
    assert np.any(alpha_arr > 0) and np.any(alpha_arr == 0)

    # End-to-end verification against GET /v2/avatar/{avatar_id}/layers?pose_id=hand_on_hip
    repo = Approach2Repository()
    for row in cached_rows.values():
        repo.save_cached_render(
            cache_key=row["cache_key"],
            outfit_id=row["outfit_id"],
            engine=row["engine"],
            render_uri=row["render_uri"],
            inter_pass_qa=row["inter_pass_qa"],
        )
    app_mod = _load_engine_app(monkeypatch)
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )
    get_layers = app.routes_map[("GET", "/v2/avatar/{avatar_id}/layers")]
    resp = get_layers(avatar_id, pose_id=pose_id)
    assert resp.avatar_hash == av_hash
    assert resp.pose_id == pose_id
    assert len(resp.layers) == 2
    by_var = {item.variant: item for item in resp.layers}
    assert set(by_var.keys()) == {"plain", "context"}
    assert by_var["plain"].cache_key == plain_key
    assert by_var["plain"].garment_id == garment_id
    assert by_var["plain"].slot == "shoes"
    assert by_var["plain"].z_index == 5
    assert by_var["plain"].pose_id == pose_id
    assert by_var["context"].cache_key == ctx_key
    assert by_var["context"].rendered_over == []

    # Neutral pose route remains isolated and returns []
    neutral_resp = get_layers(avatar_id)
    assert neutral_resp.layers == []


def test_worker_garment_pose_render_belt_and_suspenders_upsert_and_catastrophic_qa_guard(
    tmp_path: Path, monkeypatch
) -> None:
    """Belt-and-suspenders post-render upsert guarantees every completed garment_pose_render
    lands a plain layer row in approach2_render_cache even if:
      A) extract_layer_asset_rgba returns None (empty slot mask -> DAG skips store callback)
      B) slot == 'accessories' (compiled into accessories_post_pass -> 0 DAG passes)
      C) transient upsert_render_cache error inside _pose_layer_store is swallowed by DAG
    While catastrophic QA failures (face + head lost) MUST NOT write any cache rows.
    """
    from PIL import Image
    from approach2_worker import track2_dag as dag_mod
    from approach2_worker.inter_pass_qa import (
        IP1Result,
        IP2Result,
        IP3Result,
        IP4Result,
        IP5Result,
        InterPassQAReport,
        VerticalProportions,
    )

    avatar_id = "av_subj_belt_mode3a"
    subject_id = "subj_belt"
    pose_id = "hand_on_hip"
    av_hash = compute_avatar_hash(avatar_id)

    cfg = WorkerConfig(
        cache_dir=tmp_path,
        supabase_url="",
        supabase_service_key="",
        synthetic_mode=True,
    )
    cached_rows: Dict[str, Dict[str, Any]] = {}
    upsert_attempts = {"count": 0, "fail_first": False}

    fake_supa = MagicMock()
    fake_supa.get_render_cache.side_effect = lambda ck, engine=None: cached_rows.get(ck)
    fake_supa.upload_file.side_effect = lambda _p, remote: f"https://cdn.example.com/{remote}"

    def _upsert(
        cache_key: str,
        outfit_id: str,
        engine: str,
        render_uri: str,
        inter_pass_qa: Dict[str, Any],
    ) -> None:
        upsert_attempts["count"] += 1
        if upsert_attempts["fail_first"] and upsert_attempts["count"] == 1:
            raise RuntimeError("transient PostgREST 502")
        cached_rows[cache_key] = {
            "cache_key": cache_key,
            "outfit_id": outfit_id,
            "engine": engine,
            "render_uri": render_uri,
            "inter_pass_qa": inter_pass_qa,
        }

    fake_supa.upsert_render_cache.side_effect = _upsert
    worker = Approach2Worker(cfg, supa=fake_supa)

    pose_twin_path = tmp_path / "pose_belt.png"
    garment_path = tmp_path / "garm_belt.png"
    Image.fromarray(np.full((128, 96, 3), (215, 210, 205), dtype=np.uint8)).save(pose_twin_path)
    Image.fromarray(np.full((64, 64, 3), (60, 80, 120), dtype=np.uint8)).save(garment_path)

    # --- Case A: extract_layer_asset_rgba returns None (empty slot mask) ---
    orig_extract = dag_mod.extract_layer_asset_rgba
    monkeypatch.setattr(dag_mod, "extract_layer_asset_rgba", lambda *_a, **_kw: None)
    out_empty = worker.process_job(
        {
            "id": "job_gpr_empty_mask",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": avatar_id,
                "subject_id": subject_id,
                "pose_id": pose_id,
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": "g_shoes_empty",
                "slot": "shoes",
                "z_index": 5,
                "size": "10",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )
    monkeypatch.setattr(dag_mod, "extract_layer_asset_rgba", orig_extract)

    assert out_empty["status"] == "complete"
    key_a = engine_layer_key(avatar_id, "g_shoes_empty", 5, pose_id)
    assert key_a in cached_rows
    row_a = cached_rows[key_a]
    assert row_a["outfit_id"] == f"layer:{av_hash}:g_shoes_empty:{pose_id}"
    assert row_a["engine"] == LAYER_ASSET_ENGINE
    assert row_a["render_uri"] == out_empty["render_uri"]
    assert row_a["inter_pass_qa"]["asset_kind"] == "layer"
    assert row_a["inter_pass_qa"]["variant"] == "plain"
    assert row_a["inter_pass_qa"]["pose_id"] == pose_id
    assert row_a["inter_pass_qa"]["avatar_hash"] == av_hash
    assert row_a["inter_pass_qa"]["avatar_id"] == avatar_id
    assert row_a["inter_pass_qa"]["garment_id"] == "g_shoes_empty"
    assert row_a["inter_pass_qa"]["slot"] == "shoes"
    assert row_a["inter_pass_qa"]["z_index"] == 5
    assert row_a["inter_pass_qa"]["rendered_over"] == []

    # --- Case B: slot == 'accessories' (runs accessories_post_pass with 0 regular passes) ---
    out_acc = worker.process_job(
        {
            "id": "job_gpr_acc",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": avatar_id,
                "subject_id": subject_id,
                "pose_id": pose_id,
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": "g_hat_1",
                "slot": "accessories",
                "z_index": 40,
                "size": "OS",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )
    assert out_acc["status"] == "complete"
    key_b = engine_layer_key(avatar_id, "g_hat_1", 40, pose_id)
    assert key_b in cached_rows
    assert cached_rows[key_b]["outfit_id"] == f"layer:{av_hash}:g_hat_1:{pose_id}"
    assert cached_rows[key_b]["inter_pass_qa"]["asset_kind"] == "layer"
    assert cached_rows[key_b]["inter_pass_qa"]["pose_id"] == pose_id
    assert cached_rows[key_b]["inter_pass_qa"]["avatar_hash"] == av_hash

    # --- Case C: transient failure on first upsert inside _pose_layer_store ---
    upsert_attempts["count"] = 0
    upsert_attempts["fail_first"] = True
    out_retry = worker.process_job(
        {
            "id": "job_gpr_transient_err",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": avatar_id,
                "subject_id": subject_id,
                "pose_id": "three_quarter_turn",
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": "g_tee_retry",
                "slot": "inner_top",
                "z_index": 20,
                "size": "M",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )
    upsert_attempts["fail_first"] = False
    assert out_retry["status"] == "complete"
    key_c = engine_layer_key(avatar_id, "g_tee_retry", 20, "three_quarter_turn")
    assert key_c in cached_rows
    assert cached_rows[key_c]["outfit_id"] == f"layer:{av_hash}:g_tee_retry:three_quarter_turn"
    assert cached_rows[key_c]["inter_pass_qa"]["asset_kind"] == "layer"
    assert cached_rows[key_c]["inter_pass_qa"]["pose_id"] == "three_quarter_turn"
    assert cached_rows[key_c]["inter_pass_qa"]["avatar_hash"] == av_hash

    # Verify engine read route returns Case A + Case B for hand_on_hip and Case C for 3/4 turn
    repo = Approach2Repository()
    for row in cached_rows.values():
        repo.save_cached_render(
            cache_key=row["cache_key"],
            outfit_id=row["outfit_id"],
            engine=row["engine"],
            render_uri=row["render_uri"],
            inter_pass_qa=row["inter_pass_qa"],
        )
    app_mod = _load_engine_app(monkeypatch)
    app = app_mod.create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )
    get_layers = app.routes_map[("GET", "/v2/avatar/{avatar_id}/layers")]
    hip_layers = get_layers(avatar_id, pose_id=pose_id).layers
    assert {l.garment_id for l in hip_layers} == {"g_shoes_empty", "g_hat_1"}
    tq_layers = get_layers(avatar_id, pose_id="three_quarter_turn").layers
    assert any(l.garment_id == "g_tee_retry" and l.variant == "plain" for l in tq_layers)

    # --- Case D: Catastrophic QA failure (face + head lost) MUST NOT write any cache row ---
    bad_ip1 = IP1Result(arcface_cosine=0.12, keypoint_drift_pct=12.0, anatomy_ok=False, passed=False)
    bad_ip2 = IP2Result(psnr_db=20.0, l1_error=0.2, protected_pixel_count=100, passed=False)
    bad_ip3 = IP3Result(metric_boundary_err_pct=15.0, seam_halo_score=0.9, passed=False)
    zero_vp = VerticalProportions(
        body_height_px=100.0,
        head_top_y=0.0,
        chin_y=0.0,
        shoulder_line_y=20.0,
        hip_y=55.0,
        head_height_px=0.0,
        head_height_ratio_pct=0.0,
        neck_visible_px=0.0,
        neck_visible_pct=0.0,
        shoulder_line_pct=0.0,
        leg_vs_torso_split_pct=0.0,
    )
    bad_ip4 = IP4Result(
        ref=zero_vp,
        cand=zero_vp,
        head_drift_pct=99.0,
        neck_drift_pct=99.0,
        shoulder_drift_pct=99.0,
        hip_split_drift_pct=99.0,
        max_drift_pct=99.0,
        passed=False,
    )
    bad_ip5 = IP5Result(
        jacket_hem_y=0.0,
        target_hem_y=0.0,
        hem_err_px=50.0,
        hem_ok=False,
        sleeve_end_y=0.0,
        wrist_y=0.0,
        sleeve_err_px=50.0,
        sleeve_ok=False,
        chest_w_px=0.0,
        max_chest_w_px=10.0,
        waist_w_px=0.0,
        max_waist_w_px=10.0,
        width_ok=False,
        pant_hem_y=0.0,
        ankle_y=0.0,
        pant_hem_err_px=50.0,
        pant_hem_ok=False,
        passed=False,
    )
    catastrophic_report = InterPassQAReport(
        ip1=bad_ip1,
        ip2=bad_ip2,
        ip3=bad_ip3,
        ip4=bad_ip4,
        ip5=bad_ip5,
        passed=False,
        warnings=["face missing"],
        recommended_action="escalate_track1",
    )
    monkeypatch.setattr(dag_mod, "evaluate_ip4_vertical_proportions", lambda *_a, **_kw: bad_ip4)
    monkeypatch.setattr(dag_mod, "evaluate_ip5_garment_fit", lambda *_a, **_kw: bad_ip5)
    monkeypatch.setattr(dag_mod, "evaluate_inter_pass_gates", lambda **_kw: catastrophic_report)

    out_cat = worker.process_job(
        {
            "id": "job_gpr_catastrophic_qa",
            "job_type": "garment_pose_render",
            "payload": {
                "avatar_id": avatar_id,
                "subject_id": subject_id,
                "pose_id": pose_id,
                "pose_avatar_uri": str(pose_twin_path),
                "garment_id": "g_cat_fail",
                "slot": "inner_top",
                "z_index": 20,
                "size": "M",
                "image_uri": str(garment_path),
                "garment_photo_type": "flat-lay",
            },
        }
    )
    assert out_cat["status"] == "failed"
    assert out_cat["stage"] == "failed_qa"
    assert engine_layer_key(avatar_id, "g_cat_fail", 20, pose_id) not in cached_rows



