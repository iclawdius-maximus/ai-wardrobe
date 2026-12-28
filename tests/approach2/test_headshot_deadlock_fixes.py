"""Focused regression tests for the 2026-12-27 headshot generation deadlock fixes:

  (a) D1 — No premature keep-alive release within N seconds (default 15s) of a
      prewarm ping/spawn across paired engines; genuine release past guard works.
  (b) D2 — Spawn-gate livelock fixed: unserved bursts (>15m old, e.g. RunPod
      supply dry spell) are allowed ONE spawn attempt (deadlock impossible);
      served-and-stalled bursts (pod attempted and died/stall-killed with zero
      DB progress) are refused to prevent kill->respawn->kill loops; re-tap
      unblocks cleanly.
  (c) D3 — Idempotent admission on POST /v2/avatar/{id}/plates and /head:
      pressing Generate 5x produces exactly ONE pending job per (user_ref,
      job_type, style, color), returning the existing job_id every time.
  (d) 5-hour-burn invariant STILL holds: blocked-idle fuse kills idle pods at
      10m even with continuous fresh app heartbeats.
  (e) Worker claim covers avatar_plate_segmentation (and head_render) on ALL
      whitelisted GPUs (zero GPU_LABEL filtering), and runpod/bootstrap.sh uses
      authenticated Supabase Storage headers for private-bucket bundle downloads.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

from approach2_engine.app import create_app
from approach2_engine.autoscaler import (
    GPU_4090,
    GPU_A40,
    GPU_L40,
    GPU_WHITELIST_LABELS,
    RunPodAutoscaler,
)
from approach2_engine.config import EngineConfig
from approach2_engine.models import HeadRenderRequest, PlateSegmentationRequest
from approach2_engine.storage import Approach2Repository
from approach2_worker.supabase_client import Approach2SupabaseClient


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _make_cfg(**overrides: Any) -> EngineConfig:
    base: Dict[str, Any] = dict(
        supabase_url="https://supa.test",
        supabase_service_key="svc-key",
        gemini_api_key="",
        vlm_provider="none",
        runpod_api_key="rp-test-key",
        autoscaler_max_pods=2,
        autoscaler_gpu_cooldown_sec=600,
        autoscaler_heartbeat_fresh_sec=120,
        autoscaler_prewarm_release_guard_sec=15,
        autoscaler_bootstrap_grace_sec=480,
        autoscaler_blocked_idle_terminate_sec=600,
        autoscaler_pipeline_stall_kill_sec=900,
        autoscaler_stale_job_expiry_sec=7200,
    )
    base.update(overrides)
    return EngineConfig(**base)


def _make_batch(user_ref: str, *, base_ts: float, num_seg: int = 1, num_head: int = 6) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for i in range(num_seg):
        jobs.append(
            {
                "id": f"seg-{user_ref}-{i}-{int(base_ts)}",
                "job_type": "avatar_plate_segmentation",
                "status": "pending",
                "stage": "queued",
                "created_at": _iso(base_ts + i),
                "updated_at": _iso(base_ts + i),
                "error": None,
                "payload": {
                    "user_ref": user_ref,
                    "subject_id": user_ref,
                    "avatar_id": f"av_{user_ref}",
                },
            }
        )
    for i in range(num_head):
        jobs.append(
            {
                "id": f"head-{user_ref}-{i}-{int(base_ts)}",
                "job_type": "head_render",
                "status": "pending",
                "stage": "queued",
                "created_at": _iso(base_ts + num_seg + i),
                "updated_at": _iso(base_ts + num_seg + i),
                "error": None,
                "payload": {
                    "user_ref": user_ref,
                    "avatar_id": f"av_{user_ref}",
                    "hairstyle_id": f"style_{i}",
                    "hair_color": "black",
                },
            }
        )
    return jobs


def _wire_repo(jobs: List[Dict[str, Any]]) -> Approach2Repository:
    repo = Approach2Repository()
    repo.use_supabase = True
    for j in jobs:
        repo._jobs[j["id"]] = dict(j)
    repo.list_pending_queued_jobs = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda: [
            dict(j)
            for j in repo._jobs.values()
            if j.get("status") == "pending" and j.get("stage") == "queued"
        ]
    )
    repo.list_active_jobs = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda: [
            dict(j)
            for j in repo._jobs.values()
            if j.get("status") in ("pending", "running")
        ]
    )
    return repo


def test_d1_release_ignored_within_prewarm_guard_across_paired_engines(monkeypatch) -> None:
    """(a) D1: Release arriving 2s after prewarm spawn is ignored on BOTH paired
    engines (heartbeat stays fresh, hard fuse NOT armed); genuine release after
    the guard window (20s >= 15s) succeeds and clears heartbeats on both engines.
    """
    t0 = 1_798_412_761.0
    shared_repo = _wire_repo([])
    cfg = _make_cfg(autoscaler_prewarm_release_guard_sec=15)
    eng1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    eng2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)

    live_pods: List[Dict[str, Any]] = []
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _spawn(_c, gpu: str, rid: str, _bs=None) -> Dict[str, Any]:
        pod = {
            "id": "pod-pw-d1",
            "name": f"a2-worker-as-{rid}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn)

    pw = eng1.request_prewarm(subject_id="auth_15cea000", now=t0)
    assert pw["ok"] is True
    assert pw["pod_id"] == "pod-pw-d1"
    assert eng1.has_fresh_heartbeat(now=t0 + 1.0) is True
    assert eng2.has_fresh_heartbeat(now=t0 + 1.0) is True

    # Premature release 2s later (incident 23:06:02Z -> 23:06:04Z) on BOTH engines -> IGNORED
    rel1 = eng1.release_prewarm(subject_id="auth_15cea000", now=t0 + 2.0)
    rel2 = eng2.release_prewarm(subject_id="auth_15cea000", now=t0 + 2.5)
    assert rel1["result"] == "release_ignored_prewarm_guard"
    assert rel2["result"] == "release_ignored_prewarm_guard"
    assert eng1.has_fresh_heartbeat(now=t0 + 5.0) is True
    assert eng2.has_fresh_heartbeat(now=t0 + 5.0) is True
    assert eng1._managed_pods["pod-pw-d1"].prewarm_released is False

    # Genuine background release at t0 + 20s (>= 15s guard) -> SUCCEEDS on both engines
    rel_real = eng1.release_prewarm(subject_id="auth_15cea000", now=t0 + 20.0)
    assert rel_real["result"] == "released"
    assert eng1.has_fresh_heartbeat(now=t0 + 21.0) is False
    assert eng2.has_fresh_heartbeat(now=t0 + 21.0) is False


def test_d2_unserved_stale_burst_allowed_one_spawn_while_served_stalled_burst_refused(
    monkeypatch,
) -> None:
    """(b) D2:
      1. Burst sits >15m (e.g. 25m) while RunPod supply was dry — ZERO pods ever
         attempted it. When supply returns, gate MUST allow ONE spawn (no deadlock!).
      2. If that pod then dies / is stall-killed without advancing DB progress,
         subsequent ticks on BOTH paired engines refuse further spawns (breaks loop).
      3. If a new job is enqueued (or pending row refreshed) after the stall,
         the burst is fresh again and allowed to spawn.
    """
    t0 = 1_798_410_000.0
    batch = _make_batch("auth_owner", base_ts=t0, num_seg=1, num_head=6)
    shared_repo = _wire_repo(batch)
    cfg = _make_cfg(autoscaler_pipeline_stall_kill_sec=900, autoscaler_stale_job_expiry_sec=7200)
    eng1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    eng2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)

    live_pods: List[Dict[str, Any]] = []
    spawns: List[str] = []
    terminated: List[str] = []

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (
            terminated.append(pid),
            live_pods.__setitem__(slice(None), [p for p in live_pods if p["id"] != pid]),
        ),
    )

    def _spawn(_c, gpu: str, rid: str, _bs=None) -> Dict[str, Any]:
        spawns.append(gpu)
        pod = {
            "id": f"pod-d2-{len(spawns)}",
            "name": f"a2-worker-as-{rid}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn)

    # 1. Supply returns 25 minutes (1500s >= 900s) after enqueue; NEVER served before -> MUST SPAWN ONCE
    t_supply_back = t0 + 1500.0
    s1 = eng1.reconcile_once_sync(now=t_supply_back)
    assert s1["action"] == "spawned:pod-d2-1"
    assert s1["spawned_gpu"] == GPU_A40
    assert len(spawns) == 1

    # 2. Pod runs 15m+ (t_supply_back + 910s) with ZERO DB progress -> stall watchdog kills it
    s_kill = eng1.reconcile_once_sync(now=t_supply_back + 910.0)
    assert s_kill["action"] == "pipeline_stall_kill"
    assert terminated == ["pod-d2-1"]

    # 3. Next tick on BOTH engine-1 AND peer engine-2: burst WAS served and stalled -> REFUSED
    s_ref1 = eng1.reconcile_once_sync(now=t_supply_back + 925.0)
    s_ref2 = eng2.reconcile_once_sync(now=t_supply_back + 926.0)
    assert s_ref1["action"] == "spawn_refused_stale_burst"
    assert s_ref2["action"] == "spawn_refused_stale_burst"
    assert len(spawns) == 1

    # 4. Also verify early pod death (pod dies 3 min after spawn without claiming on an already >15m burst)
    #    does NOT respawn a second pod for the same dead burst.
    batch2 = _make_batch("auth_early_die", base_ts=t0, num_seg=1, num_head=2)
    repo2 = _wire_repo(batch2)
    eng_early = RunPodAutoscaler(cfg=cfg, store=repo2)
    live_pods.clear()
    spawns.clear()
    s_try = eng_early.reconcile_once_sync(now=t0 + 1500.0)
    assert s_try["action"] == "spawned:pod-d2-1"
    # Pod vanishes on RunPod at +180s without advancing DB progress
    live_pods.clear()
    s_after_die = eng_early.reconcile_once_sync(now=t0 + 1680.0)
    assert s_after_die["action"] == "spawn_refused_stale_burst"
    assert len(spawns) == 1


def test_d3_idempotent_hair_admission_five_taps_create_one_job_per_combo(monkeypatch) -> None:
    """(c) D3: Pressing Generate 5x creates exactly 1 avatar_plate_segmentation
    and 1 head_render per (user_ref, hairstyle_id, hair_color) — 7 rows total,
    returning identical job_ids on every repeat call.
    """
    repo = Approach2Repository()
    app = create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )

    def _find_route(method: str, path: str):
        for r in app.routes:
            if getattr(r, "path", None) == path and method in (getattr(r, "methods", None) or set()):
                return r.endpoint
        raise AssertionError(f"Route {method} {path} not found")

    post_plates = _find_route("POST", "/v2/avatar/{avatar_id}/plates")
    post_head = _find_route("POST", "/v2/avatar/{avatar_id}/head")

    styles = ["high_and_tight", "quiff", "curtains", "fade", "pompadour", "caesar"]
    user_ref = "auth_15cea000-58b0-4c1b-b2ee-eb45f5ea9a9d"
    avatar_id = f"av_{user_ref}"

    first_seg_id: str | None = None
    first_head_ids: Dict[str, str] = {}

    # Simulate 5 taps of "Generate my previews"
    for tap in range(5):
        seg_res = post_plates(
            avatar_id,
            PlateSegmentationRequest(
                user_ref=user_ref,
                avatar_id=avatar_id,
                source_image_uri="r2://ai-wardrobe/captures/auth_15cea000/avatar_twin.png",
            ),
        )
        if tap == 0:
            first_seg_id = seg_res.job_id
        else:
            assert seg_res.job_id == first_seg_id

        for style in styles:
            h_res = post_head(
                avatar_id,
                HeadRenderRequest(
                    user_ref=user_ref,
                    avatar_id=avatar_id,
                    base_head_plate_uri="r2://ai-wardrobe/captures/auth_15cea000/hair_headshot.jpg",
                    hairstyle_id=style,
                    hair_color="black",
                ),
            )
            if tap == 0:
                first_head_ids[style] = h_res.job_id
            else:
                assert h_res.job_id == first_head_ids[style]

    assert len(repo._jobs) == 7  # 1 seg + 6 head_render (NOT 35!)

    # Different color for same user creates a new distinct job
    blonde_res = post_head(
        avatar_id,
        HeadRenderRequest(
            user_ref=user_ref,
            avatar_id=avatar_id,
            base_head_plate_uri="r2://ai-wardrobe/captures/auth_15cea000/hair_headshot.jpg",
            hairstyle_id="high_and_tight",
            hair_color="blonde",
        ),
    )
    assert blonde_res.job_id != first_head_ids["high_and_tight"]
    assert len(repo._jobs) == 8

    # Different user creates a separate distinct job
    other_res = post_head(
        "av_auth_other",
        HeadRenderRequest(
            user_ref="auth_other",
            avatar_id="av_auth_other",
            base_head_plate_uri="r2://ai-wardrobe/captures/auth_other/hair_headshot.jpg",
            hairstyle_id="high_and_tight",
            hair_color="black",
        ),
    )
    assert other_res.job_id != first_head_ids["high_and_tight"]
    assert len(repo._jobs) == 9

    # Running job is also deduped (never doubled mid-run)
    repo.update_job(first_head_ids["high_and_tight"], {"status": "running", "stage": "rendering"})
    running_tap = post_head(
        avatar_id,
        HeadRenderRequest(
            user_ref=user_ref,
            avatar_id=avatar_id,
            base_head_plate_uri="r2://ai-wardrobe/captures/auth_15cea000/hair_headshot.jpg",
            hairstyle_id="high_and_tight",
            hair_color="black",
        ),
    )
    assert running_tap.job_id == first_head_ids["high_and_tight"]
    assert running_tap.status == "running"
    assert len(repo._jobs) == 9


def test_five_hour_burn_invariant_still_holds_with_fresh_heartbeats(monkeypatch) -> None:
    """(d) Blocked-idle fuse kills idle pods at 10m even with continuous fresh heartbeats."""
    t0 = 1_798_420_000.0
    batch = _make_batch("auth_burn_check", base_ts=t0, num_seg=1, num_head=6)
    repo = _wire_repo(batch)
    repo.list_active_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]
    cfg = _make_cfg(autoscaler_blocked_idle_terminate_sec=600)
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)

    live_pods: List[Dict[str, Any]] = []
    terminated: List[str] = []
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (
            terminated.append(pid),
            live_pods.__setitem__(slice(None), [p for p in live_pods if p["id"] != pid]),
        ),
    )
    monkeypatch.setattr(
        "approach2_engine.autoscaler._spawn_runpod_worker",
        lambda _c, gpu, rid, _bs=None: (
            live_pods.append(
                {
                    "id": "pod-burn-1",
                    "name": f"a2-worker-as-{rid}",
                    "costPerHr": 0.79,
                    "machine": {"gpuDisplayName": gpu},
                    "desiredStatus": "RUNNING",
                }
            )
            or live_pods[-1]
        ),
    )

    s_spawn = autoscaler.reconcile_once_sync(now=t0 + 5.0)
    assert s_spawn["action"] == "spawned:pod-burn-1"

    autoscaler.reconcile_once_sync(now=t0 + 20.0)
    for step in range(45, 650, 45):
        autoscaler.record_heartbeat(subject_id="auth_burn_check", now=t0 + float(step))
    assert autoscaler.has_fresh_heartbeat(now=t0 + 625.0) is True

    s_kill = autoscaler.reconcile_once_sync(now=t0 + 625.0)
    assert s_kill["action"] == "blocked_idle_terminate"
    assert s_kill["blocked_idle_fuse"] is True
    assert terminated == ["pod-burn-1"]


def test_worker_claim_covers_segmentation_on_all_whitelisted_gpus_and_bootstrap_auth(
    monkeypatch,
) -> None:
    """(e) Verify Approach2SupabaseClient.fetch_next_pending_job claims
    avatar_plate_segmentation on EVERY whitelisted GPU_LABEL (no GPU filter),
    and runpod/bootstrap.sh authenticates private Supabase Storage bundle fetches.
    """
    seg_row = {
        "id": "seg-claim-1",
        "job_type": "avatar_plate_segmentation",
        "status": "pending",
        "stage": "queued",
        "payload": {"user_ref": "auth_claim_test", "avatar_id": "av_auth_claim_test"},
    }

    for gpu_label in sorted(GPU_WHITELIST_LABELS):
        monkeypatch.setenv("GPU_LABEL", gpu_label)
        client = Approach2SupabaseClient(url="https://supa.test", service_role_key="svc")
        captured_params: List[Dict[str, str]] = []

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> Any:
                return [seg_row]

        def _get(_url: str, *, params: Dict[str, str], **_kw: Any) -> _Resp:
            captured_params.append(dict(params))
            return _Resp()

        client.session.get = _get  # type: ignore[assignment]
        claimed = client.fetch_next_pending_job()
        assert claimed is not None
        assert claimed["id"] == "seg-claim-1"
        assert "gpu_label" not in str(captured_params[0]).lower()
        assert "avatar_plate_segmentation" not in captured_params[0].get("job_type", "")

    # Verify bootstrap.sh handles private-bucket authenticated bundle fetch
    bootstrap_text = (
        Path(__file__).resolve().parents[2] / "runpod" / "bootstrap.sh"
    ).read_text(encoding="utf-8")
    assert "/storage/v1/object/authenticated/" in bootstrap_text
    assert "Authorization: Bearer ${SUPABASE_SERVICE_ROLE_KEY}" in bootstrap_text


def test_spawn_runpod_worker_retries_global_without_network_volume_on_supply_constraint(
    monkeypatch,
) -> None:
    """When EU-RO-1 networkVolumeId hits SUPPLY_CONSTRAINT for A40/L40, retry the
    same 48GB GPU on global SECURE cloud without networkVolumeId before failing.
    """
    from approach2_engine.autoscaler import _spawn_runpod_worker

    calls: List[Dict[str, Any]] = []

    def _fake_gql(_key: str, _query: str, variables: Dict[str, Any] | None = None) -> Dict[str, Any]:
        inp = dict((variables or {}).get("input") or {})
        calls.append(inp)
        if "networkVolumeId" in inp:
            raise RuntimeError("SUPPLY_CONSTRAINT: no instances in EU-RO-1")
        return {
            "data": {
                "podFindAndDeployOnDemand": {
                    "id": "pod-a40-global",
                    "name": inp["name"],
                    "desiredStatus": "RUNNING",
                    "costPerHr": 0.59,
                }
            }
        }

    monkeypatch.setattr("approach2_engine.autoscaler._runpod_gql", _fake_gql)
    cfg = _make_cfg(network_volume_id="z1h1yodfa4")
    pod = _spawn_runpod_worker(cfg, GPU_A40, "20261227_234000")
    assert pod["id"] == "pod-a40-global"
    assert len(calls) == 2
    assert calls[0].get("networkVolumeId") == "z1h1yodfa4"
    assert "networkVolumeId" not in calls[1]
    assert calls[1]["gpuTypeId"] == GPU_A40


def test_stall_watchdog_does_not_kill_active_batch_after_recent_completion(
    monkeypatch,
) -> None:
    """Reproduces the 2026-12-28 00:08:25Z waves@black incident:
      - 6 jobs enqueued at t0; pod spawned at t0+17m.
      - Jobs 1-5 completed/failed between t0+38m and t0+42m25s (pod age 25m > 15m).
      - Job 6 (`waves`) is still pending (created_at=t0) in the brief handoff gap.
      - Stall watchdog MUST see the recent completion via get_latest_worker_progress_ts()
        and NOT kill the active pod.
      - If 15m subsequently pass with ZERO worker progress, stall kill MUST still fire.
    """
    t0 = 1_798_413_955.0  # 23:25:55Z
    pod_spawn_ts = t0 + 17 * 60.0  # 23:42:55Z
    t_last_complete = t0 + 42 * 60.0 + 30.0  # 00:08:25Z

    jobs = [
        {
            "id": "job-quiff",
            "job_type": "head_render",
            "status": "complete",
            "stage": "complete",
            "created_at": _iso(t0 + 4),
            "updated_at": _iso(t_last_complete),
            "error": None,
            "payload": {"user_ref": "auth_15cea000", "hairstyle_id": "textured_quiff", "hair_color": "black"},
        },
        {
            "id": "job-waves",
            "job_type": "head_render",
            "status": "pending",
            "stage": "queued",
            "created_at": _iso(t0 + 6),
            "updated_at": _iso(t0 + 6),
            "error": None,
            "payload": {"user_ref": "auth_15cea000", "hairstyle_id": "waves", "hair_color": "black"},
        },
    ]
    repo = _wire_repo(jobs)
    cfg = _make_cfg(autoscaler_pipeline_stall_kill_sec=900)
    scaler = RunPodAutoscaler(cfg=cfg, store=repo)

    live_pods = [
        {
            "id": "pod-active-batch",
            "name": "a2-worker-as-20261227_234301",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_A40},
            "desiredStatus": "RUNNING",
        }
    ]
    terminated: List[str] = []
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (
            terminated.append(pid),
            live_pods.__setitem__(slice(None), [p for p in live_pods if p["id"] != pid]),
        ),
    )

    # 1s after textured_quiff completed: pod is 25m old, waves created 42m ago,
    # but worker JUST completed textured_quiff -> MUST NOT kill pod!
    s_ok = scaler.reconcile_once_sync(now=t_last_complete + 1.0)
    assert s_ok["action"] != "pipeline_stall_kill"
    assert terminated == []
    assert "pod-active-batch" in scaler._managed_pods

    # 15m+ later with zero further progress -> MUST kill pod!
    s_stall = scaler.reconcile_once_sync(now=t_last_complete + 905.0)
    assert s_stall["action"] == "pipeline_stall_kill"
    assert terminated == ["pod-active-batch"]


def test_peer_adopted_pod_not_linger_killed_immediately_and_still_expires_at_180s(
    monkeypatch,
) -> None:
    """Reproduces the 2026-12-28 00:18:32Z->00:18:33Z Engine v2 incident:
      - Engine v1 prewarms a pod at t0; Engine v2 adopts it 1s later with local
        `_last_job_activity_ts == 0.0` and empty queue + fresh heartbeat.
      - Engine v2 MUST NOT linger-kill it at t0+2s.
      - Once 180s elapse with no job activity, Engine v2 MUST linger-kill it even
        with continuous fresh heartbeats (no immortal pod).
    """
    t0 = 1_798_417_111.0  # 2026-12-28T00:18:31Z
    repo = _wire_repo([])
    cfg = _make_cfg()
    eng1 = RunPodAutoscaler(cfg=cfg, store=repo)
    eng2 = RunPodAutoscaler(cfg=cfg, store=repo)

    live_pods: List[Dict[str, Any]] = []
    terminated: List[str] = []
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (
            terminated.append(pid),
            live_pods.__setitem__(slice(None), [p for p in live_pods if p["id"] != pid]),
        ),
    )

    def _spawn(_c, gpu: str, _rid: str, _bs=None) -> Dict[str, Any]:
        pod = {
            "id": "pod-pw-peer",
            "name": "a2-worker-as-20261228_001831_pw",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn)

    pw = eng1.request_prewarm(subject_id="auth_15cea000", now=t0)
    assert pw["ok"] is True

    # Peer engine adopts 1s later -> MUST linger, NOT kill!
    s_adopt = eng2.reconcile_once_sync(now=t0 + 2.0)
    assert s_adopt["action"] == "last_pod_lingering"
    assert terminated == []
    assert "pod-pw-peer" in eng2._managed_pods

    # Keep heartbeats fresh across the 180s window; at t0+185s linger MUST expire and kill!
    eng1.record_heartbeat(subject_id="auth_15cea000", now=t0 + 150.0)
    s_expire = eng2.reconcile_once_sync(now=t0 + 185.0)
    assert s_expire["action"] == "terminated:pod-pw-peer"
    assert terminated == ["pod-pw-peer"]


def test_running_job_never_linger_killed_and_failed_job_allows_idempotent_retry(
    monkeypatch,
) -> None:
    """Pod running a job (even past 180s since spawn) is never linger-terminated,
    and re-enqueuing a failed head_render job admits a fresh retry job idempotently."""
    t0 = 1_798_417_000.0
    running_job = {
        "id": "job-surfer-running",
        "job_type": "head_render",
        "status": "running",
        "stage": "rendering",
        "created_at": _iso(t0),
        "updated_at": _iso(t0 + 240.0),
        "error": None,
        "payload": {"user_ref": "auth_15cea000", "hairstyle_id": "surfer_style", "hair_color": "black"},
    }
    repo = _wire_repo([running_job])
    cfg = _make_cfg()
    scaler = RunPodAutoscaler(cfg=cfg, store=repo)
    live_pods = [
        {
            "id": "pod-running-surfer",
            "name": "a2-worker-as-20261228_001000",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_A40},
            "desiredStatus": "RUNNING",
        }
    ]
    terminated: List[str] = []
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: terminated.append(pid),
    )

    # 300s after pod spawn, surfer_style is actively running -> MUST NOT terminate
    s_run = scaler.reconcile_once_sync(now=t0 + 300.0)
    assert terminated == []
    assert "pod-running-surfer" in scaler._managed_pods

    # Simulate failure of surfer_style -> POST /v2/avatar/{id}/head admits fresh retry & dedupes repeat taps
    repo.use_supabase = False
    repo.update_job("job-surfer-running", {"status": "failed", "stage": "failed", "error": "interrupted by pod termination"})
    app = create_app(
        config=EngineConfig(supabase_url="", supabase_service_key="", gemini_api_key="", vlm_provider="none"),
        repo=repo,
    )
    post_head = next(
        r.endpoint for r in app.routes
        if getattr(r, "path", None) == "/v2/avatar/{avatar_id}/head"
        and "POST" in (getattr(r, "methods", None) or set())
    )
    req = HeadRenderRequest(
        user_ref="auth_15cea000",
        avatar_id="av_auth_15cea000",
        base_head_plate_uri="r2://ai-wardrobe/captures/auth_15cea000/head.jpg",
        hairstyle_id="surfer_style",
        hair_color="black",
    )
    r1 = post_head("av_auth_15cea000", req)
    r2 = post_head("av_auth_15cea000", req)
    assert r1.job_id != "job-surfer-running"
    assert r2.job_id == r1.job_id
    assert r1.status == "pending"


def test_d3_all_colors_n_presses_create_unique_pending_head_render_jobs() -> None:
    """All-colors generation: pressing Generate N=3 times across all
    25 catalog styles × 8 catalog colorways creates EXACTLY 1 segmentation job +
    200 unique pending head_render jobs (201 total rows, never 603), returning the
    exact same job_id per (style, color) on every press.
    """
    import json

    catalog_path = (
        Path(__file__).resolve().parents[2]
        / "assets"
        / "catalog"
        / "hairstyle_catalog.json"
    )
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    styles = catalog["styles"]
    expected_combos = [
        (s["id"], color)
        for s in styles
        for color in s["colorways"]
    ]
    assert len(expected_combos) == 200

    repo = Approach2Repository()
    app = create_app(
        config=EngineConfig(
            supabase_url="",
            supabase_service_key="",
            gemini_api_key="",
            vlm_provider="none",
        ),
        repo=repo,
    )
    post_plates = next(
        r.endpoint
        for r in app.routes
        if getattr(r, "path", None) == "/v2/avatar/{avatar_id}/plates"
        and "POST" in (getattr(r, "methods", None) or set())
    )
    post_head = next(
        r.endpoint
        for r in app.routes
        if getattr(r, "path", None) == "/v2/avatar/{avatar_id}/head"
        and "POST" in (getattr(r, "methods", None) or set())
    )

    user_ref = "auth_all_colors_idempotent"
    avatar_id = f"av_{user_ref}"
    seg_id_first: str | None = None
    head_ids_first: Dict[tuple[str, str], str] = {}

    for press in range(3):
        seg_res = post_plates(
            avatar_id,
            PlateSegmentationRequest(
                user_ref=user_ref,
                avatar_id=avatar_id,
                source_image_uri=f"r2://ai-wardrobe/captures/{user_ref}/body_front.jpg",
            ),
        )
        if press == 0:
            seg_id_first = seg_res.job_id
        else:
            assert seg_res.job_id == seg_id_first

        for style_id, hair_color in expected_combos:
            res = post_head(
                avatar_id,
                HeadRenderRequest(
                    user_ref=user_ref,
                    avatar_id=avatar_id,
                    base_head_plate_uri=f"r2://ai-wardrobe/captures/{user_ref}/headshot.jpg",
                    hairstyle_id=style_id,
                    hair_color=hair_color,
                ),
            )
            if press == 0:
                head_ids_first[(style_id, hair_color)] = res.job_id
            else:
                assert res.job_id == head_ids_first[(style_id, hair_color)]

    seg_rows = [j for j in repo._jobs.values() if j["job_type"] == "avatar_plate_segmentation"]
    head_rows = [j for j in repo._jobs.values() if j["job_type"] == "head_render"]
    assert len(seg_rows) == 1
    assert len(head_rows) == len(expected_combos)
    assert len(set(head_ids_first.values())) == len(expected_combos)
    assert all(j["status"] == "pending" for j in head_rows)



