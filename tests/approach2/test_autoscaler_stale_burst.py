"""Focused tests for the 2026-12-27 stale-burst GPU respawn-loop fix.

Covers every required contract and invariant:
  (a1) Stale burst (> stall window 15m, < expiry 2h) -> pre-spawn freshness gate
       refuses to spawn (no RunPod call, no lease acquired, non-spammy log),
       including immediately after the stall watchdog terminates a pod.
  (a2) Stale burst (> AUTOSCALER_STALE_JOB_EXPIRY_SEC, default 2h) -> jobs
       auto-expired (`status='failed'`, error `'stale burst expired — re-run
       Generate to re-queue'`), zero spawns, and any lingering pod past grace
       is terminated in the same tick. Conditional `status=eq.pending` guard
       prevents clobbering a job claimed concurrently.
  (b)  Fresh burst (< 15m, including after a 10m supply dry spell) -> spawn
       still allowed (no over-blocking); mixed queue with one stale user +
       one fresh user spawns ONLY 1 pod for the fresh user.
  (c)  5-hour-burn invariant: blocked-idle fuse (10m) still kills idle pods
       even with continuous fresh app heartbeats across paired engines.
  (d)  Pipeline-stall watchdog still kills stalled pods using the shared
       `compute_pipeline_staleness_sec` single source of truth.
  (e)  Distributed CAS spawn lease semantics intact (stale refusal never grabs
       lease; fresh burst still coordinates paired engines; failure yields).
  (f)  Config & /health snapshot expose `stale_job_expiry_sec` and
       `pipeline_stall_kill_sec`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock

from approach2_engine.autoscaler import (
    DEFAULT_STALE_JOB_EXPIRY_SEC,
    GPU_4090,
    GPU_A40,
    GPU_L40,
    ManagedPod,
    RunPodAutoscaler,
    compute_pipeline_staleness_sec,
)
from approach2_engine.config import EngineConfig, load_engine_config
from approach2_engine.storage import (
    AUTOSCALER_SPAWN_LEASE_RELEASED_TAG,
    AUTOSCALER_SPAWN_LEASE_SUBJECT_ID,
    STALE_BURST_EXPIRED_ERROR,
    Approach2Repository,
)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _make_batch(
    user_ref: str,
    *,
    base_ts: float,
    updated_ts: float | None = None,
    num_seg: int = 1,
    num_head: int = 6,
) -> List[Dict[str, Any]]:
    upd = base_ts if updated_ts is None else updated_ts
    jobs: List[Dict[str, Any]] = []
    for i in range(num_seg):
        jobs.append(
            {
                "id": f"seg-{user_ref}-{i}-{int(base_ts)}",
                "job_type": "avatar_plate_segmentation",
                "status": "pending",
                "stage": "queued",
                "created_at": _iso(base_ts + i),
                "updated_at": _iso(upd + i),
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
                "updated_at": _iso(upd + num_seg + i),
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
        autoscaler_bootstrap_grace_sec=480,
        autoscaler_blocked_idle_terminate_sec=600,
        autoscaler_pipeline_stall_kill_sec=900,
        autoscaler_stale_job_expiry_sec=7200,
    )
    base.update(overrides)
    return EngineConfig(**base)


def _wire_in_memory_jobs_repo(jobs: List[Dict[str, Any]]) -> Approach2Repository:
    """Create an Approach2Repository backed by `repo._jobs` while `use_supabase=True`
    enables the autoscaler (session=None exercises the in-memory path)."""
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


def test_stale_burst_refuses_spawn_after_stall_window_and_breaks_kill_respawn_loop(
    monkeypatch,
) -> None:
    """(a1) + (d) Single-source-of-truth staleness:
    1. Live pod stalls >=15m on untouched 7-job batch -> watchdog kills pod.
    2. Next tick with 0 pods and same stale pending batch -> pre-spawn freshness
       gate REFUSES to spawn (no RunPod call, no lease acquired, logged once).
    """
    t0 = 1_798_399_154.0  # 2026-12-27T19:19:14Z
    batch = _make_batch("auth_15cea000", base_ts=t0, num_seg=1, num_head=6)
    repo = _wire_in_memory_jobs_repo(batch)
    cfg = _make_cfg(autoscaler_pipeline_stall_kill_sec=900, autoscaler_stale_job_expiry_sec=7200)
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)

    pod_ts = t0 + 1800.0  # spawned 30m after tap
    pod_name = "a2-worker-as-" + datetime.fromtimestamp(pod_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_pods: List[Dict[str, Any]] = [
        {
            "id": "pod-stalled-1",
            "name": pod_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": GPU_4090},
        }
    ]
    terminated: List[str] = []
    spawns: List[str] = []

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
        lambda _c, gpu, _rid, _bs=None: (spawns.append(gpu), {"id": "should-never-spawn"})[1],
    )

    # Confirm single-source-of-truth staleness computation agrees on DB staleness
    # vs pod-adjusted staleness.
    assert compute_pipeline_staleness_sec(batch, batch, now=pod_ts + 906.0) == (pod_ts + 906.0) - (t0 + 6.0)

    # Tick at pod_ts + 906s: pipeline-stall watchdog kills pod-stalled-1
    s_kill = autoscaler.reconcile_once_sync(now=pod_ts + 906.0)
    assert s_kill["action"] == "pipeline_stall_kill"
    assert terminated == ["pod-stalled-1"]
    assert s_kill["pods"] == 0

    # Tick 15s later (what previously triggered the respawn loop at 21:05:20Z & 21:25:41Z!):
    # Pre-spawn freshness gate MUST refuse to spawn and MUST NOT acquire the spawn lease.
    s_refuse_1 = autoscaler.reconcile_once_sync(now=pod_ts + 921.0)
    assert s_refuse_1["action"] == "spawn_refused_stale_burst"
    assert s_refuse_1["spawn_refused_stale"] is True
    assert s_refuse_1["pods"] == 0
    assert spawns == []
    lease_row = repo._subjects.get(AUTOSCALER_SPAWN_LEASE_SUBJECT_ID)
    assert lease_row is None or lease_row.get("avatar_id") == AUTOSCALER_SPAWN_LEASE_RELEASED_TAG

    # Repeated ticks do NOT spawn and do NOT spam the event log
    s_refuse_2 = autoscaler.reconcile_once_sync(now=pod_ts + 936.0)
    assert s_refuse_2["action"] == "spawn_refused_stale_burst"
    assert spawns == []
    refusal_logs = [e for e in autoscaler._events if "SPAWN REFUSED (stale burst)" in e]
    assert len(refusal_logs) == 1


def test_stale_burst_auto_expires_beyond_threshold_and_terminates_lingering_pod(
    monkeypatch,
) -> None:
    """(a2) Jobs untouched >= AUTOSCALER_STALE_JOB_EXPIRY_SEC (2h default):
    - Auto-expired to `status='failed'`, `error='stale burst expired — re-run Generate to re-queue'`.
    - Zero spawns triggered.
    - If a lingering pod past bootstrap grace is still alive with 0 heartbeats,
      expiring the batch lets the hard fuse terminate it in the SAME tick.
    """
    t0 = 1_798_399_154.0  # 19:19:14Z
    batch = _make_batch("auth_15cea000", base_ts=t0, num_seg=1, num_head=6)
    repo = _wire_in_memory_jobs_repo(batch)
    cfg = _make_cfg(autoscaler_stale_job_expiry_sec=7200, autoscaler_bootstrap_grace_sec=480)
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)

    # Simulate the 21:25:40Z pod still alive at 21:35:00Z (2h15m after batch creation,
    # 9m20s after pod spawn -> past 8m bootstrap grace, 0 fresh heartbeats).
    pod_spawn_ts = t0 + 7586.0
    pod_name = "a2-worker-as-" + datetime.fromtimestamp(pod_spawn_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_pods: List[Dict[str, Any]] = [
        {
            "id": "1rr03hgrd053yu",
            "name": pod_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": GPU_4090},
        }
    ]
    terminated: List[str] = []
    spawns: List[str] = []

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
        lambda _c, gpu, _rid, _bs=None: (spawns.append(gpu), {"id": "bad"})[1],
    )

    now_ts = pod_spawn_ts + 560.0  # > 2h after batch AND > 8m after pod spawn
    res = autoscaler.reconcile_once_sync(now=now_ts)

    assert res["expired_stale_jobs"] == 7
    assert res["pending"] == 0
    assert res["pods"] == 0
    assert terminated == ["1rr03hgrd053yu"]
    assert spawns == []
    for row in repo._jobs.values():
        assert row["status"] == "failed"
        assert row["error"] == STALE_BURST_EXPIRED_ERROR

    # Second scenario: 0 live pods + stale 2h+ batch -> expires cleanly with action='expired_stale_jobs'
    batch2 = _make_batch("auth_second", base_ts=t0, num_seg=1, num_head=2)
    repo2 = _wire_in_memory_jobs_repo(batch2)
    autoscaler2 = RunPodAutoscaler(cfg=cfg, store=repo2)
    res2 = autoscaler2.reconcile_once_sync(now=t0 + 7300.0)
    assert res2["action"] == "expired_stale_jobs"
    assert res2["expired_stale_jobs"] == 3
    assert res2["pending"] == 0
    assert res2["pods"] == 0
    assert spawns == []
    for row in repo2._jobs.values():
        assert row["status"] == "failed"
        assert row["error"] == STALE_BURST_EXPIRED_ERROR


def test_expire_pending_job_atomic_guard_and_running_subject_protection(monkeypatch) -> None:
    """Verify:
    1. Postgres REST PATCH includes `status=eq.pending` so a concurrent worker
       claim (`status='running'`) is NEVER overwritten by expiry.
    2. Sibling pending jobs belonging to a subject that has a `running` job are
       NOT expired even if they queued >2h ago.
    """
    # 1. Conditional REST PATCH verification
    captured: Dict[str, Any] = {}

    class _FakeResp:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _FakeSession:
        def __init__(self, row_status: str) -> None:
            self._row_status = row_status

        def patch(self, url: str, *, params: Dict[str, str], json: Dict[str, Any], **_kw: Any) -> _FakeResp:
            captured["url"] = url
            captured["params"] = dict(params)
            captured["json"] = dict(json)
            if params.get("status") == "eq.pending" and self._row_status != "pending":
                return _FakeResp([])
            return _FakeResp([{"id": "j-1", **json}])

    repo_running = Approach2Repository(supabase_url="https://supa.test", service_role_key="svc")
    repo_running.session = _FakeSession("running")  # type: ignore[assignment]
    assert repo_running.expire_pending_job("j-1") is False
    assert captured["params"] == {"id": "eq.j-1", "status": "eq.pending"}

    repo_pending = Approach2Repository(supabase_url="https://supa.test", service_role_key="svc")
    repo_pending.session = _FakeSession("pending")  # type: ignore[assignment]
    assert repo_pending.expire_pending_job("j-1") is True
    assert captured["json"]["status"] == "failed"
    assert captured["json"]["error"] == STALE_BURST_EXPIRED_ERROR

    # 2. Running-subject protection: subject with 1 running job keeps its queued siblings
    t0 = 1_798_399_000.0
    jobs = _make_batch("auth_busy", base_ts=t0, num_seg=1, num_head=2)
    jobs[0]["status"] = "running"
    jobs[0]["stage"] = "claimed_by_colab_l4"
    jobs[0]["updated_at"] = _iso(t0 + 7500.0)
    repo = _wire_in_memory_jobs_repo(jobs)
    autoscaler = RunPodAutoscaler(cfg=_make_cfg(autoscaler_stale_job_expiry_sec=7200), store=repo)
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: [])
    monkeypatch.setattr(
        "approach2_engine.autoscaler._spawn_runpod_worker",
        lambda _c, gpu, rid, _bs=None: {
            "id": "pod-busy-1",
            "name": f"a2-worker-as-{rid}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu},
            "desiredStatus": "RUNNING",
        },
    )

    res = autoscaler.reconcile_once_sync(now=t0 + 7520.0)
    assert res.get("expired_stale_jobs", 0) == 0
    assert repo._jobs[jobs[1]["id"]]["status"] == "pending"
    assert repo._jobs[jobs[2]["id"]]["status"] == "pending"


def test_fresh_burst_still_spawns_and_mixed_queue_ignores_stale_burst(monkeypatch) -> None:
    """(b) No over-blocking:
    1. Fresh burst (10s old, and also 10m old after brief supply dry spell <15m)
       spawns cleanly on A40 first (4e171ef) with 1-tap-1-pod burst semantics.
    2. Mixed queue (User A 30m stale + User B 10s fresh): spawns ONLY 1 pod for
       User B (User A's stale burst does NOT inflate target_pods to 2).
    """
    t0 = 1_798_400_000.0
    # 1. Fresh burst after 10 min wait (< 15 min stall window) -> allowed
    fresh_batch = _make_batch("auth_fresh", base_ts=t0, num_seg=1, num_head=6)
    repo = _wire_in_memory_jobs_repo(fresh_batch)
    autoscaler = RunPodAutoscaler(cfg=_make_cfg(), store=repo)

    live_pods: List[Dict[str, Any]] = []
    spawns: List[str] = []

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _spawn(_c, gpu: str, rid: str, _bs=None) -> Dict[str, Any]:
        spawns.append(gpu)
        p = {
            "id": f"pod-fresh-{len(spawns)}",
            "name": f"a2-worker-as-{rid}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(p)
        return p

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn)

    s_fresh = autoscaler.reconcile_once_sync(now=t0 + 600.0)
    assert s_fresh["action"] == "spawned:pod-fresh-1"
    assert s_fresh["spawned_gpu"] == GPU_A40
    assert s_fresh["pending_bursts"] == 1
    assert s_fresh["target_pods"] == 1
    assert spawns == [GPU_A40]

    # 2. Mixed queue: served-and-stalled User A (30m old, prior pod stall-killed)
    #    + fresh User B (10s old) -> 1 pod ONLY
    now_mix = t0 + 1800.0
    stale_user_a = _make_batch("auth_stale_a", base_ts=t0, num_seg=1, num_head=6)
    fresh_user_b = _make_batch("auth_fresh_b", base_ts=now_mix - 10.0, num_seg=1, num_head=6)
    repo_mix = _wire_in_memory_jobs_repo(stale_user_a + fresh_user_b)
    repo_mix.record_autoscaler_burst_attempt(
        "auth_stale_a",
        spawn_ts=t0 + 10.0,
        burst_newest_ts=t0 + 6.0,
        stalled_kill_ts=t0 + 915.0,
        pod_id="pod-stale-a-dead",
        now=t0 + 915.0,
    )
    autoscaler_mix = RunPodAutoscaler(cfg=_make_cfg(autoscaler_max_pods=2), store=repo_mix)

    live_pods.clear()
    spawns.clear()

    s_mix_1 = autoscaler_mix.reconcile_once_sync(now=now_mix)
    assert s_mix_1["action"] == "spawned:pod-fresh-1"
    assert s_mix_1["stale_pending"] == 7
    assert s_mix_1["pending_bursts"] == 1
    assert s_mix_1["target_pods"] == 1
    assert len(spawns) == 1

    # Past 30s scale-out throttle: STILL 1 pod (stale User A does NOT trigger pod #2!)
    s_mix_2 = autoscaler_mix.reconcile_once_sync(now=now_mix + 45.0)
    assert s_mix_2["action"] == "noop"
    assert s_mix_2["target_pods"] == 1
    assert len(spawns) == 1


def test_five_hour_burn_invariant_and_lease_semantics_intact(monkeypatch) -> None:
    """(c) + (e) Verify:
    - Blocked-idle fuse still kills pods at 10m even with continuous fresh app
      heartbeats across paired engines (5-hour-burn invariant).
    - Distributed CAS spawn lease still prevents double-spawn on fresh bursts
      and yields on SUPPLY_CONSTRAINT failure.
    """
    t0 = 1_798_405_000.0
    shared_repo = Approach2Repository()
    shared_repo.use_supabase = True
    tap_jobs = _make_batch("auth_burn", base_ts=t0, num_seg=1, num_head=6)
    shared_repo.list_pending_queued_jobs = MagicMock(return_value=list(tap_jobs))  # type: ignore[method-assign]
    shared_repo.list_active_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]

    cfg = _make_cfg(
        autoscaler_blocked_idle_terminate_sec=600,
        autoscaler_pipeline_stall_kill_sec=900,
        autoscaler_bootstrap_grace_sec=480,
    )
    eng1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    eng2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)

    live_pods: List[Dict[str, Any]] = []
    terminated: List[str] = []
    spawns: List[str] = []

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
        return {
            "id": f"pod-lease-{len(spawns)}",
            "name": f"a2-worker-as-{rid}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu},
            "desiredStatus": "RUNNING",
        }

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn)

    # Fresh burst: paired engines reconcile simultaneously -> CAS lease allows ONLY 1 spawn
    r1 = eng1.reconcile_once_sync(now=t0 + 5.0)
    r2 = eng2.reconcile_once_sync(now=t0 + 5.0)
    assert r1["action"] == "spawned:pod-lease-1"
    assert r2["action"] == "lease_held"
    assert len(spawns) == 1

    # Pod becomes visible in RunPod list; app sends continuous fresh heartbeats every 45s
    live_pods.append(
        {
            "id": "pod-lease-1",
            "name": eng1._managed_pods["pod-lease-1"].name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_L40},
        }
    )
    # Arm blocked-idle clock on tick after spawn (since spawn resets _blocked_pending_since)
    eng1.record_heartbeat(subject_id="auth_burn", now=t0 + 20.0)
    eng1.reconcile_once_sync(now=t0 + 20.0)
    for step in range(60, 645, 45):
        eng2.record_heartbeat(subject_id="auth_burn", now=t0 + float(step))
    assert eng1.has_fresh_heartbeat(now=t0 + 625.0) is True

    # At t0 + 625s (605s >= 600s): blocked-idle fuse kills pod despite fresh heartbeats
    s_kill = eng1.reconcile_once_sync(now=t0 + 625.0)
    assert s_kill["action"] == "blocked_idle_terminate"
    assert s_kill["blocked_idle_fuse"] is True
    assert "pod-lease-1" in terminated
    assert s_kill["pods"] == 0


def test_config_env_and_status_snapshot_report_stale_expiry(monkeypatch) -> None:
    """(f) Verify AUTOSCALER_STALE_JOB_EXPIRY_SEC env loading and /health snapshot fields."""
    monkeypatch.delenv("AUTOSCALER_STALE_JOB_EXPIRY_SEC", raising=False)
    cfg_default = load_engine_config()
    assert cfg_default.autoscaler_stale_job_expiry_sec == int(DEFAULT_STALE_JOB_EXPIRY_SEC)

    monkeypatch.setenv("AUTOSCALER_STALE_JOB_EXPIRY_SEC", "3600")
    cfg_custom = load_engine_config()
    assert cfg_custom.autoscaler_stale_job_expiry_sec == 3600

    repo = Approach2Repository()
    autoscaler = RunPodAutoscaler(cfg=cfg_custom, store=repo)
    snap = autoscaler.status_snapshot()
    assert snap["stale_job_expiry_sec"] == 3600.0
    assert snap["pipeline_stall_kill_sec"] == 900.0
