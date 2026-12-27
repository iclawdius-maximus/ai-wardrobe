"""Focused tests for the 2026-12-27 headshot cold-start chain fixes.

Covers all three defects + must-not-regress guardrails:
  1. Shared Postgres heartbeat state propagates keep-alive grants and releases
     across paired Fly engines (`engine-1` and `engine-v2`).
  2. Heartbeat hard fuse respects the 8-minute bootstrap grace window:
     skips bootstrapping pods (<480s, logging once per pod, including prewarm
     and peer-adopted pods), and kills pods that are stale AND past grace.
  3. Distributed CAS spawn lease yields on SUPPLY_CONSTRAINT failure and is
     never acquired by a cooldown-blocked holder, so a healthy peer spawns on
     the very next tick — including under Postgres's `BEFORE UPDATE`
     `trg_approach2_subjects_updated_at` trigger that overwrites `updated_at`.
  4. Must-not-regress guardrails: blocked-idle fuse (10 min) STILL kills idle
     pods even with continuous fresh app heartbeats (5-hour-burn invariant),
     and compliance kill-sweep still kills banned/over-$1 pods immediately
     even inside bootstrap grace.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock

from approach2_engine.autoscaler import (
    BOOTSTRAP_GRACE_SEC,
    GPU_4090,
    GPU_A40,
    GPU_A100_80,
    GPU_L40,
    ManagedPod,
    RunPodAutoscaler,
)
from approach2_engine.config import EngineConfig
from approach2_engine.storage import (
    AUTOSCALER_SPAWN_LEASE_RELEASED_TAG,
    AUTOSCALER_SPAWN_LEASE_SUBJECT_ID,
    Approach2Repository,
)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _make_tap_jobs(user_ref: str, *, base_ts: float) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = [
        {
            "id": f"seg-{user_ref}-0",
            "job_type": "avatar_plate_segmentation",
            "status": "pending",
            "stage": "queued",
            "created_at": _iso(base_ts),
            "updated_at": _iso(base_ts),
            "payload": {
                "user_ref": user_ref,
                "subject_id": user_ref,
                "avatar_id": f"av_{user_ref}",
            },
        }
    ]
    for i in range(6):
        jobs.append(
            {
                "id": f"head-{user_ref}-{i}",
                "job_type": "head_render",
                "status": "pending",
                "stage": "queued",
                "created_at": _iso(base_ts + i + 1),
                "updated_at": _iso(base_ts + i + 1),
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
    )
    base.update(overrides)
    return EngineConfig(**base)


def test_shared_heartbeat_syncs_and_releases_across_paired_engines() -> None:
    """Defect 1 (engine side): heartbeat recorded on engine-1 is immediately
    visible on engine-2 via shared Postgres state, and release on either engine
    withdraws protection on both.
    """
    t0 = 1_766_856_000.0
    shared_repo = Approach2Repository()
    shared_repo.use_supabase = True
    cfg = _make_cfg()

    engine_v1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    engine_v2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)

    assert engine_v1.has_fresh_heartbeat(now=t0) is False
    assert engine_v2.has_fresh_heartbeat(now=t0) is False

    # App pings engine-1 with signed-in subject id
    engine_v1.record_heartbeat(subject_id="auth_15cea000", now=t0)
    assert engine_v1.fresh_heartbeat_subjects(now=t0 + 30.0) == ["auth_15cea000"]
    # Engine-2 sees the fresh heartbeat without having received a direct HTTP hit
    assert engine_v2.fresh_heartbeat_subjects(now=t0 + 30.0) == ["auth_15cea000"]
    assert engine_v2.has_fresh_heartbeat(now=t0 + 30.0) is True

    # App backgrounds and releases on engine-1 -> engine-2 sees release immediately
    engine_v1.release_prewarm(subject_id="auth_15cea000", now=t0 + 40.0)
    assert engine_v1.has_fresh_heartbeat(now=t0 + 45.0) is False
    assert engine_v2.has_fresh_heartbeat(now=t0 + 45.0) is False

    # Re-foregrounding pings engine-2 -> engine-1 sees it fresh again
    engine_v2.record_heartbeat(subject_id="auth_15cea000", now=t0 + 50.0)
    assert engine_v1.has_fresh_heartbeat(now=t0 + 60.0) is True
    assert engine_v2.has_fresh_heartbeat(now=t0 + 60.0) is True


def test_hard_fuse_skips_pod_inside_bootstrap_grace_and_kills_past_grace(
    monkeypatch,
) -> None:
    """Defect 2: heartbeat hard fuse MUST NOT kill a pod inside its 8-minute
    bootstrap grace window (prewarm or peer-adopted), logs skip only once per
    pod (not spammy), and kills once stale AND past grace.
    """
    t0 = 1_766_856_516.0  # 2026-12-27T17:28:36Z
    repo = Approach2Repository()
    repo.use_supabase = True
    repo.list_pending_queued_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]
    repo.list_active_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]

    cfg = _make_cfg(autoscaler_bootstrap_grace_sec=int(BOOTSTRAP_GRACE_SEC))
    autoscaler = RunPodAutoscaler(cfg=cfg, store=repo)

    pod_name = "a2-worker-as-" + datetime.fromtimestamp(t0, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_pods: List[Dict[str, Any]] = [
        {
            "id": "pod-boot-1",
            "name": pod_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": GPU_4090},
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

    # Register as a prewarm pod whose keep-alive was subsequently released (0 fresh heartbeats)
    autoscaler._managed_pods["pod-boot-1"] = ManagedPod(
        pod_id="pod-boot-1",
        name=pod_name,
        gpu_id=GPU_4090,
        spawned_at=t0,
        cost_per_hr=0.89,
        adopted=False,
    )
    autoscaler.release_prewarm(subject_id="auth_15cea000", now=t0 + 60.0)

    # Tick at 2 min, 4 min, 6 min (all < 8 min = 480s bootstrap grace): SKIPPED, never killed
    for delta in (120.0, 240.0, 360.0):
        s = autoscaler.reconcile_once_sync(now=t0 + delta)
        assert s["action"] == "hard_fuse_bootstrap_grace"
        assert s["bootstrap_grace_skipped"] == ["pod-boot-1"]
        assert s["pods"] == 1
        assert terminated == []

    # Skip log emitted ONCE per pod, not every tick
    grace_logs = [e for e in autoscaler._events if "HARD FUSE skipped bootstrapping pod id=pod-boot-1" in e]
    assert len(grace_logs) == 1

    # Tick at 8 min + 5s (485s >= 480s grace) with heartbeats still stale -> KILLED
    s_kill = autoscaler.reconcile_once_sync(now=t0 + 485.0)
    assert s_kill["action"] == "terminated:pod-boot-1"
    assert terminated == ["pod-boot-1"]
    assert s_kill["pods"] == 0

    # Also verify a peer-ADOPTED pod uses its embedded creation timestamp (not adoption time):
    # - 3 min old adopted pod -> skipped
    # - 9 min old adopted pod -> killed immediately on first tick
    old_ts = t0 - 600.0
    old_name = "a2-worker-as-" + datetime.fromtimestamp(old_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    young_ts = t0 + 500.0
    young_name = "a2-worker-as-" + datetime.fromtimestamp(young_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_pods[:] = [
        {
            "id": "pod-adopted-old",
            "name": old_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_A40},
        },
        {
            "id": "pod-adopted-young",
            "name": young_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_A40},
        },
    ]
    s_mix = autoscaler.reconcile_once_sync(now=young_ts + 120.0)
    assert "pod-adopted-old" in terminated
    assert "pod-adopted-young" not in terminated
    assert s_mix["bootstrap_grace_skipped"] == ["pod-adopted-young"]
    assert s_mix["pods"] == 1


def test_spawn_lease_yields_on_supply_constraint_and_healthy_peer_spawns(
    monkeypatch,
) -> None:
    """Defect 3:
      - Happy path: lease still prevents simultaneous double-spawn across paired engines.
      - Holder hits SUPPLY_CONSTRAINT on all tiers -> immediately yields lease in same tick ->
        healthy peer spawns on the very next tick (even 1s later, well inside 25s TTL).
      - Holder already cooldown-blocked on all tiers -> does NOT acquire the lease at all ->
        healthy peer spawns immediately with zero `lease_held` skips.
    """
    t0 = 1_766_858_000.0
    shared_repo = Approach2Repository()
    shared_repo.use_supabase = True
    tap_jobs = _make_tap_jobs("auth_15cea000", base_ts=t0)
    shared_repo.list_pending_queued_jobs = MagicMock(return_value=list(tap_jobs))  # type: ignore[method-assign]
    shared_repo.list_active_jobs = MagicMock(return_value=list(tap_jobs))  # type: ignore[method-assign]

    cfg = _make_cfg()
    engine_v2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)  # blocked holder
    engine_v1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)  # healthy peer

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: [])

    # Scenario A: engine_v2 holds lease, fails ALL tiers with SUPPLY_CONSTRAINT -> yields lease
    supply_err = RuntimeError(
        'RunPod GraphQL error: [{"message": "No instances", "extensions": {"code": "SUPPLY_CONSTRAINT"}}]'
    )
    spawn_mode = {"fail_all": True}
    spawns: List[tuple[str, str]] = []

    def _spawn_behavior(_cfg, gpu_id: str, run_id: str, _bs_path=None) -> Dict[str, Any]:
        if spawn_mode["fail_all"]:
            raise supply_err
        spawns.append((gpu_id, run_id))
        return {
            "id": f"pod-healthy-{len(spawns)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn_behavior)

    r_blocked = engine_v2.reconcile_once_sync(now=t0 + 10.0)
    assert "error" in r_blocked or r_blocked["action"].startswith("waiting")
    # Lease MUST be marked released so healthy peer is not vetoed
    lease_row = shared_repo._subjects.get(AUTOSCALER_SPAWN_LEASE_SUBJECT_ID)
    assert lease_row is not None
    assert lease_row["avatar_id"] == AUTOSCALER_SPAWN_LEASE_RELEASED_TAG
    # All three tiers on engine_v2 are now in cooldown
    assert engine_v2.is_gpu_in_cooldown(GPU_A40, now=t0 + 11.0) is True
    assert engine_v2.is_gpu_in_cooldown(GPU_L40, now=t0 + 11.0) is True
    assert engine_v2.is_gpu_in_cooldown(GPU_4090, now=t0 + 11.0) is True

    # Scenario B: engine_v2 ticks AGAIN while cooldown-blocked -> must NOT acquire lease!
    r_v2_again = engine_v2.reconcile_once_sync(now=t0 + 11.0)
    assert r_v2_again["action"] == "waiting_gpu_cooldown"
    assert shared_repo._subjects[AUTOSCALER_SPAWN_LEASE_SUBJECT_ID]["avatar_id"] == AUTOSCALER_SPAWN_LEASE_RELEASED_TAG

    # Healthy engine_v1 ticks 1 second later (well inside 25s TTL) -> spawns cleanly!
    spawn_mode["fail_all"] = False
    r_peer = engine_v1.reconcile_once_sync(now=t0 + 12.0)
    assert r_peer["action"] == "spawned:pod-healthy-1"
    assert r_peer["spawned_gpu"] == GPU_A40
    assert len(spawns) == 1

    # Scenario C (happy path): lease STILL blocks a second concurrent engine during TTL
    engine_v3 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    r_v3 = engine_v3.reconcile_once_sync(now=t0 + 13.0)
    assert r_v3["action"] == "lease_held"
    assert len(spawns) == 1


def test_postgres_updated_at_trigger_does_not_defeat_lease_release() -> None:
    """Regression test for the live Postgres trigger bug (`trg_approach2_subjects_updated_at`):
    Postgres unconditionally overwrites `updated_at = now()` on every UPDATE.
    Verify `release_autoscaler_spawn_lease` sets `avatar_id = 'lease:released'`
    and `try_acquire_autoscaler_spawn_lease` immediately succeeds for the peer
    even when `updated_at` is set to `now()` on release.
    """
    t0 = 1_766_859_000.0
    row_store: Dict[str, Dict[str, Any]] = {}

    class _FakeResp:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _TriggerAwareSession:
        def patch(self, _url: str, *, params: Dict[str, str], json: Dict[str, Any], **_kw: Any) -> _FakeResp:
            sid = params["subject_id"].removeprefix("eq.")
            row = row_store.get(sid)
            if row is None:
                return _FakeResp([])
            if "avatar_id" in params:
                want = params["avatar_id"].removeprefix("eq.")
                if row.get("avatar_id") != want:
                    return _FakeResp([])
            if "or" in params:
                or_expr = params["or"].strip("()")
                matched = False
                for clause in or_expr.split(","):
                    if clause.startswith("updated_at.lt."):
                        cutoff = clause.removeprefix("updated_at.lt.")
                        if str(row.get("updated_at") or "") < cutoff:
                            matched = True
                    elif clause.startswith("avatar_id.eq."):
                        val = clause.removeprefix("avatar_id.eq.")
                        if row.get("avatar_id") == val:
                            matched = True
                    elif clause == "avatar_id.is.null":
                        if row.get("avatar_id") is None:
                            matched = True
                if not matched:
                    return _FakeResp([])
            row.update(json)
            # Simulate Postgres BEFORE UPDATE trigger trg_approach2_subjects_updated_at!
            row["updated_at"] = _iso(t0 + 1.0)
            return _FakeResp([dict(row)])

        def post(self, _url: str, *, json: Dict[str, Any], **_kw: Any) -> _FakeResp:
            sid = json["subject_id"]
            if sid in row_store:
                return _FakeResp([])
            row_store[sid] = dict(json)
            return _FakeResp([dict(row_store[sid])])

    repo = Approach2Repository(supabase_url="https://supa.test", service_role_key="svc-key")
    repo.session = _TriggerAwareSession()  # type: ignore[assignment]

    # Engine-v2 acquires lease at t0
    assert repo.try_acquire_autoscaler_spawn_lease("engine-v2", ttl_sec=25.0, now=t0) is True
    # Engine-v1 is blocked at t0 + 0.5s while engine-v2 holds lease
    assert repo.try_acquire_autoscaler_spawn_lease("engine-v1", ttl_sec=25.0, now=t0 + 0.5) is False

    # Engine-v2 releases lease at t0 + 1s (trigger forces updated_at = t0 + 1s!)
    repo.release_autoscaler_spawn_lease("engine-v2")
    assert row_store[AUTOSCALER_SPAWN_LEASE_SUBJECT_ID]["avatar_id"] == AUTOSCALER_SPAWN_LEASE_RELEASED_TAG
    assert row_store[AUTOSCALER_SPAWN_LEASE_SUBJECT_ID]["updated_at"] == _iso(t0 + 1.0)

    # Engine-v1 MUST immediately acquire the lease at t0 + 1.5s despite recent updated_at!
    assert repo.try_acquire_autoscaler_spawn_lease("engine-v1", ttl_sec=25.0, now=t0 + 1.5) is True
    assert row_store[AUTOSCALER_SPAWN_LEASE_SUBJECT_ID]["avatar_id"] == "lease:engine-v1"


def test_regression_blocked_idle_fuse_and_compliance_sweep_never_exempted(
    monkeypatch,
) -> None:
    """Must-not-regress (5-hour-burn invariant + compliance sweep):
      1. Blocked-idle fuse (pending jobs + nothing running for >=10 min) STILL
         kills idle pods even when the app sends continuous fresh heartbeats
         every 45s across paired engines.
      2. Non-whitelisted / >$1.00/hr pods STILL die immediately via the
         compliance kill-sweep even when pod age is 10s (< 8-min bootstrap grace).
    """
    t0 = 1_766_860_000.0
    shared_repo = Approach2Repository()
    shared_repo.use_supabase = True
    tap_jobs = _make_tap_jobs("auth_burn_guard", base_ts=t0)
    shared_repo.list_pending_queued_jobs = MagicMock(return_value=list(tap_jobs))  # type: ignore[method-assign]
    shared_repo.list_active_jobs = MagicMock(return_value=[])  # type: ignore[method-assign]

    cfg = _make_cfg(
        autoscaler_blocked_idle_terminate_sec=600,
        autoscaler_bootstrap_grace_sec=480,
    )
    engine_v1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    engine_v2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)

    pod_name = "a2-worker-as-" + datetime.fromtimestamp(t0, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_pods: List[Dict[str, Any]] = [
        {
            "id": "pod-idle-1",
            "name": pod_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.89,
            "machine": {"gpuDisplayName": GPU_4090},
        },
        {
            "id": "pod-banned-young",
            "name": pod_name + "_bad",
            "desiredStatus": "RUNNING",
            "costPerHr": 2.09,
            "machine": {"gpuDisplayName": GPU_A100_80},
        },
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

    # Tick at t0 + 10s: banned A100 ($2.09/hr) is killed IMMEDIATELY despite age=10s < 480s grace!
    engine_v1.record_heartbeat(subject_id="auth_burn_guard", now=t0 + 10.0)
    s0 = engine_v1.reconcile_once_sync(now=t0 + 10.0)
    assert "pod-banned-young" in terminated
    assert "pod-idle-1" not in terminated
    assert s0["pods"] == 1

    # Simulate continuous foreground app heartbeats every 45s for >10 minutes while nothing runs
    for step in range(45, 630, 45):
        engine_v2.record_heartbeat(subject_id="auth_burn_guard", now=t0 + float(step))
    assert engine_v1.has_fresh_heartbeat(now=t0 + 620.0) is True
    assert engine_v2.has_fresh_heartbeat(now=t0 + 620.0) is True

    # At t0 + 620s (610s blocked >= 600s limit): blocked-idle fuse MUST kill pod-idle-1
    # even though heartbeats are fresh on both engines!
    s_kill = engine_v1.reconcile_once_sync(now=t0 + 620.0)
    assert s_kill["action"] == "blocked_idle_terminate"
    assert s_kill["blocked_idle_fuse"] is True
    assert "pod-idle-1" in terminated
    assert s_kill["pods"] == 0
