"""Focused tests for the 2026-12-27 one-instance autoscaler invariant.

Verifies:
  1. One tap of "Generate my previews" (2 avatar_plate_segmentation + 6 head_render
     for one user_ref) provisions EXACTLY ONE pod across repeated reconcile ticks
     (including past the 30s scale-out throttle), using A40 -> L40 priority.
  2. A second concurrent user's batch (or second distinct request burst >60s later /
     distinct batch_id) scales to 2 pods, while a third concurrent user stays capped
     at AUTOSCALER_MAX_PODS=2.
  3. Concurrent POST /v2/prewarm + nudged reconcile_once_sync (the live race traced
     at 2026-12-27T16:52:17-19Z) is serialized by `_reconcile_lock` and spawns
     EXACTLY ONE pod (never two 1s apart).
  4. Live guardrails remain intact: GPU whitelist, $1.00/hr cap + compliance sweep,
     A40/L40 priority (4e171ef), blocked-idle fuse, and pipeline-stall kill watchdog.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock

from approach2_engine.autoscaler import (
    GPU_4090,
    GPU_A40,
    GPU_A100_80,
    GPU_L40,
    ManagedPod,
    RunPodAutoscaler,
    count_pending_work_bursts,
)
from approach2_engine.config import EngineConfig
from approach2_engine.storage import Approach2Repository


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _make_tap_batch(
    user_ref: str,
    *,
    base_ts: float,
    num_seg: int = 2,
    num_head: int = 6,
    batch_id: str | None = None,
) -> List[Dict[str, Any]]:
    """Build a realistic single-tap Generate-my-previews batch (2 seg + 6 head_render)."""
    styles = ["buzz", "crop_fade", "curtains", "man_bun_long", "textured_quiff", "waves"]
    jobs: List[Dict[str, Any]] = []
    offset = 0.0
    for i in range(num_seg):
        payload: Dict[str, Any] = {
            "user_ref": user_ref,
            "subject_id": user_ref,
            "avatar_id": f"av_{user_ref}",
        }
        if batch_id:
            payload["batch_id"] = batch_id
        jobs.append(
            {
                "id": f"seg-{user_ref}-{i}-{int(base_ts)}",
                "job_type": "avatar_plate_segmentation",
                "status": "pending",
                "stage": "queued",
                "created_at": _iso(base_ts + offset),
                "updated_at": _iso(base_ts + offset),
                "payload": payload,
            }
        )
        offset += 0.9
    for i in range(num_head):
        payload = {
            "user_ref": user_ref,
            "avatar_id": f"av_{user_ref}",
            "hairstyle_id": styles[i % len(styles)],
            "hair_color": "black",
        }
        if batch_id:
            payload["batch_id"] = batch_id
        jobs.append(
            {
                "id": f"head-{user_ref}-{i}-{int(base_ts)}",
                "job_type": "head_render",
                "status": "pending",
                "stage": "queued",
                "created_at": _iso(base_ts + offset),
                "updated_at": _iso(base_ts + offset),
                "payload": payload,
            }
        )
        offset += 0.9
    return jobs


def _make_autoscaler(
    pending_box: Dict[str, List[Dict[str, Any]]],
    *,
    active_box: Dict[str, List[Dict[str, Any]]] | None = None,
    max_pods: int = 2,
) -> RunPodAutoscaler:
    repo = Approach2Repository()
    repo.use_supabase = True
    repo.list_pending_queued_jobs = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda: list(pending_box["jobs"])
    )
    if active_box is None:
        repo.list_active_jobs = MagicMock(  # type: ignore[method-assign]
            side_effect=lambda: list(pending_box["jobs"])
        )
    else:
        repo.list_active_jobs = MagicMock(  # type: ignore[method-assign]
            side_effect=lambda: list(active_box["jobs"])
        )
    cfg = EngineConfig(
        supabase_url="https://supa.test",
        supabase_service_key="svc-key",
        gemini_api_key="",
        vlm_provider="none",
        runpod_api_key="rp-test-key",
        autoscaler_max_pods=max_pods,
        autoscaler_gpu_cooldown_sec=600,
    )
    return RunPodAutoscaler(cfg=cfg, store=repo)


def test_count_pending_work_bursts_grouping_rules() -> None:
    t0 = 1_760_000_000.0
    # 1. Single tap (8 same-user jobs within ~7s) -> 1 burst
    tap_a = _make_tap_batch("auth_user_a", base_ts=t0)
    assert len(tap_a) == 8
    assert count_pending_work_bursts(tap_a) == 1

    # 2. Second concurrent user -> 2 bursts
    tap_b = _make_tap_batch("auth_user_b", base_ts=t0 + 2.0)
    assert count_pending_work_bursts(tap_a + tap_b) == 2

    # 3. Same user submits a second distinct tap >60s later -> 2 bursts
    tap_a2 = _make_tap_batch("auth_user_a", base_ts=t0 + 90.0, num_seg=0, num_head=2)
    assert count_pending_work_bursts(tap_a + tap_a2) == 2

    # 4. Same user with two explicit distinct batch_ids -> 2 bursts
    batch_1 = _make_tap_batch("auth_user_a", base_ts=t0, batch_id="b1")
    batch_2 = _make_tap_batch("auth_user_a", base_ts=t0 + 1.0, batch_id="b2")
    assert count_pending_work_bursts(batch_1 + batch_2) == 2

    # 5. Jobs without timestamps sharing same avatar_id (with or without _mode3a) / subject -> 1 burst
    no_ts = [
        {"id": "j1", "job_type": "head_render", "payload": {"avatar_id": "av_auth_u1"}},
        {"id": "j2", "job_type": "head_render", "payload": {"user_ref": "auth_u1"}},
        {"id": "j3", "job_type": "avatar_plate_segmentation", "payload": {"subject_id": "auth_u1"}},
        {"id": "j4", "job_type": "outfit_render", "payload": {"avatar_id": "av_auth_u1_mode3a"}},
    ]
    assert count_pending_work_bursts(no_ts) == 1
    # Distinct av_auth_<uid> avatars do NOT collide
    distinct_av = [
        {"id": "j1", "job_type": "head_render", "payload": {"avatar_id": "av_auth_u1"}},
        {"id": "j2", "job_type": "head_render", "payload": {"avatar_id": "av_auth_u2"}},
    ]
    assert count_pending_work_bursts(distinct_av) == 2

    # 6. Empty queue -> 0 bursts
    assert count_pending_work_bursts([]) == 0


def test_single_tap_8_jobs_spawns_only_one_pod_and_second_batch_scales_to_two(
    monkeypatch,
) -> None:
    """Core mission proof:
      - One tap's 8 same-subject jobs (2 segmentation + 6 head_render) spawn
        EXACTLY 1 pod (A40 first per 4e171ef) and NEVER scale to 2 on later ticks.
      - Adding a second concurrent user's batch scales to 2 pods.
      - Adding a third concurrent user respects the 2-pod global cap.
    """
    t0 = 1_760_000_000.0
    tap_user_a = _make_tap_batch("auth_user_a", base_ts=t0, num_seg=2, num_head=6)
    pending_box: Dict[str, List[Dict[str, Any]]] = {"jobs": list(tap_user_a)}
    autoscaler = _make_autoscaler(pending_box, max_pods=2)

    live_pods: List[Dict[str, Any]] = []
    spawn_calls: List[str] = []

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _fake_spawn(_cfg, gpu_id: str, run_id: str, _bs_path=None) -> Dict[str, Any]:
        spawn_calls.append(gpu_id)
        cost = {GPU_A40: 0.79, GPU_L40: 0.82, GPU_4090: 0.89}.get(gpu_id, 0.79)
        pod = {
            "id": f"pod-{len(spawn_calls)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": cost,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _fake_spawn)

    # Tick 1 (t0 + 10s): spawns Pod #1 (A40 first per 4e171ef)
    s1 = autoscaler.reconcile_once_sync(now=t0 + 10.0)
    assert s1["action"] == "spawned:pod-1"
    assert s1["spawned_gpu"] == GPU_A40
    assert s1["pending"] == 8
    assert s1["pending_bursts"] == 1
    assert s1["target_pods"] == 1
    assert s1["pods"] == 1
    assert len(spawn_calls) == 1

    # Ticks 2..5 (well past the 30s scale-out window while all 8 jobs remain pending):
    # MUST NOT spawn a second pod for the same tap batch!
    for delta in (45.0, 90.0, 150.0, 240.0):
        st = autoscaler.reconcile_once_sync(now=t0 + delta)
        assert st["action"] == "noop"
        assert st["pending"] == 8
        assert st["pending_bursts"] == 1
        assert st["target_pods"] == 1
        assert st["pods"] == 1
        assert len(autoscaler._managed_pods) == 1
        assert len(spawn_calls) == 1

    # Now a SECOND concurrent user taps Generate -> 16 pending jobs, 2 distinct bursts -> scales to 2!
    tap_user_b = _make_tap_batch("auth_user_b", base_ts=t0 + 250.0, num_seg=2, num_head=6)
    pending_box["jobs"] = list(tap_user_a) + list(tap_user_b)
    s_two = autoscaler.reconcile_once_sync(now=t0 + 260.0)
    assert s_two["action"] == "spawned:pod-2"
    assert s_two["spawned_gpu"] == GPU_A40
    assert s_two["pending_bursts"] == 2
    assert s_two["target_pods"] == 2
    assert s_two["pods"] == 2
    assert len(spawn_calls) == 2

    # A THIRD concurrent user arrives -> 3 bursts, still capped at AUTOSCALER_MAX_PODS=2!
    tap_user_c = _make_tap_batch("auth_user_c", base_ts=t0 + 300.0, num_seg=1, num_head=6)
    pending_box["jobs"].extend(tap_user_c)
    s_three = autoscaler.reconcile_once_sync(now=t0 + 310.0)
    assert s_three["action"] == "noop"
    assert s_three["pending_bursts"] == 3
    assert s_three["target_pods"] == 2
    assert s_three["pods"] == 2
    assert len(spawn_calls) == 2


def test_prewarm_and_reconcile_concurrent_race_spawns_only_one_pod(monkeypatch) -> None:
    """Reproduces the live 2026-12-27T16:52:17-19Z race:
    POST /v2/prewarm and nudged reconcile_once_sync run simultaneously on
    two threads. `_reconcile_lock` serializes them so ONLY 1 pod ever spawns.
    """
    t0 = time.time()
    pending_box: Dict[str, List[Dict[str, Any]]] = {
        "jobs": _make_tap_batch("auth_race_user", base_ts=t0, num_seg=1, num_head=6)
    }
    autoscaler = _make_autoscaler(pending_box, max_pods=2)

    live_pods: List[Dict[str, Any]] = []
    spawn_calls: List[tuple[str, str]] = []
    entered_spawn = threading.Event()

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _slow_spawn(_cfg, gpu_id: str, run_id: str, _bs_path=None) -> Dict[str, Any]:
        entered_spawn.set()
        time.sleep(0.15)  # simulate RunPod GraphQL network RTT
        spawn_calls.append((gpu_id, run_id))
        pod = {
            "id": f"pod-race-{len(spawn_calls)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }
        # Simulate brief RunPod eventual-consistency lag (pod not yet in live_pods)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _slow_spawn)

    results: Dict[str, Any] = {}

    def _run_prewarm() -> None:
        results["prewarm"] = autoscaler.request_prewarm(subject_id="auth_race_user")

    def _run_reconcile() -> None:
        entered_spawn.wait(timeout=2.0)
        results["reconcile"] = autoscaler.reconcile_once_sync()

    th_pw = threading.Thread(target=_run_prewarm)
    th_rc = threading.Thread(target=_run_reconcile)
    th_pw.start()
    th_rc.start()
    th_pw.join(timeout=5.0)
    th_rc.join(timeout=5.0)

    assert len(spawn_calls) == 1, f"Expected exactly 1 pod spawn, got {spawn_calls}"
    assert spawn_calls[0][0] == GPU_A40  # prewarm honors 4e171ef A40 priority
    assert len(autoscaler._managed_pods) == 1
    assert results["reconcile"]["action"] == "noop"
    assert results["reconcile"]["pods"] == 1


def test_guardrails_preserved_compliance_sweep_and_stall_watchdog(monkeypatch) -> None:
    """Verify whitelist/$1 cap compliance sweep + pipeline-stall kill watchdog stay active."""
    t0 = 1_760_000_000.0
    pending_box: Dict[str, List[Dict[str, Any]]] = {
        "jobs": _make_tap_batch("auth_guard", base_ts=t0, num_seg=1, num_head=6)
    }
    autoscaler = _make_autoscaler(pending_box, max_pods=2)

    terminated: List[str] = []
    live_pods: List[Dict[str, Any]] = [
        {
            "id": "pod-banned-a100",
            "name": "a2-worker-as-bad",
            "desiredStatus": "RUNNING",
            "costPerHr": 2.09,
            "machine": {"gpuDisplayName": GPU_A100_80},
        },
        {
            "id": "pod-ok-a40",
            "name": "a2-worker-as-good",
            "desiredStatus": "RUNNING",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_A40},
        },
    ]

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (
            terminated.append(pid),
            live_pods.__setitem__(slice(None), [p for p in live_pods if p["id"] != pid]),
        ),
    )

    # Tick at t0 + 60s: compliance sweep kills A100-80 ($2.09/hr), keeps compliant A40
    s1 = autoscaler.reconcile_once_sync(now=t0 + 60.0)
    assert "pod-banned-a100" in terminated
    assert set(autoscaler._managed_pods.keys()) == {"pod-ok-a40"}
    assert s1["pods"] == 1

    # Tick at t0 + 960s (>15 min with zero DB job progress): pipeline-stall watchdog kills pod-ok-a40!
    autoscaler._managed_pods["pod-ok-a40"].adopted = True
    s2 = autoscaler.reconcile_once_sync(now=t0 + 960.0)
    assert s2["action"] == "pipeline_stall_kill"
    assert "pod-ok-a40" in terminated
    assert s2["pods"] == 0

    # Cross-engine adoption anti-thrash: an adopted pod freshly spawned 15s ago by the
    # paired Fly engine (timestamp in pod name) MUST NOT be killed on older pending jobs.
    fresh_ts = t0 + 980.0
    fresh_name = "a2-worker-as-" + datetime.fromtimestamp(fresh_ts, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_pods[:] = [
        {
            "id": "pod-fresh-peer",
            "name": fresh_name,
            "desiredStatus": "RUNNING",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": GPU_A40},
        }
    ]
    s3 = autoscaler.reconcile_once_sync(now=fresh_ts + 15.0)
    assert s3["action"] == "noop"
    assert s3["pods"] == 1
    assert "pod-fresh-peer" not in terminated
    # Once THAT pod also stalls for >=900s with zero DB progress, it IS killed.
    s4 = autoscaler.reconcile_once_sync(now=fresh_ts + 920.0)
    assert s4["action"] == "pipeline_stall_kill"
    assert "pod-fresh-peer" in terminated
    assert s4["pods"] == 0


def test_a40_to_l40_fallback_and_blocked_idle_fuse(monkeypatch) -> None:
    """Verify A40 -> L40 priority (4e171ef) and blocked-idle fuse (94aef03/abc1c49)."""
    t0 = 1_760_000_000.0
    pending_box: Dict[str, List[Dict[str, Any]]] = {
        "jobs": _make_tap_batch("auth_fb", base_ts=t0, num_seg=0, num_head=6)
    }
    active_box: Dict[str, List[Dict[str, Any]]] = {"jobs": []}
    autoscaler = _make_autoscaler(pending_box, active_box=active_box, max_pods=2)

    live_pods: List[Dict[str, Any]] = []
    attempts: List[str] = []
    terminated: List[str] = []

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))
    monkeypatch.setattr(
        "approach2_engine.autoscaler._terminate_runpod_worker",
        lambda _k, pid: (
            terminated.append(pid),
            live_pods.__setitem__(slice(None), [p for p in live_pods if p["id"] != pid]),
        ),
    )

    def _spawn_a40_dry(_cfg, gpu_id: str, run_id: str, _bs_path=None) -> Dict[str, Any]:
        attempts.append(gpu_id)
        if gpu_id == GPU_A40:
            raise RuntimeError('RunPod GraphQL error: [{"extensions": {"code": "SUPPLY_CONSTRAINT"}}]')
        pod = {
            "id": "pod-l40-1",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": 0.82,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _spawn_a40_dry)

    # A40 dry -> L40 backs it up same tick; 6 head_render jobs -> still 1 pod
    s1 = autoscaler.reconcile_once_sync(now=t0 + 10.0)
    assert attempts == [GPU_A40, GPU_L40]
    assert s1["action"] == "spawned:pod-l40-1"
    assert s1["spawned_gpu"] == GPU_L40
    assert s1["pods"] == 1
    assert GPU_4090 not in attempts

    # Blocked-idle fuse: pending jobs with nothing active for >=600s terminates pod even with heartbeat
    autoscaler.record_heartbeat(subject_id="auth_fb", now=t0 + 620.0)
    s_arm = autoscaler.reconcile_once_sync(now=t0 + 20.0)
    assert s_arm["pods"] == 1
    s_kill = autoscaler.reconcile_once_sync(now=t0 + 630.0)
    assert s_kill["action"] == "blocked_idle_terminate"
    assert s_kill["blocked_idle_fuse"] is True
    assert "pod-l40-1" in terminated
    assert s_kill["pods"] == 0


def test_paired_fly_engines_distributed_spawn_lease_prevents_double_spawn(
    monkeypatch,
) -> None:
    """Reproduces the live 2026-12-27T17:13:24Z split-brain race between
    `ai-wardrobe-approach2-engine` (v1) and `ai-wardrobe-approach2-engine-v2` (v2):
    both see 0 live pods at the same second for one tap's batch. The distributed
    spawn lease guarantees AT MOST ONE engine spawns a pod.
    """
    t0 = 1_760_000_000.0
    shared_repo = Approach2Repository()
    shared_repo.use_supabase = True
    tap_jobs = _make_tap_batch("auth_split_brain", base_ts=t0, num_seg=2, num_head=6)
    shared_repo.list_pending_queued_jobs = MagicMock(return_value=list(tap_jobs))  # type: ignore[method-assign]
    shared_repo.list_active_jobs = MagicMock(return_value=list(tap_jobs))  # type: ignore[method-assign]

    cfg = EngineConfig(
        supabase_url="https://supa.test",
        supabase_service_key="svc-key",
        gemini_api_key="",
        vlm_provider="none",
        runpod_api_key="rp-test-key",
        autoscaler_max_pods=2,
    )
    engine_v1 = RunPodAutoscaler(cfg=cfg, store=shared_repo)
    engine_v2 = RunPodAutoscaler(cfg=cfg, store=shared_repo)

    # Simulate both engines querying RunPod BEFORE the first pod appears in live list
    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: [])
    spawns: List[str] = []

    def _fake_spawn(_cfg, gpu_id: str, run_id: str, _bs_path=None) -> Dict[str, Any]:
        spawns.append(f"{gpu_id}:{run_id}")
        return {
            "id": f"pod-peer-{len(spawns)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": 0.79,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _fake_spawn)

    # Both engines reconcile at the exact same timestamp t0 + 5s
    r1 = engine_v1.reconcile_once_sync(now=t0 + 5.0)
    r2 = engine_v2.reconcile_once_sync(now=t0 + 5.0)

    assert len(spawns) == 1, f"Expected 1 pod across paired engines, got {spawns}"
    assert r1["action"].startswith("spawned:")
    assert r2["action"] == "lease_held"


def test_single_tap_all_colors_48_jobs_spawns_only_one_pod(monkeypatch) -> None:
    """All-colors generation (2026-12-27): one tap enqueuing 1 segmentation +
    48 head_render jobs (6 styles × 8 catalog colors) for a single user_ref
    MUST count as 1 burst and spawn EXACTLY ONE pod that drains serially.
    """
    t0 = 1_760_000_000.0
    user_ref = "auth_all_colors_user"
    styles = ["buzz", "crop_fade", "curtains", "man_bun_long", "textured_quiff", "waves"]
    colors = ["black", "dark_brown", "chestnut", "blonde", "auburn", "gray", "silver", "platinum"]

    jobs: List[Dict[str, Any]] = [
        {
            "id": "seg-all-colors-0",
            "job_type": "avatar_plate_segmentation",
            "status": "pending",
            "stage": "queued",
            "created_at": _iso(t0),
            "updated_at": _iso(t0),
            "payload": {
                "user_ref": user_ref,
                "subject_id": user_ref,
                "avatar_id": f"av_{user_ref}",
            },
        }
    ]
    offset = 0.5
    for color in colors:
        for style in styles:
            jobs.append(
                {
                    "id": f"head-{style}-{color}",
                    "job_type": "head_render",
                    "status": "pending",
                    "stage": "queued",
                    "created_at": _iso(t0 + offset),
                    "updated_at": _iso(t0 + offset),
                    "payload": {
                        "user_ref": user_ref,
                        "avatar_id": f"av_{user_ref}",
                        "hairstyle_id": style,
                        "hair_color": color,
                    },
                }
            )
            offset += 0.2

    assert len(jobs) == 49
    assert count_pending_work_bursts(jobs) == 1

    pending_box: Dict[str, List[Dict[str, Any]]] = {"jobs": list(jobs)}
    autoscaler = _make_autoscaler(pending_box, max_pods=2)

    live_pods: List[Dict[str, Any]] = []
    spawn_calls: List[str] = []

    monkeypatch.setattr("approach2_engine.autoscaler._list_live_pods", lambda _k: list(live_pods))

    def _fake_spawn(_cfg, gpu_id: str, run_id: str, _bs=None) -> Dict[str, Any]:
        spawn_calls.append(gpu_id)
        pod = {
            "id": f"pod-48-{len(spawn_calls)}",
            "name": f"a2-worker-as-{run_id}",
            "costPerHr": 0.59,
            "machine": {"gpuDisplayName": gpu_id},
            "desiredStatus": "RUNNING",
        }
        live_pods.append(pod)
        return pod

    monkeypatch.setattr("approach2_engine.autoscaler._spawn_runpod_worker", _fake_spawn)

    s1 = autoscaler.reconcile_once_sync(now=t0 + 15.0)
    assert s1["action"] == "spawned:pod-48-1"
    assert s1["spawned_gpu"] == GPU_A40
    assert s1["pending"] == 49
    assert s1["pending_bursts"] == 1
    assert s1["target_pods"] == 1
    assert s1["pods"] == 1

    # Repeated ticks past scale-out throttle while all 49 jobs are queued -> STILL 1 pod!
    for delta in (60.0, 120.0, 240.0):
        st = autoscaler.reconcile_once_sync(now=t0 + delta)
        assert st["action"] == "noop"
        assert st["pending_bursts"] == 1
        assert st["target_pods"] == 1
        assert st["pods"] == 1
        assert len(spawn_calls) == 1
