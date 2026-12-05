"""Scale-to-Zero RunPod Worker Autoscaler for the Approach 2 Engine Server.

Polls `approach2_jobs` every 15s (or immediately when nudged by a new job POST).
- Spawns a RunPod SECURE pod when `status='pending' AND stage='queued'` jobs exist
  and no compatible worker pod is running:
    * `NVIDIA L40` (48GB, ~$0.82/hr) for `outfit_render` (INT8 proven)
    * `NVIDIA GeForce RTX 4090` (24GB) for `avatar`, `garment_digitize`, `measure`, or `track2_*`
- Caps concurrent managed pods at `max_pods` (default 2).
- Adopts orphan `a2-worker-as-*` pods on startup so engine restarts never strand billing pods.
- Terminates managed pods once all jobs complete and global queue stays empty >= 3 min (180s).
- Degrades gracefully (logs `autoscaler disabled: no RUNPOD_API_KEY`) if secret is absent.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import EngineConfig
from .storage import Approach2Repository

logger = logging.getLogger("approach2.autoscaler")

GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
MANAGED_POD_PREFIX = "a2-worker-as-"
GPU_L40 = "NVIDIA L40"
GPU_4090 = "NVIDIA GeForce RTX 4090"

# Verified diffusers 0.43 + transformers 5.x + hub 1.x worker env spec (v34b)
WORKER_STACK_ENV: Dict[str, str] = {
    "APPROACH2_DIFFUSERS_SPEC": ">=0.43.0",
    "APPROACH2_TRANSFORMERS_SPEC": ">=5.0,<6",
    "APPROACH2_HUB_SPEC": ">=1.0",
    "APPROACH2_DEP_PIN_RELAX": "accelerate>=1.2.0 peft>=0.14.0",
    "USE_HUB_KERNELS": "0",
    "HF_HUB_DISABLE_XET": "1",
    "HF_XET_HIGH_PERFORMANCE": "0",
    "APPROACH2_QWEN_CFG": "1.0",
    "APPROACH2_PEAK_VRAM_GB": "21.5",
    "APPROACH2_TOTAL_VRAM_GB": "24.0",
    "APPROACH2_QWEN_PRECISION": "nf4",
}


@dataclass
class ManagedPod:
    pod_id: str
    name: str
    gpu_id: str
    spawned_at: float
    cost_per_hr: Optional[float] = None
    adopted: bool = False


def _find_bootstrap_path() -> Path:
    candidates = [
        Path(__file__).resolve().parent.parent / "runpod" / "bootstrap.sh",
        Path("/app/runpod/bootstrap.sh"),
        Path("runpod/bootstrap.sh"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"runpod/bootstrap.sh not found in {candidates}")


def _runpod_gql(api_key: str, query: str, variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    body: Dict[str, Any] = {"query": query}
    if variables is not None:
        body["variables"] = variables
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "ai-wardrobe-engine-autoscaler/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        data = json.load(r)
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {json.dumps(data['errors'])}")
    return data


def _list_live_pods(api_key: str) -> List[Dict[str, Any]]:
    q = "{ myself { id clientBalance pods { id name desiredStatus costPerHr machine { gpuDisplayName } runtime { uptimeInSeconds } } } }"
    myself = _runpod_gql(api_key, q)["data"]["myself"]
    return list(myself.get("pods") or [])


def _spawn_runpod_worker(
    cfg: EngineConfig,
    gpu_id: str,
    run_id: str,
    bootstrap_b64: str,
) -> Dict[str, Any]:
    """Exact podFindAndDeployOnDemand SECURE mutation shape from runpod/orchestrator.py."""
    mut = """
    mutation CreatePod($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        imageName
        costPerHr
        machine {
          podHostId
        }
      }
    }
    """
    env_vars = [
        {"key": "SUPABASE_URL", "value": cfg.supabase_url},
        {"key": "SUPABASE_SERVICE_ROLE_KEY", "value": cfg.supabase_service_key},
        {"key": "BUNDLE_URL", "value": cfg.worker_bundle_url},
        {"key": "RUNPOD_RUN_ID", "value": run_id},
        {"key": "BOOTSTRAP_B64", "value": bootstrap_b64},
        # J directive 2026-12-03: pod self-terminates on exit so billing stops
        # even if the engine machine is asleep (the autoscaler's blind spot).
        {"key": "RUNPOD_API_KEY", "value": cfg.runpod_api_key},
    ]
    for k, v in WORKER_STACK_ENV.items():
        env_vars.append({"key": k, "value": v})

    pod_input = {
        "cloudType": "SECURE",
        "gpuCount": 1,
        "volumeInGb": 120,
        "containerDiskInGb": 40,
        # J 2026-12-04: attach the persistent weights-cache network volume so every
        # spawned pod skips the 2.5GB model re-download (6-33min cold-boot penalty).
        # Volume is pinned to EU-RO-1; if the pod's GPU pool is elsewhere, RunPod
        # ignores the mount rather than failing the spawn (bootstrap re-prefetches
        # into local /workspace as today's fallback).
        "networkVolumeId": cfg.network_volume_id,
        "minVcpuCount": 4,
        "minMemoryInGb": 24,
        "gpuTypeId": gpu_id,
        "name": f"{MANAGED_POD_PREFIX}{run_id}",
        "imageName": DEFAULT_IMAGE,
        "dockerArgs": 'bash -c "printenv BOOTSTRAP_B64 | base64 -d > /tmp/bootstrap.sh && bash /tmp/bootstrap.sh"',
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "startJupyter": False,
        "startSsh": False,
        "supportPublicIp": True,
        "env": env_vars,
    }
    resp = _runpod_gql(cfg.runpod_api_key, mut, {"input": pod_input})
    return resp["data"]["podFindAndDeployOnDemand"]


def _terminate_runpod_worker(api_key: str, pod_id: str) -> None:
    mut = """
    mutation TerminatePod($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    _runpod_gql(api_key, mut, {"input": {"podId": pod_id}})


def choose_gpu_for_pending(pending_jobs: List[Dict[str, Any]]) -> str:
    """Pick L40 (48GB, $0.82/hr) for Track 1 INT8 outfit renders; RTX 4090 for perception/garment/track2."""
    for j in pending_jobs:
        jt = str(j.get("job_type") or "")
        eng = str(j.get("engine") or "")
        if jt == "outfit_render" and not eng.startswith("track2_"):
            return GPU_L40
    return GPU_4090


class RunPodAutoscaler:
    """Background scale-to-zero RunPod worker pool controller."""

    def __init__(self, cfg: EngineConfig, store: Approach2Repository) -> None:
        self.cfg = cfg
        self.store = store
        self.enabled: bool = bool(cfg.runpod_api_key and store.use_supabase)
        self._managed_pods: Dict[str, ManagedPod] = {}
        self._queue_empty_since: Optional[float] = None
        self._last_spawn_ts: float = 0.0
        self._last_tick_ts: Optional[float] = None
        self._last_error: Optional[str] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._nudge_event = asyncio.Event()
        self._bootstrap_b64: Optional[str] = None
        self._events: List[str] = []

    def _log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] [autoscaler] {msg}"
        print(line, flush=True)
        logger.info(msg)
        self._events.append(line)
        if len(self._events) > 40:
            self._events = self._events[-40:]

    def _get_bootstrap_b64(self) -> str:
        if self._bootstrap_b64 is None:
            path = _find_bootstrap_path()
            self._bootstrap_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return self._bootstrap_b64

    def adopt_orphans_sync(self) -> int:
        """Query live RunPod pods on startup and adopt any existing `a2-worker-as-*` pods."""
        if not self.enabled:
            return 0
        try:
            live = _list_live_pods(self.cfg.runpod_api_key)
            adopted = 0
            for p in live:
                pid = str(p.get("id") or "")
                name = str(p.get("name") or "")
                status = str(p.get("desiredStatus") or "")
                if pid and name.startswith(MANAGED_POD_PREFIX) and status != "TERMINATED":
                    gpu_name = str(((p.get("machine") or {}).get("gpuDisplayName")) or GPU_4090)
                    self._managed_pods[pid] = ManagedPod(
                        pod_id=pid,
                        name=name,
                        gpu_id=gpu_name,
                        spawned_at=time.time(),
                        cost_per_hr=p.get("costPerHr"),
                        adopted=True,
                    )
                    adopted += 1
                    self._log(f"adopted orphan pod id={pid} name={name} gpu={gpu_name}")
            return adopted
        except Exception as exc:
            self._last_error = f"adopt_orphans: {exc}"
            self._log(f"WARN adopt_orphans failed: {exc}")
            return 0

    def request_prewarm(self, gpu_id: Optional[str] = None) -> Dict[str, Any]:
        """Keep-alive/prewarm: guarantee >=1 warm worker (spawn ONLY if none live).

        J 2026-12-04 keep-alive contract: the app pings on launch/focus. If a
        worker pod is already live (checked against REAL RunPod state, not just
        in-memory — safe across engine restarts), the request is a no-op. If
        none live, one spawns. Unused pods die via the normal idle countdown,
        so an abandoned keep-alive costs <= ~$0.05.
        """
        if not self.enabled:
            return {"ok": False, "reason": "autoscaler disabled"}
        now = time.time()

        # Keep-alive: honor ACTUAL live pods. Reconcile tracked state first so
        # a restarted engine re-adopts its pods instead of double-spawning.
        adopted = self.adopt_orphans_sync()
        if self._managed_pods:
            return {
                "ok": True,
                "result": "keepalive_noop",
                "pods": len(self._managed_pods),
                **({"adopted": adopted} if adopted else {}),
            }

        if len(self._managed_pods) >= self.cfg.autoscaler_max_pods:
            return {"ok": True, "result": "pods_at_max", "pods": len(self._managed_pods)}
        if (now - self._last_spawn_ts) < 30:
            return {"ok": True, "result": "spawn_throttled"}
        gpu = gpu_id or GPU_4090  # FASHN + perception fit 24GB; fastest boot profile
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_pw"
        b64 = self._get_bootstrap_b64()
        try:
            spawned = _spawn_runpod_worker(self.cfg, gpu, run_id, b64)
        except Exception as exc:
            self._last_error = f"prewarm spawn: {exc}"
            self._log(f"ERROR prewarm spawn failed: {exc}")
            return {"ok": False, "error": str(exc)}
        if spawned and spawned.get("id"):
            pid = str(spawned["id"])
            self._managed_pods[pid] = ManagedPod(
                pod_id=pid,
                name=str(spawned.get("name") or f"{MANAGED_POD_PREFIX}{run_id}"),
                gpu_id=gpu,
                spawned_at=now,
                cost_per_hr=spawned.get("costPerHr"),
            )
            self._last_spawn_ts = now
            self._log(f"PREWARMED pod id={pid} gpu='{gpu}' (onboarding preboot)")
            return {"ok": True, "pod_id": pid, "gpu": gpu}
        return {"ok": False, "error": "spawn returned no pod id"}

    def reconcile_once_sync(self) -> Dict[str, Any]:
        """Single reconciliation tick: sync live pods -> scale up if pending -> scale to zero after idle."""
        now = time.time()
        self._last_tick_ts = now
        summary: Dict[str, Any] = {"action": "noop", "pending": 0, "active": 0, "pods": len(self._managed_pods)}

        if not self.enabled:
            return summary

        try:
            # 1. Reconcile live pods with RunPod API (adopt any unmanaged a2-worker-as-* & drop dead pods)
            live = _list_live_pods(self.cfg.runpod_api_key)
            live_by_id: Dict[str, Dict[str, Any]] = {}
            for p in live:
                pid = str(p.get("id") or "")
                status = str(p.get("desiredStatus") or "")
                if pid and status != "TERMINATED":
                    live_by_id[pid] = p
                    name = str(p.get("name") or "")
                    if name.startswith(MANAGED_POD_PREFIX) and pid not in self._managed_pods:
                        gpu_name = str(((p.get("machine") or {}).get("gpuDisplayName")) or GPU_4090)
                        self._managed_pods[pid] = ManagedPod(
                            pod_id=pid,
                            name=name,
                            gpu_id=gpu_name,
                            spawned_at=now,
                            cost_per_hr=p.get("costPerHr"),
                            adopted=True,
                        )
                        self._log(f"re-adopted pod id={pid} name={name}")

            for pid in list(self._managed_pods.keys()):
                if pid not in live_by_id:
                    self._log(f"pod {pid} no longer active on RunPod; removing from pool")
                    self._managed_pods.pop(pid, None)

            # 2. Inspect Supabase job queue
            pending = self.store.list_pending_queued_jobs()
            active = self.store.list_active_jobs()
            summary["pending"] = len(pending)
            summary["active"] = len(active)
            summary["pods"] = len(self._managed_pods)

            # 3. Scale UP if pending queued jobs exist
            if pending:
                self._queue_empty_since = None
                desired_gpu = choose_gpu_for_pending(pending)
                has_l40 = any("L40" in mp.gpu_id for mp in self._managed_pods.values())
                need_spawn = False
                if len(self._managed_pods) == 0:
                    need_spawn = True
                elif len(self._managed_pods) < self.cfg.autoscaler_max_pods:
                    # Spawn a 2nd pod only if L40 is needed for outfit_render while only 4090 is running,
                    # or if backlog >= 3 and last spawn was >= 90s ago
                    if desired_gpu == GPU_L40 and not has_l40 and (now - self._last_spawn_ts) >= 30:
                        need_spawn = True
                    elif len(pending) >= 3 and (now - self._last_spawn_ts) >= 90:
                        need_spawn = True

                if need_spawn and (now - self._last_spawn_ts) >= 20:
                    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    b64 = self._get_bootstrap_b64()
                    fallback_gpu = GPU_4090 if desired_gpu == GPU_L40 else GPU_L40
                    spawned_pod: Optional[Dict[str, Any]] = None
                    used_gpu = desired_gpu
                    try:
                        spawned_pod = _spawn_runpod_worker(self.cfg, desired_gpu, run_id, b64)
                    except Exception as exc:
                        self._log(f"WARN spawn on {desired_gpu} failed ({exc}); retrying on {fallback_gpu}")
                        used_gpu = fallback_gpu
                        spawned_pod = _spawn_runpod_worker(self.cfg, fallback_gpu, run_id, b64)

                    if spawned_pod and spawned_pod.get("id"):
                        pid = str(spawned_pod["id"])
                        self._managed_pods[pid] = ManagedPod(
                            pod_id=pid,
                            name=str(spawned_pod.get("name") or f"{MANAGED_POD_PREFIX}{run_id}"),
                            gpu_id=used_gpu,
                            spawned_at=now,
                            cost_per_hr=spawned_pod.get("costPerHr"),
                        )
                        self._last_spawn_ts = now
                        self._log(
                            f"SPAWNED pod id={pid} gpu='{used_gpu}' costPerHr=${spawned_pod.get('costPerHr')} "
                            f"pending_jobs={len(pending)} types={[j.get('job_type') for j in pending[:5]]}"
                        )
                        summary["action"] = f"spawned:{pid}"
                        summary["pods"] = len(self._managed_pods)
                return summary

            # 4. Scale TO ZERO when global queue (pending + running) is empty >= idle_terminate_sec
            if len(active) > 0:
                self._queue_empty_since = None
                return summary

            if not self._managed_pods:
                self._queue_empty_since = None
                return summary

            # Prewarm grace: a recently prewarmed pod (no jobs yet) gets extra
            # runway so its ~4-6min bootstrap isn't cut short by the idle
            # terminator. Once the grace expires with no work, it's reaped too.
            prewarm_grace_active = any(
                (now - mp.spawned_at) < self.cfg.autoscaler_prewarm_grace_sec
                and not mp.adopted
                for mp in self._managed_pods.values()
            )
            effective_idle_limit = (
                self.cfg.autoscaler_prewarm_grace_sec
                if prewarm_grace_active
                else self.cfg.autoscaler_idle_terminate_sec
            )

            if self._queue_empty_since is None:
                self._queue_empty_since = now
                self._log(
                    f"queue empty with {len(self._managed_pods)} pod(s) active; "
                    f"idle countdown started ({effective_idle_limit}"
                    f"{'+prewarm_grace' if prewarm_grace_active else ''}s)"
                )
                return summary

            idle_sec = now - self._queue_empty_since
            if idle_sec >= effective_idle_limit:
                terminated_ids: List[str] = []
                for pid in list(self._managed_pods.keys()):
                    try:
                        _terminate_runpod_worker(self.cfg.runpod_api_key, pid)
                        self._managed_pods.pop(pid, None)
                        terminated_ids.append(pid)
                        self._log(f"TERMINATED idle pod id={pid} (queue empty {idle_sec:.0f}s >= {effective_idle_limit}s)")
                    except Exception as term_exc:
                        self._log(f"WARN podTerminate({pid}) failed: {term_exc}")
                self._queue_empty_since = None
                summary["action"] = f"terminated:{','.join(terminated_ids)}"
                summary["pods"] = len(self._managed_pods)
            return summary

        except Exception as exc:
            self._last_error = str(exc)
            self._log(f"ERROR reconcile tick failed: {exc}")
            summary["error"] = str(exc)
            return summary

    def nudge(self) -> None:
        """Wake the background loop immediately after a new job is enqueued."""
        if self.enabled:
            self._nudge_event.set()

    async def _run_loop(self) -> None:
        await asyncio.to_thread(self.adopt_orphans_sync)
        while not self._stop_event.is_set():
            await asyncio.to_thread(self.reconcile_once_sync)
            self._nudge_event.clear()
            try:
                await asyncio.wait_for(
                    self._nudge_event.wait(),
                    timeout=float(self.cfg.autoscaler_poll_sec),
                )
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if not self.cfg.runpod_api_key:
            self._log("autoscaler disabled: no RUNPOD_API_KEY")
            return
        if not self.store.use_supabase:
            self._log("autoscaler disabled: supabase not connected")
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._log(
            f"starting scale-to-zero autoscaler (poll={self.cfg.autoscaler_poll_sec}s, "
            f"idle_terminate={self.cfg.autoscaler_idle_terminate_sec}s, max_pods={self.cfg.autoscaler_max_pods})"
        )
        self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        self._nudge_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def status_snapshot(self) -> Dict[str, Any]:
        idle_sec = round(time.time() - self._queue_empty_since, 1) if self._queue_empty_since else 0.0
        return {
            "enabled": self.enabled,
            "max_pods": self.cfg.autoscaler_max_pods,
            "poll_sec": self.cfg.autoscaler_poll_sec,
            "idle_terminate_sec": self.cfg.autoscaler_idle_terminate_sec,
            "queue_empty_sec": idle_sec,
            "managed_pods": [
                {
                    "id": mp.pod_id,
                    "name": mp.name,
                    "gpu": mp.gpu_id,
                    "cost_per_hr": mp.cost_per_hr,
                    "adopted": mp.adopted,
                }
                for mp in self._managed_pods.values()
            ],
            "last_error": self._last_error,
            "recent_events": self._events[-8:],
        }
