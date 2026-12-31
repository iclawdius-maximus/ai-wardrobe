"""Scale-to-Zero RunPod Worker Autoscaler for the Approach 2 Engine Server.

Polls `approach2_jobs` every 15s (or immediately when nudged by a new job POST).
- Spawns a RunPod SECURE pod when `status='pending' AND stage='queued'` jobs exist
  and no compatible worker pod is running:
    * `NVIDIA L40` (48GB, $0.82/hr) for Track-1 INT8 `outfit_render` and garment pose jobs
      (`avatar_pose`, `garment_pose_render`) — cheaper than 4090 ($0.82/hr < $0.89/hr)
      AND mosaic-free (48GB fits INT8 + BF16 skip-modules without OOM fallback).
    * Pose availability ladder: `NVIDIA L40` ($0.82/hr, INT8 + skip-modules, arcface 0.77-0.85)
      -> `NVIDIA A100 80GB PCIe` ($1.19/hr, full BF16 H3 oracle, arcface ~0.99)
      -> wait (`waiting_l40`, never falling back to mosaic-prone 24GB 4090).
      When a GPU tier fails with `SUPPLY_CONSTRAINT`, it enters an in-memory cooldown
      (default 10 min) so subsequent ticks skip known-dry tiers while still probing the
      other tier. Emits telemetry logs when pose jobs wait past the threshold (default 5 min).
    * `NVIDIA GeForce RTX 4090` (24GB, $0.89/hr) for `avatar`, `garment_digitize`,
      `measure`, `vlm_audit`, or `track2_*`
- Caps concurrent managed pods at `max_pods` (default 2).
- Adopts orphan `a2-worker-as-*` pods on startup so engine restarts never strand billing pods.
- J 2026-12-07 HARD FUSE: terminates ALL managed pods in the same reconcile tick
  once the global queue is empty and no fresh foreground keep-alive heartbeat
  remains (<=120s). Freshness IS the kill deadline — no idle countdown, no
  prewarm grace, no stacked timers.
- Degrades gracefully (logs `autoscaler disabled: no RUNPOD_API_KEY`) if secret is absent.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from .config import EngineConfig
from .storage import (
    STALE_BURST_EXPIRED_ERROR,
    Approach2Repository,
    subject_id_from_avatar_id,
)

logger = logging.getLogger("approach2.autoscaler")

GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
MANAGED_POD_PREFIX = "a2-worker-as-"
GPU_L40 = "NVIDIA L40"
GPU_A100_80 = "NVIDIA A100 80GB PCIe"
GPU_4090 = "NVIDIA GeForce RTX 4090"
GPU_A40 = "NVIDIA A40"
GPU_L4 = "NVIDIA L4"
GPU_3090 = "NVIDIA GeForce RTX 3090"
GPU_A6000 = "NVIDIA RTX A6000"
GPU_PRO_4500 = "NVIDIA RTX PRO 4500"
# J directive 2026-12-26 22:16: ONLY these GPU families may ever be spawned
# or kept, and NO pod may cost more than $1.00/hr. A100-80 (billed $2.09/hr
# on the real account) is therefore BANNED despite being in the old ladder.
GPU_WHITELIST_LABELS: frozenset[str] = frozenset(
    {"L40", "A40", "L4", "RTX-4090", "RTX-3090", "RTX-PRO-4500", "RTX-A6000"}
)
MAX_POD_COST_USD_HR: float = 1.0
# Ordered mosaic-free 48GB GPU availability ladder for pose/head jobs:
# Tier 1: A40 48GB ($0.59/hr), Tier 2: L40 48GB ($0.82/hr), Tier 3: RTX A6000 48GB ($0.69/hr)
# — all whitelisted, all 48GB class, all under $1.00/hr cap; A100-80 ($2.09/hr) stays BANNED.
POSE_GPU_LADDER: tuple[str, ...] = (GPU_A40, GPU_L40, GPU_A6000)
POSE_L40_JOB_TYPES = frozenset({"avatar_pose", "garment_pose_render"})
# Hair v1.2 (2026-12-25, v104): `head_render` runs the same Track-1 Qwen edit
# at headshot scale. On the 24GB RTX 4090 the mosaic-free int8 config OOMs at
# the 1024x768 plate render (runpod-logs 20261226_034753: "OOM during load
# (peak=20.61GB)"). Route head_render to the same mosaic-free L40 ladder —
# L40 (48GB, $0.82/hr) is CHEAPER than the 4090 ($0.89/hr), so this is a
# quality AND cost win. Segmentation stays on the 4090 (CPU-light perception).
HAIR_L40_JOB_TYPES = frozenset({"head_render"})
WATCH_L40_JOB_TYPES = frozenset({"watch_render"})
MOSAIC_FREE_L40_JOB_TYPES = POSE_L40_JOB_TYPES | HAIR_L40_JOB_TYPES | WATCH_L40_JOB_TYPES
GPU_SUPPLY_COOLDOWN_SEC: float = 600.0
POSE_WAIT_TELEMETRY_SEC: float = 300.0
# Bootstrap grace window on the heartbeat hard fuse (2026-12-27 cold-start fix):
# RunPod worker pods take ~4-6 min to pull weights and load models before they
# can claim a job. Heartbeat staleness alone must not kill a pod inside this
# grace window; stale AND past grace -> kill.
BOOTSTRAP_GRACE_SEC: float = 480.0
# J directive 2026-12-27 (one-instance invariant): consecutive pending jobs for
# the same user/subject created within this window belong to ONE enqueue burst
# (e.g. a single tap of "Generate my previews" enqueuing 1-2 segmentation +
# 6 head_render jobs) and must never fan out beyond 1 pod.
DEFAULT_BURST_WINDOW_SEC: float = 60.0
# J directive 2026-12-27 16:31 EST (stale-burst respawn-loop fix): default
# stale-pending job expiry window (2 hours with zero DB progress).
DEFAULT_STALE_JOB_EXPIRY_SEC: float = 7200.0
DEFAULT_PIPELINE_STALL_KILL_SEC: float = 900.0


def gpu_label_for_type(gpu_id: str) -> str:
    """Return canonical short GPU_LABEL passed to worker pods via env."""
    g = str(gpu_id or "").strip().upper()
    if "A100" in g and "40GB" not in g and "40G" not in g:
        return "A100-80"
    if "L40" in g:
        return "L40"
    if "4090" in g:
        return "RTX-4090"
    if "A40" in g:
        return "A40"
    if "3090" in g:
        return "RTX-3090"
    if "A6000" in g:
        return "RTX-A6000"
    if "4500" in g:
        return "RTX-PRO-4500"
    if "L4" in g:
        return "L4"
    return str(gpu_id or "").strip() or "UNKNOWN"


def _render_gpu_compliant(gpu_id: str, cost_per_hr: object = None) -> bool:
    """J directive 2026-12-26 22:16: ONLY whitelisted families, NEVER > $1.00/hr."""
    if gpu_label_for_type(gpu_id) not in GPU_WHITELIST_LABELS:
        return False
    try:
        if cost_per_hr is not None and float(cost_per_hr) > MAX_POD_COST_USD_HR:
            return False
    except (TypeError, ValueError):
        return False
    return True


def _is_pose_capable_gpu(gpu_id: str) -> bool:
    """Return True when `gpu_id` (or RunPod display name) can run mosaic-free pose jobs."""
    return gpu_label_for_type(gpu_id) in ("L40", "A40", "RTX-A6000")


def _is_supply_constraint_error(exc: Exception) -> bool:
    """Return True when a RunPod spawn error indicates GPU supply exhaustion."""
    msg = str(exc or "").upper()
    return any(
        tok in msg
        for tok in (
            "SUPPLY_CONSTRAINT",
            "NO LONGER ANY INSTANCES",
            "OUT OF STOCK",
            "NO AVAILABLE",
            "NO CAPACITY",
            "SUPPLY",
            "UNAVAILABLE",
            "INSUFFICIENT",
        )
    )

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
    prewarm_released: bool = False


_BOOTSTRAP_PATH_CACHE: Optional[Path] = None
_BOOTSTRAP_BUNDLE_URL_RE = re.compile(
    r'BUNDLE_URL="\$\{BUNDLE_URL:-([^}]+)\}"'
)


def _find_bootstrap_path() -> Path:
    """Locate runpod/bootstrap.sh and cache the resolved PATH (never its CONTENT)."""
    global _BOOTSTRAP_PATH_CACHE
    if _BOOTSTRAP_PATH_CACHE is not None and _BOOTSTRAP_PATH_CACHE.is_file():
        return _BOOTSTRAP_PATH_CACHE
    candidates = [
        Path(__file__).resolve().parent.parent / "runpod" / "bootstrap.sh",
        Path("/app/runpod/bootstrap.sh"),
        Path("runpod/bootstrap.sh"),
    ]
    for p in candidates:
        if p.is_file():
            _BOOTSTRAP_PATH_CACHE = p
            return p
    raise FileNotFoundError(f"runpod/bootstrap.sh not found in {candidates}")


def _extract_bootstrap_bundle_url(bootstrap_text: str) -> Optional[str]:
    """Extract the default BUNDLE_URL declared in runpod/bootstrap.sh text."""
    m = _BOOTSTRAP_BUNDLE_URL_RE.search(bootstrap_text)
    if not m:
        return None
    val = m.group(1).strip()
    return val or None


def _read_bootstrap_fresh(
    bootstrap_path: Optional[Union[Path, str]] = None,
) -> tuple[Path, str, str]:
    """Re-read runpod/bootstrap.sh from disk on every call (never memoize bytes).

    Only the resolved file PATH may be cached; file content is always read fresh
    from disk so a deploy updating runpod/bootstrap.sh cannot be shadowed by
    long-lived process memory (Bug #9 / v97 fix).
    """
    resolved: Optional[Path] = None
    if isinstance(bootstrap_path, Path) and bootstrap_path.is_file():
        resolved = bootstrap_path
    elif isinstance(bootstrap_path, str) and bootstrap_path.strip():
        candidate = Path(bootstrap_path)
        if candidate.is_file():
            resolved = candidate
    if resolved is None:
        resolved = _find_bootstrap_path()
    raw_bytes = resolved.read_bytes()
    text = raw_bytes.decode("utf-8", errors="replace")
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return resolved, text, b64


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
    bootstrap_path: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Exact podFindAndDeployOnDemand SECURE mutation shape from runpod/orchestrator.py.

    Bug #9 (v97) anti-staleness guarantees:
      1. Always re-reads runpod/bootstrap.sh fresh from disk on every spawn
         (caches only the file PATH, never the script content).
      2. Re-reads `os.environ.get("BUNDLE_URL")` at spawn time (falling back to
         `cfg.worker_bundle_url` from constructor) and logs both values.
      3. Logs the default bundle URL extracted from the freshly read bootstrap
         text on every spawn, and logs a CRITICAL error if the engine bundle URL
         does not appear in that bootstrap text.
    """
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
    # Re-read BUNDLE_URL from env at spawn time (constructor cfg as fallback)
    env_bundle_url = os.environ.get("BUNDLE_URL")
    env_bundle_url_clean = env_bundle_url.strip() if env_bundle_url is not None else ""
    cfg_bundle_url = str(cfg.worker_bundle_url or "").strip()
    effective_bundle_url = env_bundle_url_clean or cfg_bundle_url
    url_log = (
        f"[autoscaler] spawn BUNDLE_URL run_id={run_id} "
        f"env_BUNDLE_URL={env_bundle_url!r} "
        f"cfg_worker_bundle_url={cfg_bundle_url!r} "
        f"effective={effective_bundle_url!r}"
    )
    print(url_log, flush=True)
    logger.info(url_log)

    # Always re-read runpod/bootstrap.sh from disk (never serve memoized bytes)
    bs_path, bootstrap_text, bootstrap_b64 = _read_bootstrap_fresh(bootstrap_path)
    bootstrap_default_url = _extract_bootstrap_bundle_url(bootstrap_text)
    bs_log = (
        f"[autoscaler] spawn bootstrap read fresh path={bs_path} run_id={run_id} "
        f"bytes={len(bootstrap_text.encode('utf-8'))} "
        f"bootstrap_default_url={bootstrap_default_url!r}"
    )
    print(bs_log, flush=True)
    logger.info(bs_log)

    if effective_bundle_url and effective_bundle_url not in bootstrap_text:
        crit_msg = (
            f"CRITICAL BUNDLE_URL MISMATCH on spawn run_id={run_id}: "
            f"engine_url={effective_bundle_url!r} does not appear in bootstrap text "
            f"(bootstrap_default={bootstrap_default_url!r}, path={bs_path})"
        )
        print(f"[autoscaler] {crit_msg}", flush=True)
        logger.critical(crit_msg)
    if cfg_bundle_url and cfg_bundle_url != effective_bundle_url and cfg_bundle_url not in bootstrap_text:
        crit_cfg_msg = (
            f"CRITICAL BUNDLE_URL MISMATCH on spawn run_id={run_id}: "
            f"cfg.worker_bundle_url={cfg_bundle_url!r} does not appear in bootstrap text "
            f"(bootstrap_default={bootstrap_default_url!r}, path={bs_path})"
        )
        print(f"[autoscaler] {crit_cfg_msg}", flush=True)
        logger.critical(crit_cfg_msg)

    env_vars = [
        {"key": "SUPABASE_URL", "value": cfg.supabase_url},
        {"key": "SUPABASE_SERVICE_ROLE_KEY", "value": cfg.supabase_service_key},
        {"key": "BUNDLE_URL", "value": effective_bundle_url},
        {"key": "RUNPOD_RUN_ID", "value": run_id},
        {"key": "BOOTSTRAP_B64", "value": bootstrap_b64},
        # J directive 2026-12-03: pod self-terminates on exit so billing stops
        # even if the engine machine is asleep (the autoscaler's blind spot).
        {"key": "RUNPOD_API_KEY", "value": cfg.runpod_api_key},
        *(
            [{"key": "APPROACH2_ENGINE_URL", "value": cfg.engine_public_url}]
            if getattr(cfg, "engine_public_url", "")
            else []
        ),
        # Private Cloudflare R2 object-storage credentials for worker reads/writes
        *(
            [
                {"key": "R2_ACCOUNT_ID", "value": cfg.r2_account_id},
                {"key": "R2_ACCESS_KEY_ID", "value": cfg.r2_access_key_id},
                {"key": "R2_SECRET_ACCESS_KEY", "value": cfg.r2_secret_access_key},
                {"key": "R2_BUCKET", "value": getattr(cfg, "r2_bucket", "ai-wardrobe") or "ai-wardrobe"},
            ]
            if getattr(cfg, "r2_account_id", "")
            and getattr(cfg, "r2_access_key_id", "")
            and getattr(cfg, "r2_secret_access_key", "")
            else []
        ),
    ]
    gpu_label = gpu_label_for_type(gpu_id)
    stack_env = dict(WORKER_STACK_ENV)
    if gpu_label == "A100-80":
        stack_env["APPROACH2_TOTAL_VRAM_GB"] = "80.0"
        stack_env["APPROACH2_PEAK_VRAM_GB"] = "75.0"
    elif gpu_label in ("A40", "L40", "RTX-A6000"):
        stack_env["APPROACH2_TOTAL_VRAM_GB"] = "48.0"
        stack_env["APPROACH2_PEAK_VRAM_GB"] = "45.0"
    env_vars.append({"key": "GPU_LABEL", "value": gpu_label})
    for k, v in stack_env.items():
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
    try:
        resp = _runpod_gql(cfg.runpod_api_key, mut, {"input": pod_input})
    except Exception as exc:
        if cfg.network_volume_id and _is_supply_constraint_error(exc):
            # EU-RO-1 network volume pins RunPod placement to a single DC; when
            # that DC has 0 instances of a whitelisted 48GB GPU (A40/L40), retry
            # global SECURE cloud without networkVolumeId (local 120GB /workspace).
            fallback_input = {k: v for k, v in pod_input.items() if k != "networkVolumeId"}
            logger.warning(
                "spawn on %s with networkVolumeId=%s hit SUPPLY_CONSTRAINT; "
                "retrying global SECURE cloud without network volume",
                gpu_id,
                cfg.network_volume_id,
            )
            resp = _runpod_gql(cfg.runpod_api_key, mut, {"input": fallback_input})
        else:
            raise
    return resp["data"]["podFindAndDeployOnDemand"]


def _terminate_runpod_worker(api_key: str, pod_id: str) -> None:
    mut = """
    mutation TerminatePod($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    _runpod_gql(api_key, mut, {"input": {"podId": pod_id}})


def choose_gpu_for_pending(pending_jobs: List[Dict[str, Any]]) -> str:
    """Pick A40/L40 (48GB class) for Track 1 INT8 outfit renders and pose
    jobs (`avatar_pose`, `garment_pose_render`, `avatar_plate_segmentation`,
    `head_render`). J directive 2026-12-27 11:57: A40 and L40 are the
    PREFERRED families (48GB, well under the $1.00/hr cap); RTX 4090 (24GB,
    $0.89/hr) remains a fallback only. A40 matches L40's 48GB VRAM envelope.
    """
    for j in pending_jobs:
        jt = str(j.get("job_type") or "")
        eng = str(j.get("engine") or "")
        if jt in MOSAIC_FREE_L40_JOB_TYPES:
            return GPU_A40
        if jt == "outfit_render" and not eng.startswith("track2_"):
            return GPU_A40
    return GPU_4090


def _job_burst_subject_key(job: Dict[str, Any]) -> str:
    """Resolve the owning user/subject identity for grouping pending jobs into bursts.

    Priority:
      1. `payload.user_ref` (canonical key on hair segmentation + head_render rows)
      2. `payload.subject_id` (canonical key on avatar/garment/pose rows)
      3. `payload.avatar_id` normalized via `subject_id_from_avatar_id` (or stripped `av_`)
      4. `outfit_id` / `payload.outfit_id`
      5. `"__anonymous__"` fallback when no owner fields are present
    """
    payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
    user_ref = str(payload.get("user_ref") or "").strip()
    if user_ref:
        return user_ref
    subject_id = str(payload.get("subject_id") or "").strip()
    if subject_id:
        return subject_id
    avatar_id = str(payload.get("avatar_id") or "").strip()
    if avatar_id:
        if avatar_id.startswith("av_") and len(avatar_id) > 3:
            tail = avatar_id[3:]
            # Strip trailing canonical avatar mode suffix (e.g. `_mode3a`, `_mode3b`)
            # without stripping the UUID from `av_auth_<uid>`.
            parts = tail.rsplit("_", 1)
            if len(parts) == 2 and parts[1].lower().startswith("mode"):
                return parts[0]
            return tail
        parsed = subject_id_from_avatar_id(avatar_id)
        if parsed:
            return parsed
        return avatar_id
    outfit_id = str(job.get("outfit_id") or payload.get("outfit_id") or "").strip()
    if outfit_id:
        return f"outfit:{outfit_id}"
    return "__anonymous__"


_POD_NAME_TS_RE = re.compile(r"a2-worker-as-(\d{8}_\d{6})")


def _parse_pod_name_timestamp(pod_name: str) -> Optional[float]:
    """Extract UTC epoch creation time from a managed pod name (`a2-worker-as-YYYYMMDD_HHMMSS*`)."""
    m = _POD_NAME_TS_RE.search(str(pod_name or ""))
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return None


def _parse_job_timestamp(raw: Any) -> Optional[float]:
    """Parse an ISO-8601 timestamp or numeric epoch into float seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _job_progress_timestamp(job: Dict[str, Any]) -> Optional[float]:
    """Return latest DB progress timestamp (`updated_at`, else `created_at`) for a job row."""
    for key in ("updated_at", "created_at"):
        val = _parse_job_timestamp(job.get(key))
        if val is not None:
            return val
    return None


def compute_pipeline_staleness_sec(
    pending_jobs: List[Dict[str, Any]],
    active_jobs: Optional[List[Dict[str, Any]]] = None,
    *,
    now: float,
    managed_pods: Optional[List[ManagedPod]] = None,
    recent_progress_ts: Optional[float] = None,
) -> Optional[float]:
    """Single source of truth for pipeline progress staleness (seconds since last progress).

    Shared by BOTH the pipeline-stall kill watchdog AND the pre-spawn freshness gate:
      - Computes the newest DB progress timestamp (`updated_at`, else `created_at`)
        across `pending_jobs` and `active_jobs`.
      - When `managed_pods` is provided (live-pod stall watchdog), also includes
        each pod's creation time (`spawned_at` or timestamp parsed from adopted
        pod name `a2-worker-as-YYYYMMDD_HHMMSS*`) so newly-spawned or peer-adopted
        pods receive their full stall window from boot.
      - When `recent_progress_ts` is provided (live-pod stall watchdog), also
        includes the newest real worker completion/failure/claim timestamp across
        `approach2_jobs` so a pod actively draining a multi-job batch (>15m since
        spawn) is never falsely stall-killed in the sub-second gap after one job
        completes (leaving `active_jobs`) and before the next pending job is claimed.
      - When `managed_pods` is omitted/`None` (pre-spawn freshness gate), measures
        pure DB job-row progress staleness — immune to prior pod spawn attempts,
        preventing the kill -> respawn -> kill loop on provably-dead bursts.
      - Returns `None` when no job rows carry a parseable timestamp.
    """
    stamps: List[float] = []
    for job in list(pending_jobs or []) + list(active_jobs or []):
        ts_val = _job_progress_timestamp(job)
        if ts_val is not None:
            stamps.append(ts_val)
    if not stamps:
        return None
    if recent_progress_ts is not None and float(recent_progress_ts) > 0.0:
        stamps.append(float(recent_progress_ts))
    if managed_pods:
        for mp in managed_pods:
            if not mp.adopted and mp.spawned_at:
                stamps.append(float(mp.spawned_at))
            else:
                name_ts = _parse_pod_name_timestamp(mp.name)
                if name_ts is not None:
                    stamps.append(name_ts)
    return max(0.0, float(now) - max(stamps))


def count_pending_work_bursts(
    pending_jobs: List[Dict[str, Any]],
    *,
    burst_window_sec: float = DEFAULT_BURST_WINDOW_SEC,
) -> int:
    """Count distinct pending work bursts (subjects / tap batches) for autoscaler sizing.

    J directive 2026-12-27 (one-instance invariant):
      - One tap of "Generate my previews" enqueues 7-8 same-subject jobs
        (1-2 `avatar_plate_segmentation` + 6 `head_render`) within seconds.
        Scaling to `len(pending)` mechanically spawned 2 pods for 1 tap.
      - Instead, group pending jobs by owning subject (`_job_burst_subject_key`).
        Within a subject:
          * Jobs carrying an explicit `batch_id` / `enqueue_batch_id` /
            `request_batch_id` count 1 burst per distinct batch ID.
          * Remaining jobs without an explicit batch ID are clustered by
            `created_at` proximity: consecutive jobs within `burst_window_sec`
            (default 60s) belong to the SAME burst and demand only 1 pod.
            A genuinely separate tap (> `burst_window_sec` later) or a second
            concurrent user counts as an additional burst and may scale up to
            `autoscaler_max_pods` (capped at 2 globally).
    """
    if not pending_jobs:
        return 0

    by_subject: Dict[str, List[Dict[str, Any]]] = {}
    for job in pending_jobs:
        key = _job_burst_subject_key(job)
        by_subject.setdefault(key, []).append(job)

    window = max(0.0, float(burst_window_sec))
    total_bursts = 0
    for jobs in by_subject.values():
        explicit_batches: set[str] = set()
        unbatched_ts: List[float] = []
        has_unbatched_without_ts = False

        for job in jobs:
            payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
            batch_id = str(
                payload.get("batch_id")
                or payload.get("enqueue_batch_id")
                or payload.get("request_batch_id")
                or ""
            ).strip()
            if batch_id:
                explicit_batches.add(batch_id)
                continue
            ts_val = _parse_job_timestamp(job.get("created_at"))
            if ts_val is not None:
                unbatched_ts.append(ts_val)
            else:
                has_unbatched_without_ts = True

        total_bursts += len(explicit_batches)
        if unbatched_ts:
            unbatched_ts.sort()
            clusters = 1
            prev = unbatched_ts[0]
            for cur in unbatched_ts[1:]:
                if (cur - prev) > window:
                    clusters += 1
                prev = cur
            total_bursts += clusters
        elif has_unbatched_without_ts and not explicit_batches:
            total_bursts += 1

    return max(1, total_bursts)


class RunPodAutoscaler:
    """Background scale-to-zero RunPod worker pool controller."""

    def __init__(
        self,
        cfg: EngineConfig,
        store: Approach2Repository,
        *,
        on_reconcile_subject: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.enabled: bool = bool(cfg.runpod_api_key and store.use_supabase)
        self._on_reconcile_subject = on_reconcile_subject
        self._managed_pods: Dict[str, ManagedPod] = {}
        self._heartbeats: Dict[str, float] = {}
        self._queue_empty_since: Optional[float] = None
        self._last_spawn_ts: float = 0.0
        # J directive 2026-12-24: last-pod linger — the final warm pod stays alive
        # 3 minutes after the most recent job activity, then terminates itself.
        self._last_job_activity_ts: float = 0.0
        self._last_tick_ts: Optional[float] = None
        self._last_error: Optional[str] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._nudge_event = asyncio.Event()
        # Cache only the resolved bootstrap file PATH, never its content (Bug #9 / v97)
        self._bootstrap_path: Optional[Path] = None
        self._events: List[str] = []
        # Cheap in-memory SUPPLY_CONSTRAINT backoff cache: gpuTypeId -> last_failure_ts
        self._gpu_supply_failures: Dict[str, float] = {}
        self._gpu_cooldown_sec: float = float(
            getattr(cfg, "autoscaler_gpu_cooldown_sec", GPU_SUPPLY_COOLDOWN_SEC)
        )
        # Telemetry tracking for pose jobs waiting past threshold
        self._pose_wait_since: Optional[float] = None
        self._last_pose_wait_telemetry_ts: Optional[float] = None
        self._pose_wait_telemetry_sec: float = float(
            getattr(cfg, "autoscaler_pose_wait_telemetry_sec", POSE_WAIT_TELEMETRY_SEC)
        )
        # J directive 2026-12-26: pods must never linger while doing nothing.
        # Tracks the first observed moment of "pending jobs exist but NOTHING
        # is running" — the blocked-idle fuse uses it (see reconcile).
        self._blocked_pending_since: Optional[float] = None
        # J directive 2026-12-27 (one-instance invariant): serialize pod
        # inspection/spawning between POST /v2/prewarm and background
        # reconcile_once_sync so concurrent threads can never both see 0 pods
        # and double-spawn 1 second apart (traced live 2026-12-27T16:52:17-19Z).
        self._reconcile_lock = threading.RLock()
        self._burst_window_sec: float = float(
            getattr(cfg, "autoscaler_burst_window_sec", DEFAULT_BURST_WINDOW_SEC)
        )
        # Unique owner token for the cross-process/cross-engine Postgres spawn lease
        self._instance_id: str = (
            f"{os.environ.get('FLY_APP_NAME') or 'local'}-"
            f"{os.environ.get('FLY_MACHINE_ID') or os.getpid()}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        self._spawn_lease_ttl_sec: float = float(
            getattr(cfg, "autoscaler_spawn_lease_ttl_sec", 25.0)
        )
        # Track pod IDs already logged as skipped by hard-fuse bootstrap grace (once per pod)
        self._bootstrap_grace_logged: set[str] = set()
        # De-dupe stale-burst spawn-refusal logs across 15s ticks for the same dead burst
        self._stale_spawn_refused_key: Optional[tuple[str, ...]] = None
        # D1 (2026-12-27): track latest prewarm spawn timestamp for release guard
        self._last_prewarm_spawn_ts: float = 0.0
        # D2 (2026-12-27): per-subject burst spawn-attempt mirror (merged with
        # shared Postgres `__autoscaler_spawn_lease__.measurements_cm.burst_attempts`)
        # so the pre-spawn freshness gate distinguishes never-served bursts from
        # bursts that WERE served by a pod and failed to claim.
        self._burst_attempts: Dict[str, Dict[str, Any]] = {}

    def _prewarm_release_guard_sec(self) -> float:
        val = getattr(self.cfg, "autoscaler_prewarm_release_guard_sec", 15)
        try:
            return max(0.0, float(val if val is not None else 15))
        except (TypeError, ValueError):
            return 15.0

    def _sync_burst_attempts(self) -> None:
        """Merge shared Postgres burst spawn-attempt history into local cache."""
        read_fn = getattr(self.store, "read_autoscaler_burst_attempts", None)
        if not callable(read_fn):
            return
        try:
            shared = read_fn()
        except Exception:
            return
        if not isinstance(shared, dict):
            return
        for key, entry in shared.items():
            if not isinstance(entry, dict):
                continue
            local = dict(self._burst_attempts.get(key) or {})
            for num_k in ("last_spawn_ts", "burst_newest_ts", "stalled_kill_ts"):
                if entry.get(num_k) is not None:
                    try:
                        val = float(entry[num_k])
                        if val > float(local.get(num_k, 0.0)):
                            local[num_k] = val
                            if num_k == "last_spawn_ts" and entry.get("pod_id"):
                                local["pod_id"] = str(entry["pod_id"])
                    except (TypeError, ValueError):
                        pass
            if "pod_id" not in local and entry.get("pod_id"):
                local["pod_id"] = str(entry["pod_id"])
            if local:
                self._burst_attempts[key] = local

    def _record_burst_attempt(
        self,
        subject_key: str,
        *,
        spawn_ts: Optional[float] = None,
        burst_newest_ts: Optional[float] = None,
        stalled_kill_ts: Optional[float] = None,
        pod_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        key = str(subject_key or "").strip()
        if not key:
            return
        ts = float(now if now is not None else time.time())
        local = dict(self._burst_attempts.get(key) or {})
        if spawn_ts is not None:
            local["last_spawn_ts"] = max(float(local.get("last_spawn_ts", 0.0)), float(spawn_ts))
        if burst_newest_ts is not None:
            local["burst_newest_ts"] = max(
                float(local.get("burst_newest_ts", 0.0)), float(burst_newest_ts)
            )
        if stalled_kill_ts is not None:
            local["stalled_kill_ts"] = max(
                float(local.get("stalled_kill_ts", 0.0)), float(stalled_kill_ts)
            )
        if pod_id:
            local["pod_id"] = str(pod_id)
        self._burst_attempts[key] = local
        record_fn = getattr(self.store, "record_autoscaler_burst_attempt", None)
        if callable(record_fn):
            try:
                record_fn(
                    key,
                    spawn_ts=spawn_ts,
                    burst_newest_ts=burst_newest_ts,
                    stalled_kill_ts=stalled_kill_ts,
                    pod_id=pod_id,
                    now=ts,
                )
            except Exception:
                pass

    def _pipeline_stall_kill_sec(self) -> float:
        val = getattr(
            self.cfg,
            "autoscaler_pipeline_stall_kill_sec",
            DEFAULT_PIPELINE_STALL_KILL_SEC,
        )
        try:
            return max(1.0, float(val if val is not None else DEFAULT_PIPELINE_STALL_KILL_SEC))
        except (TypeError, ValueError):
            return DEFAULT_PIPELINE_STALL_KILL_SEC

    def _stale_job_expiry_sec(self) -> float:
        val = getattr(
            self.cfg,
            "autoscaler_stale_job_expiry_sec",
            DEFAULT_STALE_JOB_EXPIRY_SEC,
        )
        try:
            return max(1.0, float(val if val is not None else DEFAULT_STALE_JOB_EXPIRY_SEC))
        except (TypeError, ValueError):
            return DEFAULT_STALE_JOB_EXPIRY_SEC

    def _expire_stale_pending_jobs(
        self,
        pending: List[Dict[str, Any]],
        active: List[Dict[str, Any]],
        *,
        ts: float,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        """Auto-expire pending jobs with zero DB progress >= `autoscaler_stale_job_expiry_sec`.

        Skips jobs whose owning subject currently has an actively `running` job so
        legitimate long queues being drained by a live worker are never interrupted.
        Returns `(remaining_pending, remaining_active, expired_job_ids)`.
        """
        if not pending:
            return pending, active, []
        expiry_sec = self._stale_job_expiry_sec()
        running_subjects = {
            _job_burst_subject_key(j)
            for j in (active or [])
            if str(j.get("status") or "").strip().lower() == "running"
        }
        expire_fn = getattr(self.store, "expire_pending_job", None)
        expired_ids: List[str] = []
        oldest_age = 0.0
        remaining_pending: List[Dict[str, Any]] = []

        for job in pending:
            jid = str(job.get("id") or "").strip()
            subject_key = _job_burst_subject_key(job)
            age_sec = compute_pipeline_staleness_sec([job], None, now=ts)
            if (
                jid
                and age_sec is not None
                and age_sec >= expiry_sec
                and subject_key not in running_subjects
            ):
                did_expire = False
                if callable(expire_fn):
                    try:
                        did_expire = bool(
                            expire_fn(jid, error_message=STALE_BURST_EXPIRED_ERROR)
                        )
                    except Exception as exp_exc:
                        self._log(f"WARN expire_pending_job({jid}) failed: {exp_exc}")
                else:
                    did_expire = True
                if did_expire:
                    expired_ids.append(jid)
                    oldest_age = max(oldest_age, age_sec)
                    continue
            remaining_pending.append(job)

        if not expired_ids:
            return pending, active, []

        expired_set = set(expired_ids)
        remaining_active = [
            j for j in (active or []) if str(j.get("id") or "").strip() not in expired_set
        ]
        self._log(
            f"EXPIRED stale burst: {len(expired_ids)} pending job(s) with no DB progress "
            f">={expiry_sec:.0f}s (oldest={oldest_age:.0f}s); marked failed"
        )
        return remaining_pending, remaining_active, expired_ids

    def _filter_fresh_pending_for_spawn(
        self,
        pending: List[Dict[str, Any]],
        active: List[Dict[str, Any]],
        *,
        ts: float,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[float]]:
        """Partition pending jobs into `(fresh_pending, stale_pending, max_staleness_sec)`.

        Uses `compute_pipeline_staleness_sec` (without `managed_pods`) — the exact
        same DB staleness computation and stall window (`autoscaler_pipeline_stall_kill_sec`,
        default 900s) used by the pipeline-stall watchdog (one source of truth).
        D2 livelock fix (2026-12-27): distinguishes "burst never served" (zero pods
        have ever attempted it, e.g. during a >15m RunPod supply dry spell) from
        "burst served and stalled" (a pod WAS spawned for this burst and died or
        was stall-killed without advancing DB progress). Unserved bursts are
        allowed ONE spawn attempt; served-and-stalled bursts are refused to break
        the kill->respawn->kill loop. Evaluates per owning subject so one user's
        dead burst never triggers spawns AND never blocks a different user's tap.
        """
        self._sync_burst_attempts()
        stall_limit = self._pipeline_stall_kill_sec()
        by_subject_pending: Dict[str, List[Dict[str, Any]]] = {}
        for job in pending:
            by_subject_pending.setdefault(_job_burst_subject_key(job), []).append(job)
        by_subject_active: Dict[str, List[Dict[str, Any]]] = {}
        for job in active or []:
            by_subject_active.setdefault(_job_burst_subject_key(job), []).append(job)

        fresh_pending: List[Dict[str, Any]] = []
        stale_pending: List[Dict[str, Any]] = []
        max_stale_sec: Optional[float] = None

        for subject_key, subj_pending in by_subject_pending.items():
            subj_active = by_subject_active.get(subject_key, [])
            # If a worker is actively running a job for this subject, the burst is alive.
            has_running = any(
                str(j.get("status") or "").strip().lower() == "running"
                for j in subj_active
            )
            staleness = compute_pipeline_staleness_sec(
                subj_pending, subj_active, now=ts
            )
            if not has_running and staleness is not None and staleness >= stall_limit:
                burst_newest_ts = ts - staleness
                attempt = self._burst_attempts.get(subject_key) or {}
                last_spawn_ts = float(attempt.get("last_spawn_ts", 0.0))
                stalled_kill_ts = float(attempt.get("stalled_kill_ts", 0.0))
                attempt_pod_id = str(attempt.get("pod_id") or "")
                pod_still_live = bool(attempt_pod_id and attempt_pod_id in self._managed_pods)

                # Refuse ONLY when a pod actually attempted THIS burst (after or
                # covering `burst_newest_ts`) and failed to advance DB progress:
                #   1. Stall watchdog explicitly killed a pod for this burst, OR
                #   2. A pod spawned for this burst is no longer live (or has
                #      exceeded the stall window) with zero DB progress.
                served_and_stalled = (
                    (stalled_kill_ts > 0.0 and stalled_kill_ts >= burst_newest_ts)
                    or (
                        last_spawn_ts > 0.0
                        and last_spawn_ts >= burst_newest_ts
                        and (not pod_still_live or (ts - last_spawn_ts) >= stall_limit)
                    )
                )
                if served_and_stalled:
                    stale_pending.extend(subj_pending)
                    if max_stale_sec is None or staleness > max_stale_sec:
                        max_stale_sec = staleness
                else:
                    # Never-served burst (e.g. RunPod supply dry >15m): allow one spawn.
                    fresh_pending.extend(subj_pending)
            else:
                fresh_pending.extend(subj_pending)

        return fresh_pending, stale_pending, max_stale_sec

    def _pod_created_at(self, mp: ManagedPod) -> float:
        """Return best-known UTC creation timestamp for a managed/adopted pod."""
        if not mp.adopted and mp.spawned_at:
            return float(mp.spawned_at)
        name_ts = _parse_pod_name_timestamp(mp.name)
        if name_ts is not None:
            return name_ts
        return float(mp.spawned_at)

    def _bootstrap_grace_sec(self) -> float:
        val = getattr(self.cfg, "autoscaler_bootstrap_grace_sec", BOOTSTRAP_GRACE_SEC)
        try:
            return max(0.0, float(val if val is not None else BOOTSTRAP_GRACE_SEC))
        except (TypeError, ValueError):
            return BOOTSTRAP_GRACE_SEC

    def _partition_pods_for_hard_fuse(
        self,
        pods: List[ManagedPod],
        *,
        ts: float,
        fuse_reason: str,
        context: str = "",
    ) -> tuple[List[ManagedPod], List[ManagedPod]]:
        """Split pods into (killable, skipped_in_bootstrap_grace).

        A pod younger than `autoscaler_bootstrap_grace_sec` (~8 min) is skipped
        by the heartbeat hard fuse (logged once per pod, not spammy). Stale AND
        past grace -> killable.
        """
        grace_sec = self._bootstrap_grace_sec()
        killable: List[ManagedPod] = []
        skipped: List[ManagedPod] = []
        ctx_suffix = f" ({context})" if context else ""
        for mp in pods:
            age_sec = max(0.0, ts - self._pod_created_at(mp))
            if grace_sec > 0 and age_sec < grace_sec:
                skipped.append(mp)
                if mp.pod_id not in self._bootstrap_grace_logged:
                    self._bootstrap_grace_logged.add(mp.pod_id)
                    self._log(
                        f"HARD FUSE skipped bootstrapping pod id={mp.pod_id} "
                        f"age={age_sec:.0f}s < grace={grace_sec:.0f}s{ctx_suffix} ({fuse_reason})"
                    )
            else:
                killable.append(mp)
        return killable, skipped

    def is_gpu_in_cooldown(self, gpu_id: str, *, now: Optional[float] = None) -> bool:
        """Return True if `gpu_id` recently failed with SUPPLY_CONSTRAINT within cooldown."""
        if self._gpu_cooldown_sec <= 0:
            return False
        ts = float(now if now is not None else time.time())
        last_fail = self._gpu_supply_failures.get(gpu_id)
        if last_fail is None:
            return False
        if (ts - last_fail) < self._gpu_cooldown_sec:
            return True
        self._gpu_supply_failures.pop(gpu_id, None)
        return False

    def gpu_cooldown_remaining_sec(self, gpu_id: str, *, now: Optional[float] = None) -> float:
        """Return remaining SUPPLY_CONSTRAINT cooldown seconds for `gpu_id` (0.0 if ready)."""
        if self._gpu_cooldown_sec <= 0:
            return 0.0
        ts = float(now if now is not None else time.time())
        last_fail = self._gpu_supply_failures.get(gpu_id)
        if last_fail is None:
            return 0.0
        rem = self._gpu_cooldown_sec - (ts - last_fail)
        if rem <= 0.0:
            self._gpu_supply_failures.pop(gpu_id, None)
            return 0.0
        return rem

    def record_gpu_supply_failure(self, gpu_id: str, *, now: Optional[float] = None) -> None:
        # J 2026-12-27 04:03 deadlock fix: re-failing the same tier must NOT
        # reset its cooldown (first-failure-wins; clear_gpu_supply_failure on
        # success is the only reset). Prevents the self-sustaining deadlock
        # that left pods idle against never-expiring supply cooldowns.
        ts = float(now if now is not None else time.time())
        if gpu_id not in self._gpu_supply_failures:
            self._gpu_supply_failures[gpu_id] = ts

    def clear_gpu_supply_failure(self, gpu_id: str) -> None:
        self._gpu_supply_failures.pop(gpu_id, None)

    def _emit_pose_wait_telemetry_if_due(
        self,
        *,
        ts: float,
        pose_job_count: int,
        tier_status: Dict[str, str],
        summary: Dict[str, Any],
    ) -> None:
        """Track cumulative pose-job wait time and emit a telemetry log once past threshold."""
        if self._pose_wait_since is None:
            self._pose_wait_since = ts
        wait_sec = max(0.0, ts - self._pose_wait_since)
        summary["pose_wait_sec"] = round(wait_sec, 1)
        threshold = self._pose_wait_telemetry_sec
        if wait_sec >= threshold and (
            self._last_pose_wait_telemetry_ts is None
            or (ts - self._last_pose_wait_telemetry_ts) >= threshold
        ):
            self._last_pose_wait_telemetry_ts = ts
            tiers_desc = ", ".join(
                f"{gpu_label_for_type(g)}={tier_status.get(g, 'not_tried')}"
                for g in POSE_GPU_LADDER
            )
            self._log(
                f"TELEMETRY pose_wait_exceeded wait_min={wait_sec / 60.0:.1f} "
                f"threshold_min={threshold / 60.0:.1f} pending_pose={pose_job_count} "
                f"tiers=[{tiers_desc}]"
            )
            summary["pose_wait_telemetry_emitted"] = True

    def set_reconcile_callback(self, fn: Optional[Callable[[str], Dict[str, Any]]]) -> None:
        """Attach fan-out subject reconciliation callback (B1 eager dispatch)."""
        self._on_reconcile_subject = fn

    def has_warm_pod(self) -> bool:
        """Return True when at least one managed worker pod is currently tracked."""
        return len(self._managed_pods) > 0

    def record_heartbeat(
        self,
        subject_id: Optional[str] = None,
        *,
        now: Optional[float] = None,
    ) -> float:
        """Record foreground app keep-alive heartbeat (in-memory + shared Postgres state)."""
        ts = float(now if now is not None else time.time())
        sid = str(subject_id or "").strip()
        key = sid or "__global__"
        self._heartbeats[key] = ts
        record_shared = getattr(self.store, "record_autoscaler_heartbeat", None)
        if callable(record_shared):
            try:
                record_shared(key, ts)
            except Exception:
                pass
        if sid:
            try:
                self.store.touch_subject_heartbeat(
                    sid,
                    iso_ts=datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                )
            except Exception:
                pass
        return ts

    def _sync_shared_heartbeats(self) -> None:
        """Merge cross-engine shared Postgres heartbeats + releases into local cache."""
        read_shared = getattr(self.store, "read_autoscaler_heartbeats", None)
        if not callable(read_shared):
            return
        try:
            shared_hb, shared_rel = read_shared()
        except Exception:
            return
        if isinstance(shared_hb, dict):
            for key, shared_ts in shared_hb.items():
                try:
                    sts = float(shared_ts)
                except (TypeError, ValueError):
                    continue
                rel_ts = float(shared_rel.get(key, 0.0)) if isinstance(shared_rel, dict) else 0.0
                if sts > rel_ts and sts > self._heartbeats.get(key, 0.0):
                    self._heartbeats[key] = sts
        if isinstance(shared_rel, dict):
            for key, rel_ts in shared_rel.items():
                try:
                    rts = float(rel_ts)
                except (TypeError, ValueError):
                    continue
                if key in self._heartbeats and rts >= self._heartbeats[key]:
                    self._heartbeats.pop(key, None)

    def fresh_heartbeat_subjects(self, now: Optional[float] = None) -> List[str]:
        """Return subject keys with fresh heartbeats (<= autoscaler_heartbeat_fresh_sec), pruning stale."""
        ts = float(now if now is not None else time.time())
        self._sync_shared_heartbeats()
        fresh_window = float(getattr(self.cfg, "autoscaler_heartbeat_fresh_sec", 120))
        fresh: List[str] = []
        for key, last_ts in list(self._heartbeats.items()):
            if (ts - last_ts) <= fresh_window:
                fresh.append(key)
            else:
                self._heartbeats.pop(key, None)
        return fresh

    def has_fresh_heartbeat(self, now: Optional[float] = None) -> bool:
        """Return True while any subject has a fresh foreground keep-alive heartbeat."""
        return len(self.fresh_heartbeat_subjects(now=now)) > 0

    def release_prewarm(
        self,
        subject_id: Optional[str] = None,
        *,
        now: Optional[float] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Withdraw keep-alive protection immediately when app backgrounds.

        NEVER spawns any pod. D1 guard (2026-12-27): ignores premature release
        calls arriving within `autoscaler_prewarm_release_guard_sec` (default 15s)
        of a `/v2/prewarm` ping or spawn when the autoscaler is active, preventing
        transient AppState bounces or out-of-order release calls from disarming a
        brand-new pod seconds after spawn. Past the guard window, marks the
        subject's heartbeat stale immediately (locally and in shared Postgres);
        if no fresh heartbeats remain, the hard fuse fires in the next reconcile
        tick for pods past bootstrap grace.
        """
        ts = float(now if now is not None else time.time())
        sid = str(subject_id or "").strip()
        key = sid or "__global__"
        self._sync_shared_heartbeats()

        guard_sec = self._prewarm_release_guard_sec()
        if not force and self.enabled and guard_sec > 0.0:
            recent_hb_ts = float(self._heartbeats.get(key, 0.0))
            newest_prewarm_ts = max(recent_hb_ts, self._last_prewarm_spawn_ts)
            if newest_prewarm_ts > 0.0:
                age_sec = max(0.0, ts - newest_prewarm_ts)
                if age_sec < guard_sec:
                    remaining = self.fresh_heartbeat_subjects(now=ts)
                    self._log(
                        f"keep-alive release IGNORED (subject={sid or 'global'}): "
                        f"within {guard_sec:.0f}s prewarm guard ({age_sec:.1f}s since prewarm)"
                    )
                    return {
                        "ok": True,
                        "result": "release_ignored_prewarm_guard",
                        "subject_id": sid or None,
                        "guard_remaining_sec": round(guard_sec - age_sec, 1),
                        "active_heartbeats": len(remaining),
                        "keepalive_protected": len(remaining) > 0,
                    }

        self._heartbeats.pop(key, None)
        release_shared = getattr(self.store, "release_autoscaler_heartbeat", None)
        if callable(release_shared):
            try:
                release_shared(key, ts)
            except Exception:
                pass

        remaining = self.fresh_heartbeat_subjects(now=ts)
        if not remaining:
            for mp in self._managed_pods.values():
                mp.prewarm_released = True
            self._log(
                f"keep-alive released (subject={sid or 'global'}); "
                f"hard fuse armed - next tick with 0 fresh heartbeats terminates eligible pods"
            )
        return {
            "ok": True,
            "result": "released",
            "subject_id": sid or None,
            "active_heartbeats": len(remaining),
            "keepalive_protected": len(remaining) > 0,
        }

    def _reconcile_fanout_subjects_sync(self, max_subjects: int = 25) -> Dict[str, Any]:
        """B1: Eagerly reconcile fan-out chains for bounded active/recent subjects."""
        if self._on_reconcile_subject is None:
            return {"subjects": 0, "advanced": 0, "promoted": 0}
        try:
            subject_ids = self.store.list_subjects_needing_reconcile(limit=max_subjects)
        except Exception as exc:
            self._log(f"WARN list_subjects_needing_reconcile failed: {exc}")
            return {"subjects": 0, "advanced": 0, "promoted": 0}

        total_advanced = 0
        total_promoted = 0
        for sid in subject_ids:
            try:
                res = self._on_reconcile_subject(sid) or {}
                total_advanced += int(res.get("advanced") or 0)
                total_promoted += int(res.get("promoted") or 0)
            except Exception as exc:
                self._log(f"WARN fanout reconcile({sid}) failed: {exc}")
        return {
            "subjects": len(subject_ids),
            "advanced": total_advanced,
            "promoted": total_promoted,
        }

    def _log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] [autoscaler] {msg}"
        print(line, flush=True)
        logger.info(msg)
        self._events.append(line)
        if len(self._events) > 40:
            self._events = self._events[-40:]

    def _get_bootstrap_path(self) -> Path:
        if self._bootstrap_path is None or not self._bootstrap_path.is_file():
            self._bootstrap_path = _find_bootstrap_path()
        return self._bootstrap_path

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
                    if pid in self._managed_pods:
                        continue
                    gpu_name = str(((p.get("machine") or {}).get("gpuDisplayName")) or GPU_4090)
                    parsed_ts = _parse_pod_name_timestamp(name)
                    pod_created = parsed_ts if parsed_ts is not None else time.time()
                    self._managed_pods[pid] = ManagedPod(
                        pod_id=pid,
                        name=name,
                        gpu_id=gpu_name,
                        spawned_at=pod_created,
                        cost_per_hr=p.get("costPerHr"),
                        adopted=True,
                    )
                    # Honor the adopted pod's creation timestamp in the linger clock
                    # so a peer engine adopting a brand-new pod never kills it 1s
                    # later due to local `_last_job_activity_ts == 0.0`.
                    self._last_job_activity_ts = max(
                        self._last_job_activity_ts, float(pod_created)
                    )
                    adopted += 1
                    self._log(f"adopted orphan pod id={pid} name={name} gpu={gpu_name}")
            return adopted
        except Exception as exc:
            self._last_error = f"adopt_orphans: {exc}"
            self._log(f"WARN adopt_orphans failed: {exc}")
            return 0

    def request_prewarm(
        self,
        gpu_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        *,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Keep-alive/prewarm: guarantee >=1 warm worker (spawn ONLY if none live)
        and refresh foreground heartbeat protection (<=120s hard fuse, max 1 warm pod).

        J 2026-12-07 hard-fuse contract: the freshness window IS the kill deadline.
        When the last heartbeat goes stale (>120s), pods terminate in the same tick —
        prewarm grace and the idle countdown no longer extend warm-idle burn.
        If a worker pod is already live (checked against REAL RunPod state, not just
        in-memory — safe across engine restarts), the request is a no-op spawnwise
        while refreshing the subject's keep-alive grant. Respects `max_pods` cap,
        GPU whitelist, A40/L40 priority (4e171ef), and `_reconcile_lock` serialization
        against `reconcile_once_sync` (2026-12-27 one-instance fix).
        """
        ts_initial = float(now if now is not None else time.time())
        self.record_heartbeat(subject_id=subject_id, now=ts_initial)

        if not self.enabled:
            return {
                "ok": False,
                "reason": "autoscaler disabled",
                "heartbeat_fresh": True,
            }

        with self._reconcile_lock:
            ts = float(now if now is not None else time.time())
            # Keep-alive: honor ACTUAL live pods. Reconcile tracked state first so
            # a restarted engine re-adopts its pods instead of double-spawning.
            adopted = self.adopt_orphans_sync()
            if self._managed_pods:
                # J 2026-12-27 04:03 FIX: heartbeats protect pods ONLY while work
                # runs. A foreground ping must NOT refresh the linger clock — that
                # is what made an idle pod immortal for 5 hours. No linger refresh.
                return {
                    "ok": True,
                    "result": "keepalive_noop",
                    "pods": len(self._managed_pods),
                    "heartbeat_fresh": True,
                    **({"adopted": adopted} if adopted else {}),
                }

            if len(self._managed_pods) >= self.cfg.autoscaler_max_pods:
                return {
                    "ok": True,
                    "result": "pods_at_max",
                    "pods": len(self._managed_pods),
                    "heartbeat_fresh": True,
                }
            if (ts - self._last_spawn_ts) < 30:
                return {
                    "ok": True,
                    "result": "spawn_throttled",
                    "heartbeat_fresh": True,
                }

            if gpu_id:
                if gpu_label_for_type(gpu_id) not in GPU_WHITELIST_LABELS:
                    return {
                        "ok": False,
                        "error": f"GPU '{gpu_id}' is not in GPU_WHITELIST_LABELS",
                    }
                candidate_gpus = [gpu_id]
            else:
                # Respect 4e171ef A40 -> L40 -> 4090 priority so a prewarmed pod
                # can serve head_render / pose / outfit jobs without needing a 2nd pod.
                # If pending work consists ONLY of 48GB mosaic-free pose/head jobs
                # (no segmentation/non-pose jobs), honor POSE_GPU_LADDER (A40/L40 only)
                # so prewarm does not bypass the 48GB ladder onto a 24GB 4090.
                pending_for_pw: List[Dict[str, Any]] = []
                try:
                    pending_for_pw = self.store.list_pending_queued_jobs() or []
                except Exception:
                    pending_for_pw = []
                pw_pose_only = bool(pending_for_pw) and all(
                    str(j.get("job_type") or "") in MOSAIC_FREE_L40_JOB_TYPES
                    for j in pending_for_pw
                )
                raw_candidates = POSE_GPU_LADDER if pw_pose_only else (GPU_A40, GPU_L40, GPU_4090)
                candidate_gpus = [
                    g
                    for g in raw_candidates
                    if gpu_label_for_type(g) in GPU_WHITELIST_LABELS
                ]

            if not any(not self.is_gpu_in_cooldown(g, now=ts) for g in candidate_gpus):
                return {
                    "ok": False,
                    "error": "all candidate GPUs in supply cooldown",
                    "heartbeat_fresh": True,
                }

            acquire_lease = getattr(self.store, "try_acquire_autoscaler_spawn_lease", None)
            release_lease = getattr(self.store, "release_autoscaler_spawn_lease", None)
            lease_held = False
            if callable(acquire_lease):
                lease_held = bool(
                    acquire_lease(
                        self._instance_id, ttl_sec=self._spawn_lease_ttl_sec, now=ts
                    )
                )
                if not lease_held:
                    self._log("prewarm spawn skipped: distributed spawn lease held by peer engine")
                    return {
                        "ok": True,
                        "result": "spawn_throttled_peer_lease",
                        "heartbeat_fresh": True,
                    }

            did_spawn = False
            try:
                run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_pw"
                bootstrap_path = self._get_bootstrap_path()
                spawned: Optional[Dict[str, Any]] = None
                used_gpu: Optional[str] = None
                last_exc: Optional[Exception] = None

                for gpu in candidate_gpus:
                    if self.is_gpu_in_cooldown(gpu, now=ts):
                        continue
                    try:
                        resp = _spawn_runpod_worker(self.cfg, gpu, run_id, bootstrap_path)
                    except Exception as exc:
                        last_exc = exc
                        if _is_supply_constraint_error(exc):
                            self.record_gpu_supply_failure(gpu, now=ts)
                            continue
                        self._last_error = f"prewarm spawn: {exc}"
                        self._log(f"ERROR prewarm spawn failed: {exc}")
                        return {"ok": False, "error": str(exc)}
                    if resp and resp.get("id"):
                        spawned = resp
                        used_gpu = gpu
                        self.clear_gpu_supply_failure(gpu)
                        break
                    self.record_gpu_supply_failure(gpu, now=ts)

                if spawned and spawned.get("id") and used_gpu:
                    did_spawn = True
                    pid = str(spawned["id"])
                    self._managed_pods[pid] = ManagedPod(
                        pod_id=pid,
                        name=str(spawned.get("name") or f"{MANAGED_POD_PREFIX}{run_id}"),
                        gpu_id=used_gpu,
                        spawned_at=ts,
                        cost_per_hr=spawned.get("costPerHr"),
                    )
                    self._last_spawn_ts = ts
                    self._last_prewarm_spawn_ts = ts
                    # A prewarm pod gets its full linger window from spawn (J 2026-12-24):
                    # it services the next ~180s of activity; if nothing arrives it dies.
                    self._last_job_activity_ts = ts
                    # Record burst spawn attempt for any currently pending subjects
                    try:
                        pw_pending = self.store.list_pending_queued_jobs() or []
                    except Exception:
                        pw_pending = []
                    pw_by_subj: Dict[str, List[Dict[str, Any]]] = {}
                    for pj in pw_pending:
                        pw_by_subj.setdefault(_job_burst_subject_key(pj), []).append(pj)
                    for skey, sjobs in pw_by_subj.items():
                        s_stale = compute_pipeline_staleness_sec(sjobs, None, now=ts)
                        self._record_burst_attempt(
                            skey,
                            spawn_ts=ts,
                            burst_newest_ts=(ts - s_stale) if s_stale is not None else ts,
                            pod_id=pid,
                            now=ts,
                        )
                    self._log(f"PREWARMED pod id={pid} gpu='{used_gpu}' (always-warm keepalive)")
                    return {"ok": True, "pod_id": pid, "gpu": used_gpu, "heartbeat_fresh": True}
                if last_exc is not None:
                    self._last_error = f"prewarm spawn: {last_exc}"
                    self._log(f"ERROR prewarm spawn failed: {last_exc}")
                    return {"ok": False, "error": str(last_exc)}
                return {"ok": False, "error": "spawn returned no pod id"}
            finally:
                if lease_held and not did_spawn and callable(release_lease):
                    release_lease(self._instance_id)
                    self._log("prewarm yielded distributed spawn lease after spawn failure")

    def reconcile_once_sync(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        """Single reconciliation tick: eager fan-out reconcile -> sync live pods -> scale up -> scale to zero."""
        with self._reconcile_lock:
            return self._reconcile_once_locked(now=now)

    def _reconcile_once_locked(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        ts = float(now if now is not None else time.time())
        self._last_tick_ts = ts
        summary: Dict[str, Any] = {"action": "noop", "pending": 0, "active": 0, "pods": len(self._managed_pods)}

        # 0. B1: Eagerly reconcile fan-out chains for active/recent subjects before inspecting queue
        fanout_summary = self._reconcile_fanout_subjects_sync()
        summary["fanout"] = fanout_summary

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
                        parsed_ts = _parse_pod_name_timestamp(name)
                        pod_created = parsed_ts if parsed_ts is not None else ts
                        self._managed_pods[pid] = ManagedPod(
                            pod_id=pid,
                            name=name,
                            gpu_id=gpu_name,
                            spawned_at=pod_created,
                            cost_per_hr=p.get("costPerHr"),
                            adopted=True,
                        )
                        # Honor the adopted pod's fixed creation timestamp so a
                        # peer engine never linger-kills a 1s-old pod.
                        self._last_job_activity_ts = max(
                            self._last_job_activity_ts, float(pod_created)
                        )
                        self._log(f"re-adopted pod id={pid} name={name}")

            for pid in list(self._managed_pods.keys()):
                if pid not in live_by_id:
                    mp = self._managed_pods[pid]
                    # Brief visibility grace for pods we just spawned (<10s ago)
                    # so RunPod's GraphQL list propagation lag cannot evict a
                    # brand-new pod and trigger a phantom double-spawn.
                    if not mp.adopted and (ts - mp.spawned_at) < 10.0:
                        continue
                    self._log(f"pod {pid} no longer active on RunPod; removing from pool")
                    self._managed_pods.pop(pid, None)
                    self._bootstrap_grace_logged.discard(pid)

            # J directive 2026-12-26 22:16: instance-management compliance —
            # terminate ANY pod (spawned or adopted) on a non-whitelisted GPU
            # family or above the $1.00/hr cap, every tick, unconditionally.
            for pid in list(self._managed_pods.keys()):
                mp = self._managed_pods.get(pid)
                if mp is None:
                    continue
                if not _render_gpu_compliant(mp.gpu_id, mp.cost_per_hr):
                    self._log(
                        f"COMPLIANCE KILL pod id={pid} gpu='{mp.gpu_id}' "
                        f"cost=${float(mp.cost_per_hr or 0):.2f}/hr — non-whitelisted family or over $1.00/hr cap"
                    )
                    try:
                        _terminate_runpod_worker(self.cfg.runpod_api_key, pid)
                    except Exception as term_exc:
                        self._log(f"WARN podTerminate({pid}) failed (compliance): {term_exc}")
                    self._managed_pods.pop(pid, None)

            # 2. Inspect Supabase job queue
            pending = self.store.list_pending_queued_jobs()
            active = self.store.list_active_jobs()

            # 2a. Stale-burst expiry (J directive 2026-12-27 16:31 EST):
            # Auto-expire pending jobs untouched for >= AUTOSCALER_STALE_JOB_EXPIRY_SEC
            # (default 2h) BEFORE blocked-idle, watchdog, or scale-up. Once expired,
            # dead bursts leave the queue cleanly so they cannot trigger spawns or
            # hold pods alive, and the app reverts stale-pending cards to Generate.
            pending, active, expired_ids = self._expire_stale_pending_jobs(
                pending, active, ts=ts
            )
            if expired_ids:
                summary["expired_stale_jobs"] = len(expired_ids)
                summary["expired_job_ids"] = expired_ids

            summary["pending"] = len(pending)
            summary["active"] = len(active)
            summary["pods"] = len(self._managed_pods)

            # J directive 2026-12-26 BLOCKED-IDLE FUSE: pending jobs with
            # NOTHING running are not work. If pending-but-undispatchable
            # state (e.g. GPU-supply cooldowns) persists past the window AND
            # no foreground session is actively waiting, idle pods terminate
            # autonomously — they must not burn while blocked; the work
            # re-dispatches when supply returns. (Tonight's 5-pod incident:
            # waiting jobs refreshed the linger clock for hours.)
            blocked_pending = bool(pending) and not active
            if blocked_pending:
                if self._blocked_pending_since is None:
                    self._blocked_pending_since = ts
            else:
                self._blocked_pending_since = None

            blocked_limit = float(
                getattr(self.cfg, "autoscaler_blocked_idle_terminate_sec", 600) or 600
            )
            blocked_for = (
                (ts - self._blocked_pending_since)
                if self._blocked_pending_since is not None
                else 0.0
            )
            # J directive 2026-12-26 22:16 (corrects the 2026-12-26 fuse): the
            # app-open heartbeat must NOT exempt blocked-idle pods. Keep-alive
            # protects pods only while work actively runs — pods idling against
            # undispatchable jobs (GPU cooldown, tier exhaustion) terminate even
            # with the app open; the work re-dispatches when supply returns.
            blocked_idle_fuse = (
                blocked_pending
                and bool(self._managed_pods)
                and blocked_for >= blocked_limit
            )
            if blocked_idle_fuse:
                self._log(
                    f"BLOCKED-IDLE FUSE: {len(pending)} pending job(s) with nothing "
                    f"running for {blocked_for:.0f}s (limit {blocked_limit:.0f}s; app-open "
                    f"keep-alive does not exempt blocked-idle pods); "
                    f"terminating {len(self._managed_pods)} idle pod(s)"
                )
                for mp in list(self._managed_pods.values()):
                    pid = mp.pod_id
                    try:
                        _terminate_runpod_worker(self.cfg.runpod_api_key, pid)
                        self._managed_pods.pop(pid, None)
                        self._log(f"TERMINATED idle pod id={pid} (blocked-idle fuse)")
                    except Exception as term_exc:
                        self._log(f"WARN podTerminate({pid}) failed: {term_exc}")
                self._last_spawn_ts = 0.0
                self._last_job_activity_ts = 0.0
                summary["action"] = "blocked_idle_terminate"
                summary["blocked_idle_fuse"] = True
                summary["pods"] = len(self._managed_pods)
                return summary

            # 2b. PIPELINE-STALL KILL (J 2026-12-27 04:03 — incident: a prewarm
            # 4090 idled ~5h at $0.89/hr with ZERO output while 8 jobs sat
            # pending). DB-truth watchdog, placed BEFORE #3 Scale UP early return:
            # pending jobs + no job-row progress anywhere within the window =>
            # pipeline provably dead => terminate ALL managed pods. Immune to
            # app heartbeats/keep-alives, GPU cooldowns, and prewarm status.
            # Shares `compute_pipeline_staleness_sec` with the pre-spawn freshness
            # gate (one source of truth).
            if pending and self._managed_pods:
                _stall_limit = self._pipeline_stall_kill_sec()
                try:
                    _recent_worker_ts: Optional[float] = None
                    _latest_fn = getattr(self.store, "get_latest_worker_progress_ts", None)
                    if callable(_latest_fn):
                        try:
                            _recent_worker_ts = _latest_fn()
                        except Exception:
                            _recent_worker_ts = None
                    _stalled_for = compute_pipeline_staleness_sec(
                        pending,
                        active,
                        now=ts,
                        managed_pods=list(self._managed_pods.values()),
                        recent_progress_ts=_recent_worker_ts,
                    )
                    if _stalled_for is not None and _stalled_for >= _stall_limit:
                        self._log(
                            'PIPELINE STALL KILL: ' + str(len(pending)) + ' pending job(s), '
                            'no pipeline progress for ' + format(_stalled_for, '.0f') + 's '
                            '(>=' + format(_stall_limit, '.0f') + 's); terminating '
                            + str(len(self._managed_pods)) + ' managed pod(s)'
                        )
                        killed_pods = list(self._managed_pods.values())
                        max_pod_spawn_ts = max(
                            (self._pod_created_at(_mp) for _mp in killed_pods),
                            default=ts,
                        )
                        last_killed_pid = killed_pods[-1].pod_id if killed_pods else None
                        for _mp in killed_pods:
                            _pid = _mp.pod_id
                            try:
                                _terminate_runpod_worker(self.cfg.runpod_api_key, _pid)
                                self._log('TERMINATED stalled pod id=' + _pid)
                            except Exception as _te:
                                self._log('WARN podTerminate(' + _pid + ') failed (stall): ' + str(_te))
                            self._managed_pods.pop(_pid, None)
                        # D2: record that every pending subject burst WAS served by a pod
                        # that stalled and was killed — so the pre-spawn freshness gate
                        # refuses further respawns for this dead burst (breaking kill->respawn
                        # loops while still allowing genuinely unserved bursts to spawn once).
                        _stall_by_subj: Dict[str, List[Dict[str, Any]]] = {}
                        for _pj in pending:
                            _stall_by_subj.setdefault(_job_burst_subject_key(_pj), []).append(_pj)
                        for _skey, _sjobs in _stall_by_subj.items():
                            _s_age = compute_pipeline_staleness_sec(_sjobs, active, now=ts)
                            self._record_burst_attempt(
                                _skey,
                                spawn_ts=max_pod_spawn_ts,
                                burst_newest_ts=(ts - _s_age) if _s_age is not None else None,
                                stalled_kill_ts=ts,
                                pod_id=last_killed_pid,
                                now=ts,
                            )
                        self._last_spawn_ts = 0.0
                        self._last_job_activity_ts = 0.0
                        self._blocked_pending_since = None
                        summary['action'] = 'pipeline_stall_kill'
                        summary['stalled_for_sec'] = round(_stalled_for, 1)
                        summary['pods'] = 0
                        return summary
                except Exception as _stall_exc:
                    self._log('WARN pipeline-stall watchdog skipped this tick: ' + str(_stall_exc))

            # 3. Scale UP if pending queued jobs exist
            if pending:
                self._queue_empty_since = None
                # Pre-spawn freshness gate (2026-12-27 stale-burst respawn-loop fix):
                # Refuse to create new pods for provably-dead bursts whose last DB
                # progress is older than the stall window (same signal & computation
                # as the pipeline-stall watchdog above — one source of truth).
                fresh_pending, stale_pending, stale_age_sec = (
                    self._filter_fresh_pending_for_spawn(pending, active, ts=ts)
                )
                if stale_pending:
                    summary["stale_pending"] = len(stale_pending)
                if not fresh_pending:
                    if len(self._managed_pods) == 0:
                        stall_limit = self._pipeline_stall_kill_sec()
                        refused_key = tuple(
                            sorted(str(j.get("id") or "") for j in stale_pending)
                        )
                        if refused_key != self._stale_spawn_refused_key:
                            self._stale_spawn_refused_key = refused_key
                            self._log(
                                f"SPAWN REFUSED (stale burst): {len(stale_pending)} pending job(s), "
                                f"no DB progress for {float(stale_age_sec or 0.0):.0f}s "
                                f"(>={stall_limit:.0f}s stall window); refusing to spawn pod for dead burst"
                            )
                        summary["action"] = "spawn_refused_stale_burst"
                        summary["spawn_refused_stale"] = True
                        if stale_age_sec is not None:
                            summary["stalled_for_sec"] = round(stale_age_sec, 1)
                    summary["pods"] = len(self._managed_pods)
                    return summary

                self._stale_spawn_refused_key = None
                desired_gpu = choose_gpu_for_pending(fresh_pending)
                pose_jobs = [
                    j for j in fresh_pending if str(j.get("job_type") or "") in MOSAIC_FREE_L40_JOB_TYPES
                ]
                has_pose_jobs = len(pose_jobs) > 0
                has_non_pose_jobs = len(pose_jobs) < len(fresh_pending)
                has_pose_gpu = any(_is_pose_capable_gpu(mp.gpu_id) for mp in self._managed_pods.values())
                if not has_pose_jobs or has_pose_gpu:
                    self._pose_wait_since = None
                    self._last_pose_wait_telemetry_ts = None
                # J directive 2026-12-27 (one-instance invariant): scale to the
                # number of distinct pending user/subject work bursts rather than
                # raw pending job rows. A single tap (e.g. "Generate my previews"
                # enqueuing 1-2 segmentation + 6 head_render for one user_ref)
                # produces 1 burst -> 1 pod that drains its batch serially. A
                # second concurrent user or distinct request burst scales up to
                # `autoscaler_max_pods` (capped at 2 globally).
                pending_bursts = count_pending_work_bursts(
                    fresh_pending, burst_window_sec=self._burst_window_sec
                )
                target_pods = min(self.cfg.autoscaler_max_pods, max(1, pending_bursts))
                summary["pending_bursts"] = pending_bursts
                summary["target_pods"] = target_pods
                need_spawn = False
                if len(self._managed_pods) == 0 and target_pods >= 1:
                    need_spawn = True
                elif len(self._managed_pods) < target_pods:
                    # One pod per distinct pending burst; pace spawns (>=30s) to stay gentle on RunPod API
                    if (ts - self._last_spawn_ts) >= 30:
                        need_spawn = True

                if need_spawn and (ts - self._last_spawn_ts) >= 20:
                    # Pose jobs (`avatar_pose`, `garment_pose_render`) follow the 3-tier
                    # mosaic-free ladder: L40 (48GB, $0.82/hr, int8+skip-modules) ->
                    # A100-80GB PCIe ($1.19/hr, full bf16 H3 oracle) -> wait (`waiting_l40`).
                    # J directive 2026-12-27 11:57: 48GB class (A40, L40) is the
                    # PREFERRED tier — A40 first, L40 backing it up; both whitelisted
                    # and well under the $1.00/hr cap. RTX 4090 stays last resort.
                    preferred_48g = desired_gpu in (GPU_A40, GPU_L40)
                    skip_4090_fallback = (
                        preferred_48g
                        and has_pose_jobs
                        and (not has_non_pose_jobs or len(self._managed_pods) > 0)
                    )
                    if preferred_48g and has_pose_jobs:
                        candidate_gpus: List[str] = (
                            list(POSE_GPU_LADDER)
                            if skip_4090_fallback
                            else [*POSE_GPU_LADDER, GPU_4090]
                        )
                    elif preferred_48g:
                        candidate_gpus = [GPU_A40, GPU_L40, GPU_4090]
                    else:
                        candidate_gpus = [GPU_4090, GPU_L40]
                    # J directive 2026-12-26 22:16: never attempt non-whitelisted tiers
                    candidate_gpus = [
                        g for g in candidate_gpus
                        if gpu_label_for_type(g) in GPU_WHITELIST_LABELS
                    ]

                    available_gpus = [
                        g for g in candidate_gpus if not self.is_gpu_in_cooldown(g, now=ts)
                    ]
                    acquire_lease = getattr(self.store, "try_acquire_autoscaler_spawn_lease", None)
                    release_lease = getattr(self.store, "release_autoscaler_spawn_lease", None)
                    lease_held = False
                    # Defect 3 fix (2026-12-27): if EVERY candidate tier on this
                    # engine is already in cooldown, do NOT acquire the distributed
                    # spawn lease — leave it free so a healthy peer engine can spawn.
                    if available_gpus and callable(acquire_lease):
                        lease_held = bool(
                            acquire_lease(
                                self._instance_id, ttl_sec=self._spawn_lease_ttl_sec, now=ts
                            )
                        )
                        if not lease_held:
                            self._log(
                                f"spawn skipped: distributed spawn lease held by peer engine "
                                f"(pending_jobs={len(pending)} bursts={pending_bursts})"
                            )
                            summary["action"] = "lease_held"
                            summary["pods"] = len(self._managed_pods)
                            return summary

                    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    bootstrap_path = self._get_bootstrap_path()
                    spawned_pod: Optional[Dict[str, Any]] = None
                    used_gpu = desired_gpu
                    tiers_tried: List[str] = []
                    tiers_skipped_cooldown: List[str] = []
                    tier_status: Dict[str, str] = {}
                    last_exc: Optional[Exception] = None
                    did_spawn = False

                    try:
                        for idx, gpu in enumerate(candidate_gpus):
                            if self.is_gpu_in_cooldown(gpu, now=ts):
                                rem = self.gpu_cooldown_remaining_sec(gpu, now=ts)
                                tiers_skipped_cooldown.append(gpu)
                                tier_status[gpu] = f"dry_cooldown({rem:.0f}s)"
                                continue

                            tiers_tried.append(gpu)
                            try:
                                pod_resp = _spawn_runpod_worker(self.cfg, gpu, run_id, bootstrap_path)
                            except Exception as exc:
                                last_exc = exc
                                is_supply = _is_supply_constraint_error(exc)
                                if is_supply:
                                    self.record_gpu_supply_failure(gpu, now=ts)
                                    tier_status[gpu] = "dry(SUPPLY_CONSTRAINT)"
                                    remaining_gpus = candidate_gpus[idx + 1 :]
                                    if remaining_gpus:
                                        self._log(
                                            f"WARN spawn on {gpu} failed (SUPPLY_CONSTRAINT: {exc}); "
                                            f"trying next tier {remaining_gpus[0]} on same tick"
                                        )
                                    continue
                                tier_status[gpu] = f"error({exc})"
                                if skip_4090_fallback:
                                    break
                                remaining_gpus = candidate_gpus[idx + 1 :]
                                if remaining_gpus:
                                    self._log(
                                        f"WARN spawn on {gpu} failed ({exc}); retrying on {remaining_gpus[0]}"
                                    )
                                    continue
                                raise

                            if pod_resp and pod_resp.get("id"):
                                spawned_pod = pod_resp
                                used_gpu = gpu
                                self.clear_gpu_supply_failure(gpu)
                                tier_status[gpu] = "spawned"
                                break

                            self.record_gpu_supply_failure(gpu, now=ts)
                            tier_status[gpu] = "dry(no_pod_id)"

                        if spawned_pod and spawned_pod.get("id"):
                            did_spawn = True
                            # J directive 2026-12-26 22:16: non-compliant spawns are
                            # killed by the per-tick compliance sweep below (E3) —
                            # registered then terminated within one poll interval.
                            pid = str(spawned_pod["id"])
                            used_label = gpu_label_for_type(used_gpu)
                            self._managed_pods[pid] = ManagedPod(
                                pod_id=pid,
                                name=str(spawned_pod.get("name") or f"{MANAGED_POD_PREFIX}{run_id}"),
                                gpu_id=used_gpu,
                                spawned_at=ts,
                                cost_per_hr=spawned_pod.get("costPerHr"),
                            )
                            self._last_spawn_ts = ts
                            self._last_job_activity_ts = ts  # new pod gets its linger window
                            # D2: record per-subject spawn attempt so the pre-spawn freshness
                            # gate knows this burst HAS been served by pod `pid`.
                            spawn_by_subj: Dict[str, List[Dict[str, Any]]] = {}
                            for fj in fresh_pending:
                                spawn_by_subj.setdefault(_job_burst_subject_key(fj), []).append(fj)
                            for skey, sjobs in spawn_by_subj.items():
                                s_age = compute_pipeline_staleness_sec(sjobs, active, now=ts)
                                self._record_burst_attempt(
                                    skey,
                                    spawn_ts=ts,
                                    burst_newest_ts=(ts - s_age) if s_age is not None else ts,
                                    pod_id=pid,
                                    now=ts,
                                )
                            # Fresh pod: reset the blocked-idle clock so its
                            # bootstrap window (4-6 min) is not eaten by a fuse
                            # armed before it existed.
                            self._blocked_pending_since = None
                            if _is_pose_capable_gpu(used_gpu):
                                self._pose_wait_since = None
                                self._last_pose_wait_telemetry_ts = None
                            self._log(
                                f"SPAWNED pod id={pid} gpu='{used_gpu}' label='{used_label}' "
                                f"costPerHr=${spawned_pod.get('costPerHr')} "
                                f"pending_jobs={len(pending)} bursts={pending_bursts} "
                                f"target_pods={target_pods} "
                                f"types={[j.get('job_type') for j in pending[:5]]}"
                            )
                            summary["action"] = f"spawned:{pid}"
                            summary["spawned_gpu"] = used_gpu
                            summary["gpu_label"] = used_label
                            summary["tiers_tried"] = tiers_tried
                            summary["tiers_skipped_cooldown"] = tiers_skipped_cooldown
                            summary["pods"] = len(self._managed_pods)
                        elif skip_4090_fallback:
                            tiers_desc = ", ".join(
                                f"{gpu_label_for_type(g)}={tier_status.get(g, 'not_tried')}"
                                for g in POSE_GPU_LADDER
                            )
                            self._last_error = f"Pose GPU tiers unavailable ({tiers_desc})"
                            self._log(
                                f"WARN pose GPU ladder exhausted ({tiers_desc}); "
                                f"skipping {GPU_4090} fallback — leaving pose jobs queued to retry "
                                f"(pending_jobs={len(pending)} types={[j.get('job_type') for j in pending[:5]]})"
                            )
                            summary["action"] = "waiting_l40"
                            summary["waiting_gpu"] = GPU_L40
                            summary["waiting_tiers"] = dict(tier_status)
                            summary["tiers_tried"] = tiers_tried
                            summary["tiers_skipped_cooldown"] = tiers_skipped_cooldown
                            self._emit_pose_wait_telemetry_if_due(
                                ts=ts,
                                pose_job_count=len(pose_jobs),
                                tier_status=tier_status,
                                summary=summary,
                            )
                        elif last_exc is not None:
                            raise last_exc
                        elif tiers_skipped_cooldown and not tiers_tried:
                            # 2026-12-08 deadlock fix: when the ladder is exhausted by
                            # cooldowns, pods whose workers already exited (post_job_exit)
                            # would otherwise block spawning forever — queued jobs +
                            # stale-heartbeat zombies = self-starvation loop. Apply the
                            # same J hard-fuse rule here (respecting bootstrap grace so
                            # a newly-booting pod is never killed mid-bootstrap).
                            fresh_subjects_cd = self.fresh_heartbeat_subjects(now=ts)
                            hb_ages_cd = {k: round(ts - v, 1) for k, v in list(self._heartbeats.items())}
                            if not fresh_subjects_cd and self._managed_pods:
                                fuse_reason_cd = (
                                    f"last heartbeat {max(hb_ages_cd.values()):.0f}s ago"
                                    if hb_ages_cd
                                    else "no heartbeats recorded"
                                )
                                killable_cd, skipped_cd = self._partition_pods_for_hard_fuse(
                                    list(self._managed_pods.values()),
                                    ts=ts,
                                    fuse_reason=fuse_reason_cd,
                                    context="ladder-cooldown",
                                )
                                if skipped_cd:
                                    summary["bootstrap_grace_skipped"] = [mp.pod_id for mp in skipped_cd]
                                if killable_cd:
                                    self._log(
                                        f"HARD FUSE expired during ladder cooldown ({fuse_reason_cd}); "
                                        f"terminating {len(killable_cd)} zombie pod(s) to unblock queued jobs"
                                    )
                                    for mp in killable_cd:
                                        pid = mp.pod_id
                                        try:
                                            _terminate_runpod_worker(self.cfg.runpod_api_key, pid)
                                            self._managed_pods.pop(pid, None)
                                            self._bootstrap_grace_logged.discard(pid)
                                            self._log(
                                                f"TERMINATED zombie pod id={pid} (ladder-cooldown fuse: {fuse_reason_cd})"
                                            )
                                        except Exception as term_exc:
                                            self._log(f"WARN podTerminate({pid}) failed: {term_exc}")
                                    self._last_spawn_ts = 0.0
                            summary["action"] = "waiting_gpu_cooldown"
                            summary["waiting_tiers"] = dict(tier_status)
                            summary["tiers_skipped_cooldown"] = tiers_skipped_cooldown
                    finally:
                        if lease_held and not did_spawn and callable(release_lease):
                            release_lease(self._instance_id)
                            self._log(
                                "yielded distributed spawn lease after spawn failure "
                                f"(tiers_tried={[gpu_label_for_type(g) for g in tiers_tried]})"
                            )
                return summary

            # No pending jobs: reset pose-wait telemetry & stale-refusal tracker
            self._pose_wait_since = None
            self._last_pose_wait_telemetry_ts = None
            self._stale_spawn_refused_key = None

            # 4. Scale TO ZERO when global queue (pending + running) is empty >= idle_terminate_sec
            if len(active) > 0 or pending:
                self._queue_empty_since = None
                # Real running jobs ARE job activity (refresh linger clock so a
                # multi-minute batch still gets its full 180s post-job linger and
                # never expires immediately on completion). App keep-alive pings
                # still NEVER refresh the linger clock.
                if any(
                    str(j.get("status") or "").strip().lower() == "running"
                    for j in (active or [])
                ):
                    self._last_job_activity_ts = max(self._last_job_activity_ts, ts)
                return summary

            if not self._managed_pods:
                self._queue_empty_since = None
                if expired_ids:
                    summary["action"] = "expired_stale_jobs"
                return summary

            # J directive 2026-12-24 (supersedes 2026-12-07 keep-alive): pods ALWAYS
            # terminate themselves when idle. Excess pods (all but the newest) go
            # immediately. The LAST pod may stay warm for LAST_POD_LINGER_SEC (180s)
            # after the most recent job, absorbing bursts without a model reload;
            # after that it terminates itself too — no pod is immortal.
            LAST_POD_LINGER_SEC = 180.0
            ordered_pods = sorted(
                self._managed_pods.values(), key=lambda mp: mp.spawned_at, reverse=True
            )
            last_pod = ordered_pods[0] if ordered_pods else None
            excess = ordered_pods[1:]

            # Effective last activity = newest of local activity clock, last_pod's
            # fixed creation time (prevents peer-adopted 1s-old pods from instant
            # linger-kill), and newest real DB worker progress (syncs post-job
            # linger across paired engines). Heartbeats NEVER advance this clock.
            effective_activity_ts = self._last_job_activity_ts
            if last_pod is not None:
                effective_activity_ts = max(
                    effective_activity_ts, self._pod_created_at(last_pod)
                )
            _latest_linger_fn = getattr(self.store, "get_latest_worker_progress_ts", None)
            if callable(_latest_linger_fn):
                try:
                    _lw_ts = _latest_linger_fn()
                    if _lw_ts is not None:
                        effective_activity_ts = max(effective_activity_ts, float(_lw_ts))
                except Exception:
                    pass
            linger_expired = (ts - effective_activity_ts) >= LAST_POD_LINGER_SEC

            # Hard fuse stays as the zombie breaker: stale heartbeats kill pods
            # past the bootstrap grace window regardless of the linger window.
            fresh_subjects = self.fresh_heartbeat_subjects(now=ts)
            hb_ages = {k: round(ts - v, 1) for k, v in list(self._heartbeats.items())}
            fuse_reason = (
                f"last heartbeat {max(hb_ages.values()):.0f}s ago"
                if hb_ages
                else "no heartbeats recorded"
            )
            hard_fuse = not fresh_subjects
            summary["keepalive_protected"] = False

            def _kill_pods(pods: List[ManagedPod], reason: str) -> List[str]:
                terminated_ids: List[str] = []
                for mp in pods:
                    pid = mp.pod_id
                    try:
                        _terminate_runpod_worker(self.cfg.runpod_api_key, pid)
                        self._managed_pods.pop(pid, None)
                        self._bootstrap_grace_logged.discard(pid)
                        terminated_ids.append(pid)
                        self._log(f"TERMINATED pod id={pid} ({reason})")
                    except Exception as term_exc:
                        self._log(f"WARN podTerminate({pid}) failed: {term_exc}")
                return terminated_ids

            if hard_fuse:
                killable, skipped_grace = self._partition_pods_for_hard_fuse(
                    list(self._managed_pods.values()),
                    ts=ts,
                    fuse_reason=fuse_reason,
                )
                terminated_ids: List[str] = []
                if killable:
                    self._log(
                        f"HARD FUSE expired ({fuse_reason}); terminating {len(killable)} pod(s)"
                    )
                    terminated_ids = _kill_pods(killable, f"hard fuse: {fuse_reason}")
                    self._queue_empty_since = None
                if skipped_grace:
                    summary["bootstrap_grace_skipped"] = [mp.pod_id for mp in skipped_grace]
                if terminated_ids:
                    summary["action"] = f"terminated:{','.join(terminated_ids)}"
                elif skipped_grace:
                    summary["action"] = "hard_fuse_bootstrap_grace"
                else:
                    summary["action"] = "noop"
                summary["pods"] = len(self._managed_pods)
                return summary

            # Excess pods die NOW (queue empty, they are not the last pod).
            terminated_ids = _kill_pods(excess, "idle excess pod (queue empty)") if excess else []

            # Last pod: linger 180s post-job, then self-terminate.
            if last_pod is not None and linger_expired:
                terminated_ids += _kill_pods([last_pod], "last-pod linger expired (180s post-job)")
                self._queue_empty_since = None

            if terminated_ids:
                summary["action"] = f"terminated:{','.join(terminated_ids)}"
            elif last_pod is not None and not linger_expired:
                summary["action"] = "last_pod_lingering"
            else:
                summary["action"] = "noop"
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
        now = time.time()
        idle_sec = round(now - self._queue_empty_since, 1) if self._queue_empty_since else 0.0
        fresh_hb = self.fresh_heartbeat_subjects(now=now)
        return {
            "enabled": self.enabled,
            "max_pods": self.cfg.autoscaler_max_pods,
            "poll_sec": self.cfg.autoscaler_poll_sec,
            "idle_terminate_sec": self.cfg.autoscaler_idle_terminate_sec,
            "bootstrap_grace_sec": self._bootstrap_grace_sec(),
            "heartbeat_fresh_sec": self.cfg.autoscaler_heartbeat_fresh_sec,
            "prewarm_release_guard_sec": self._prewarm_release_guard_sec(),
            "pipeline_stall_kill_sec": self._pipeline_stall_kill_sec(),
            "stale_job_expiry_sec": self._stale_job_expiry_sec(),
            "active_heartbeats": len(fresh_hb),
            "keepalive_protected": len(fresh_hb) > 0,
            "queue_empty_sec": idle_sec,
            "pose_wait_sec": round(now - self._pose_wait_since, 1) if self._pose_wait_since else 0.0,
            "gpu_supply_cooldowns": {
                gpu_label_for_type(g): round(self.gpu_cooldown_remaining_sec(g, now=now), 1)
                for g in list(self._gpu_supply_failures.keys())
                if self.is_gpu_in_cooldown(g, now=now)
            },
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
