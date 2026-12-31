"""Runtime environment configuration for the Approach 2 Engine Server.

All secrets/credentials are read strictly from environment variables at runtime.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ENGINE_VERSION: str = "a2-v2.0"
DEFAULT_WORKER_BUNDLE_URL: str = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/worker/a2_worker_bundle_v110.zip"
)
# J 2026-12-04: persistent RunPod network volume carrying the model-weight caches
# (HF/torch/insightface checkpoints) across pod boots — kills the 6-33min cold-boot
# re-download penalty. Volume lives in EU-RO-1 (where 4090s have been spawning).
DEFAULT_NETWORK_VOLUME_ID: str = "z1h1yodfa4"
DEFAULT_ENGINE_PUBLIC_URL: str = "https://ai-wardrobe-approach2-engine.fly.dev"
DEFAULT_R2_BUCKET: str = "ai-wardrobe"


@dataclass(frozen=True)
class EngineConfig:
    supabase_url: str
    supabase_service_key: str
    gemini_api_key: str
    vlm_provider: str  # 'gemini' | 'local_qwen25vl'
    engine_version: str = ENGINE_VERSION
    port: int = 8080
    runpod_api_key: str = ""
    worker_bundle_url: str = DEFAULT_WORKER_BUNDLE_URL
    network_volume_id: str = DEFAULT_NETWORK_VOLUME_ID
    engine_public_url: str = DEFAULT_ENGINE_PUBLIC_URL
    autoscaler_poll_sec: int = 15
    autoscaler_idle_terminate_sec: int = 60
    # J directive 2026-12-26: if pending jobs hold NO running work for this
    # long (e.g. stuck behind GPU-supply cooldowns), idle pods terminate —
    # blocked jobs are not work; pods must not burn waiting on them.
    autoscaler_blocked_idle_terminate_sec: int = 600
    # J directive 2026-12-27 04:03 (incident: worker idled ~5h, $0 output):
    # DB-truth watchdog — pending jobs + no job-row progress anywhere for this
    # long => pipeline provably dead => kill all pods. Immune to app
    # keep-alives, GPU cooldowns, and prewarm status. Also shared as the
    # pre-spawn freshness window (2026-12-27 stale-burst respawn-loop fix).
    autoscaler_pipeline_stall_kill_sec: int = 900
    # J directive 2026-12-27 16:31 EST (stale-burst respawn-loop fix):
    # Pending jobs with zero DB progress (`updated_at` untouched) beyond this
    # threshold (default 2h) are auto-expired (`status='failed'`) so dead
    # batches can never linger or re-trigger spawns hours later.
    autoscaler_stale_job_expiry_sec: int = 7200
    autoscaler_max_pods: int = 2
    # Prewarmed pods (POST /v2/prewarm, no pending jobs) are protected from the
    # idle terminator until this age so the ~4-6min bootstrap can complete and
    # still be warm when the user's first job lands.
    autoscaler_prewarm_grace_sec: int = 480
    # Bootstrap grace window on the heartbeat hard fuse (2026-12-27): pods whose
    # age since creation is < this window (~8 min; models load in 4-6 min) are
    # skipped rather than killed by heartbeat staleness alone. Stale AND past
    # grace -> kill. Does NOT exempt compliance, blocked-idle (10m), or stall (15m).
    autoscaler_bootstrap_grace_sec: int = 480
    # J directive 2026-12-07: hard 2-minute keep-alive fuse. The freshness window
    # IS the kill deadline: once no fresh heartbeat remains, managed pods terminate
    # in the same reconcile tick — no stacking with idle_terminate or prewarm grace.
    autoscaler_heartbeat_fresh_sec: int = 120
    # Guard window (2026-12-27 D1 fix): ignore spurious /v2/prewarm/release calls
    # arriving within N seconds of a /v2/prewarm ping or spawn (prevents transient
    # iOS AppState bounces / out-of-order release calls from disarming a brand-new pod).
    autoscaler_prewarm_release_guard_sec: int = 15
    # Per-GPU SUPPLY_CONSTRAINT backoff cooldown (seconds) before re-probing a dry tier.
    autoscaler_gpu_cooldown_sec: int = 600
    # Emit pose wait telemetry log once pose jobs stay queued past this threshold (seconds).
    autoscaler_pose_wait_telemetry_sec: int = 300
    # Spec §5: async digitize admission default ON for staged engine version.
    async_digitize_admission: bool = True
    # Storage GC (J directive 2026-12-23, weekly sweep).
    gc_enabled: bool = True
    gc_interval_sec: int = 7 * 24 * 3600
    gc_pod_log_retention_days: int = 7
    gc_terminal_job_retention_days: int = 14
    gc_terminal_job_retention_sec: int = 1800
    gc_terminal_job_sweep_sec: int = 300
    gc_orphan_grace_sec: int = 48 * 3600
    gc_render_cache_ttl_days: int = 30
    gc_max_deletes_per_sweep: int = 2000
    # Cloudflare R2 object storage (private bucket `ai-wardrobe`; DB stays on Supabase).
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket: str = DEFAULT_R2_BUCKET


def load_engine_config() -> EngineConfig:
    async_flag = os.environ.get("APPROACH2_ASYNC_DIGITIZE_ADMISSION", "1").strip().lower()
    return EngineConfig(
        supabase_url=os.environ.get("SUPABASE_URL", "").strip(),
        supabase_service_key=(
            os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
            or os.environ.get("SUPABASE_KEY", "").strip()
        ),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
        vlm_provider=os.environ.get("VLM_PROVIDER", "local_qwen25vl").strip(),
        engine_version=os.environ.get("APPROACH2_ENGINE_VERSION", ENGINE_VERSION).strip(),
        port=int(os.environ.get("PORT", "8080")),
        runpod_api_key=os.environ.get("RUNPOD_API_KEY", "").strip(),
        worker_bundle_url=os.environ.get("BUNDLE_URL", DEFAULT_WORKER_BUNDLE_URL).strip(),
        engine_public_url=(
            os.environ.get("APPROACH2_ENGINE_URL", "").strip()
            or os.environ.get("ENGINE_URL", "").strip()
            or DEFAULT_ENGINE_PUBLIC_URL
        ),
        autoscaler_poll_sec=max(5, int(os.environ.get("AUTOSCALER_POLL_SEC", "15"))),
        autoscaler_idle_terminate_sec=max(30, int(os.environ.get("AUTOSCALER_IDLE_TERMINATE_SEC", "60"))),
        autoscaler_blocked_idle_terminate_sec=max(
            60, int(os.environ.get("AUTOSCALER_BLOCKED_IDLE_TERMINATE_SEC", "600"))
        ),
        autoscaler_pipeline_stall_kill_sec=max(
            120, int(os.environ.get("AUTOSCALER_PIPELINE_STALL_KILL_SEC", "900"))
        ),
        autoscaler_stale_job_expiry_sec=max(
            60, int(os.environ.get("AUTOSCALER_STALE_JOB_EXPIRY_SEC", "7200"))
        ),
        # J directive 2026-12-24: no hard 2-pod ceiling — autoscale to queue depth.
        # Default 20 acts as a runaway guardrail only; env-overridable.
        autoscaler_max_pods=max(1, int(os.environ.get("AUTOSCALER_MAX_PODS", "20"))),
        autoscaler_prewarm_grace_sec=max(180, int(os.environ.get("AUTOSCALER_PREWARM_GRACE_SEC", "480"))),
        autoscaler_bootstrap_grace_sec=max(60, int(os.environ.get("AUTOSCALER_BOOTSTRAP_GRACE_SEC", "480"))),
        autoscaler_heartbeat_fresh_sec=max(30, int(os.environ.get("AUTOSCALER_HEARTBEAT_FRESH_SEC", "120"))),
        autoscaler_prewarm_release_guard_sec=max(
            0, int(os.environ.get("AUTOSCALER_PREWARM_RELEASE_GUARD_SEC", "15"))
        ),
        autoscaler_gpu_cooldown_sec=max(0, int(os.environ.get("AUTOSCALER_GPU_COOLDOWN_SEC", "600"))),
        autoscaler_pose_wait_telemetry_sec=max(
            30, int(os.environ.get("AUTOSCALER_POSE_WAIT_TELEMETRY_SEC", "300"))
        ),
        async_digitize_admission=async_flag not in ("0", "false", "no", "off"),
        gc_enabled=os.environ.get("APPROACH2_GC_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off"),
        gc_interval_sec=max(3600, int(os.environ.get("APPROACH2_GC_INTERVAL_SEC", str(7 * 24 * 3600)))),
        gc_pod_log_retention_days=max(1, int(os.environ.get("APPROACH2_GC_POD_LOG_RETENTION_DAYS", "7"))),
        gc_terminal_job_retention_days=max(1, int(os.environ.get("APPROACH2_GC_TERMINAL_JOB_RETENTION_DAYS", "14"))),
        # J directive 2026-12-24: terminal job rows deleted from the DB shortly after
        # completion (chains + app queue observation get a 30 min window, then the row is gone).
        gc_terminal_job_retention_sec=max(60, int(os.environ.get("APPROACH2_GC_TERMINAL_JOB_RETENTION_SEC", "1800"))),
        gc_terminal_job_sweep_sec=max(60, int(os.environ.get("APPROACH2_GC_TERMINAL_JOB_SWEEP_SEC", "300"))),
        gc_orphan_grace_sec=max(3600, int(os.environ.get("APPROACH2_GC_ORPHAN_GRACE_SEC", str(48 * 3600)))),
        gc_render_cache_ttl_days=max(1, int(os.environ.get("APPROACH2_GC_RENDER_CACHE_TTL_DAYS", "30"))),
        gc_max_deletes_per_sweep=max(100, int(os.environ.get("APPROACH2_GC_MAX_DELETES", "2000"))),
        r2_account_id=os.environ.get("R2_ACCOUNT_ID", "").strip().strip('"').strip("'"),
        r2_access_key_id=os.environ.get("R2_ACCESS_KEY_ID", "").strip().strip('"').strip("'"),
        r2_secret_access_key=os.environ.get("R2_SECRET_ACCESS_KEY", "").strip().strip('"').strip("'"),
        r2_bucket=(os.environ.get("R2_BUCKET", DEFAULT_R2_BUCKET).strip().strip('"').strip("'") or DEFAULT_R2_BUCKET),
    )
