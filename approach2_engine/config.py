"""Runtime environment configuration for the Approach 2 Engine Server.

All secrets/credentials are read strictly from environment variables at runtime.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ENGINE_VERSION: str = "a2-v2.0"
DEFAULT_WORKER_BUNDLE_URL: str = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/worker/a2_worker_bundle_v47.zip"
)
# J 2026-12-04: persistent RunPod network volume carrying the model-weight caches
# (HF/torch/insightface checkpoints) across pod boots — kills the 6-33min cold-boot
# re-download penalty. Volume lives in EU-RO-1 (where 4090s have been spawning).
DEFAULT_NETWORK_VOLUME_ID: str = "z1h1yodfa4"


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
    autoscaler_poll_sec: int = 15
    autoscaler_idle_terminate_sec: int = 60
    autoscaler_max_pods: int = 2
    # Prewarmed pods (POST /v2/prewarm, no pending jobs) are protected from the
    # idle terminator until this age so the ~4-6min bootstrap can complete and
    # still be warm when the user's first job lands.
    autoscaler_prewarm_grace_sec: int = 480


def load_engine_config() -> EngineConfig:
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
        autoscaler_poll_sec=max(5, int(os.environ.get("AUTOSCALER_POLL_SEC", "15"))),
        autoscaler_idle_terminate_sec=max(30, int(os.environ.get("AUTOSCALER_IDLE_TERMINATE_SEC", "60"))),
        autoscaler_max_pods=max(1, min(2, int(os.environ.get("AUTOSCALER_MAX_PODS", "2")))),
        autoscaler_prewarm_grace_sec=max(180, int(os.environ.get("AUTOSCALER_PREWARM_GRACE_SEC", "480"))),
    )
