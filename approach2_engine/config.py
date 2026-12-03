"""Runtime environment configuration for the Approach 2 Engine Server.

All secrets/credentials are read strictly from environment variables at runtime.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ENGINE_VERSION: str = "a2-v2.0"


@dataclass(frozen=True)
class EngineConfig:
    supabase_url: str
    supabase_service_key: str
    gemini_api_key: str
    vlm_provider: str  # 'gemini' | 'local_qwen25vl'
    engine_version: str = ENGINE_VERSION
    port: int = 8080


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
    )
