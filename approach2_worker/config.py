"""Configuration, exact V2 §2 model IDs, Drive cache setup, and QA thresholds.

All secrets/credentials are read exclusively from environment variables at runtime.
Zero training code; off-the-shelf open weights only (Phase 1).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

# --- Google Drive Persistent Weight Cache (V2 §5B) ---
DEFAULT_DRIVE_CACHE_DIR = "/content/drive/MyDrive/ai-wardrobe-a2-cache"

WORKER_BUNDLE_VERSION = "v111"
DEFAULT_STORAGE_BUCKET = "approach2-artifacts"
DEFAULT_R2_BUCKET = "ai-wardrobe"
DEFAULT_ENGINE_URL = "https://ai-wardrobe-approach2-engine.fly.dev"
FLATLAY_SKIP_NORMALIZE_CONFIDENCE: float = 0.90

# --- Colab L4 (24.0 GB GDDR6) Hard VRAM Ceiling (V2 §5B & §7A) ---
# APPROACH2_PEAK_VRAM_GB / APPROACH2_TOTAL_VRAM_GB raise the ceiling on larger
# GPUs (e.g. A100-80GB unquantized bf16 oracle runs). Manager clamps to device.
L4_TOTAL_VRAM_GB: float = float(os.environ.get("APPROACH2_TOTAL_VRAM_GB", "24.0"))
PEAK_VRAM_LIMIT_GB: float = float(os.environ.get("APPROACH2_PEAK_VRAM_GB", "21.5"))

# --- Supabase Polling Intervals (V2 §5B) ---
ACTIVE_POLL_SECONDS: float = 2.0
IDLE_POLL_SECONDS: float = 10.0
ACTIVE_BURST_WINDOW_SECONDS: float = 120.0
# J directive 2026-12-03: worker self-exits this many seconds after its last
# job completes with no further work; container exit stops pod billing.
# J directive 2026-12-23: linger raised 60s -> 120s (pod lives max ~2min after
# its last job, then exits and RunPod self-terminates it).
POST_JOB_EXIT_SECONDS: float = 120.0
DEFAULT_STALE_JOB_MINUTES: int = 20

# --- Exact Off-the-Shelf Model IDs from V2 §2 & §4 ---
MODEL_IDS: Dict[str, str] = {
    # Track 1 Primary — Unified Multi-Reference DiT (Apache-2.0)
    "track1_qwen": "Qwen/Qwen-Image-Edit-2511",
    "track1_qwen_lightning_lora": "lightx2v/Qwen-Image-Edit-2511-Lightning",
    "track1_flux2_klein": "black-forest-labs/FLUX.2-klein-4B",
    # Track 2 Backup DAG — Single-Pass VTON (PoC & Commercial)
    "track2_fitdit": "BoyuanJiang/FitDiT",
    "track2_catvton": "zhengchong/CatVTON",
    "track2_fashn15": "fashn-AI/fashn-vton-1.5",
    # Perception & QA Suite (Self-Hosted on Colab L4)
    "birefnet": "ZhengPeng7/BiRefNet",
    "dwpose": "yzd-v/DWPose",
    "segformer_clothes": "mattmdjaga/segformer_b2_clothes",
    "fashn_human_parser": "fashn-ai/fashn-human-parser",
    "arcface_onnx": "buffalo_l",
    # Non-Synthetic VLM Fallback (Apache-2.0, 4-bit)
    "vlm_qwen25vl": "Qwen/Qwen2.5-VL-7B-Instruct",
}

# Estimated steady / peak VRAM footprints on L4 (GB) from V2 §7A
MODEL_VRAM_BUDGET_GB: Dict[str, float] = {
    "perception": 3.5,
    "track1_qwen": 14.5,
    "track1_flux2_klein": 12.5,
    "track2_fitdit": 15.5,
    "track2_catvton": 10.0,
    "track2_fashn15": 9.5,
    "vlm_qwen25vl": 9.0,
}

# --- Mandatory Inter-Pass QA Gate Thresholds (V2 §3B) ---
IP1_MIN_ARCFACE_COSINE: float = 0.65
IP1_MAX_KEYPOINT_DRIFT_PCT: float = 1.5
IP2_MIN_PROTECTED_PSNR_DB: float = 38.0
IP2_MAX_PROTECTED_L1: float = 0.015
IP3_MAX_METRIC_BOUNDARY_ERR_PCT: float = 4.0
IP3_MAX_SEAM_HALO_SCORE: float = 0.35

# --- Shoes Layer Post-Pass QA Thresholds (docs/SHOE-LAYER-SPEC.md P2) ---
SHOES_QA_BOTTOM_BAND_FRACTION: float = 0.20
SHOES_QA_FLOOR_TOLERANCE_FRACTION: float = 0.02

# Default working synthesis resolution on L4 (V2 §6 A2-5)
DEFAULT_RENDER_WIDTH: int = 768
DEFAULT_RENDER_HEIGHT: int = 1024


@dataclass(frozen=True)
class WorkerConfig:
    cache_dir: Path
    supabase_url: str
    supabase_service_key: str
    storage_bucket: str = DEFAULT_STORAGE_BUCKET
    engine_url: str = ""
    active_poll_sec: float = ACTIVE_POLL_SECONDS
    idle_poll_sec: float = IDLE_POLL_SECONDS
    burst_window_sec: float = ACTIVE_BURST_WINDOW_SECONDS
    post_job_exit_sec: float = POST_JOB_EXIT_SECONDS
    stale_job_minutes: int = DEFAULT_STALE_JOB_MINUTES
    peak_vram_limit_gb: float = PEAK_VRAM_LIMIT_GB
    synthetic_mode: bool = False
    vlm_provider: str = "local_qwen25vl"
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket: str = DEFAULT_R2_BUCKET


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists()


def configure_torch_alloc_env() -> None:
    """Allocator tuning BEFORE torch/CUDA init: expandable segments kill the
    fragmentation OOMs seen on 15GB T4 during multi-ref conditioning."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def configure_drive_cache(cache_dir: str | Path | None = None) -> Path:
    """Configure model caches.

    Drive FUSE writes large safetensors unreliably ("header too large"
    corruption seen twice on Colab). HF hub downloads run on local Colab
    disk (fast, FUSE-free); only the SMALL dirs (onnx, runs) persist to
    Drive. Big HF snapshots are re-pulled per session (~3 min at 520MB/s)
    which is cheaper than debugging corrupt Drive snapshots.
    Override with APPROACH2_LOCAL_HF=never to force the legacy Drive cache.
    """
    chosen = Path(
        cache_dir
        or os.environ.get("APPROACH2_CACHE_DIR")
        or (DEFAULT_DRIVE_CACHE_DIR if is_colab() else "/tmp/ai-wardrobe-a2-cache")
    )
    chosen.mkdir(parents=True, exist_ok=True)

    local_hf = (
        is_colab()
        and os.environ.get("APPROACH2_LOCAL_HF", "always") != "never"
    )
    if local_hf:
        hf_home = Path("/content/hf-local")
        hub_cache = hf_home / "hub"
        torch_home = Path("/content/torch-local")
    else:
        hf_home = chosen / "huggingface"
        hub_cache = hf_home / "hub"
        torch_home = chosen / "torch"
    onnx_home = chosen / "onnx"
    runs_dir = chosen / "runs"

    for p in (hf_home, hub_cache, torch_home, onnx_home, runs_dir):
        p.mkdir(parents=True, exist_ok=True)

    os.environ["APPROACH2_CACHE_DIR"] = str(chosen)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["INSIGHTFACE_HOME"] = str(onnx_home)
    return chosen


def load_worker_config(
    *,
    cache_dir: str | None = None,
    active_poll_sec: float = ACTIVE_POLL_SECONDS,
    idle_poll_sec: float = IDLE_POLL_SECONDS,
    post_job_exit_sec: float = POST_JOB_EXIT_SECONDS,
    synthetic_mode: bool = False,
) -> WorkerConfig:
    resolved_cache = configure_drive_cache(cache_dir)
    supabase_url = os.environ.get("SUPABASE_URL", "").strip()
    supabase_key = (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.environ.get("SUPABASE_KEY", "").strip()
    )
    bucket = os.environ.get("APPROACH2_STORAGE_BUCKET", DEFAULT_STORAGE_BUCKET).strip()
    engine_url = (
        os.environ.get("APPROACH2_ENGINE_URL", "").strip()
        or os.environ.get("ENGINE_URL", "").strip()
        or DEFAULT_ENGINE_URL
    )
    vlm_provider = os.environ.get("VLM_PROVIDER", "local_qwen25vl").strip()
    r2_account_id = os.environ.get("R2_ACCOUNT_ID", "").strip().strip('"').strip("'")
    r2_access_key_id = os.environ.get("R2_ACCESS_KEY_ID", "").strip().strip('"').strip("'")
    r2_secret_access_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip().strip('"').strip("'")
    r2_bucket = (os.environ.get("R2_BUCKET", DEFAULT_R2_BUCKET).strip().strip('"').strip("'") or DEFAULT_R2_BUCKET)
    return WorkerConfig(
        cache_dir=resolved_cache,
        supabase_url=supabase_url,
        supabase_service_key=supabase_key,
        storage_bucket=bucket or DEFAULT_STORAGE_BUCKET,
        engine_url=engine_url,
        active_poll_sec=active_poll_sec,
        idle_poll_sec=idle_poll_sec,
        post_job_exit_sec=post_job_exit_sec,
        synthetic_mode=synthetic_mode,
        vlm_provider=vlm_provider,
        r2_account_id=r2_account_id,
        r2_access_key_id=r2_access_key_id,
        r2_secret_access_key=r2_secret_access_key,
        r2_bucket=r2_bucket,
    )
