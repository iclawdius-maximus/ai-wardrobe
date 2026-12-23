"""Headless Colab L4 GPU Worker Daemon for Approach 2 V2 (`approach2_jobs`).

Mirrors `spike/worker.py` operational pattern with V2 upgrades:
  - Google Drive weight cache at `/content/drive/MyDrive/ai-wardrobe-a2-cache/`
  - Adaptive Supabase polling: 2s active burst while jobs are hot, backing off to 10s idle
  - VRAM residency & eviction manager enforcing <= 21.5 GB peak on 24 GB L4
  - Per-job engine track selection:
      * `track1_qwen` (Qwen-Image-Edit-2511 NF4 + Lightning 8-step)
      * `track1_flux2_klein` (FLUX.2 klein 4B)
      * `track2_dag` / `track2_dag_fitdit` / `track2_dag_catvton` / `track2_dag_fashn15`
      * `auto` (defaults to `track1_qwen`)

Usage (on Colab L4):
    python -u -m approach2_worker.worker --active-poll 2 --idle-poll 10

Dry-run plumbing check (zero GPU weights):
    python -u -m approach2_worker.worker --once --synthetic
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import errno
import io
import os
import re
import signal
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import requests

from .config import (
    ACTIVE_POLL_SECONDS,
    FLATLAY_SKIP_NORMALIZE_CONFIDENCE,
    IDLE_POLL_SECONDS,
    POST_JOB_EXIT_SECONDS,
    IP1_MIN_ARCFACE_COSINE,
    WORKER_BUNDLE_VERSION,
    WorkerConfig,
    configure_torch_alloc_env,
    load_worker_config,
)

# Allocator env MUST be set before torch initializes CUDA anywhere in imports.
configure_torch_alloc_env()
# Prevent transformers 5.x from fetching untrusted remote hub kernels (rate-limit/trust crashes).
os.environ.setdefault("USE_HUB_KERNELS", "0")
# Defense in depth: disable hf-xet chunk reconstruction (trips RunPod mfs disk quota / os error 122).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
from .inter_pass_qa import cosine_similarity
from .metric_fit_guide import filter_fit_deltas_for_layers
from .alpha_repair import sanitize_garment_cutout
from .perception import PerceptionSuite, pose_distinctness_diff
from .poses import (
    NEUTRAL_POSE_ID,
    POSE_BODY_HEIGHT_TOLERANCE_PCT,
    POSE_MAX_SEED_RETRIES,
    POSE_MIN_DISTINCTNESS_DIFF,
    POSE_RETRY_SEED_OFFSET,
    get_pose_spec,
    is_neutral_pose,
    normalize_pose_id,
    pose_avatar_storage_path,
    pose_layer_storage_path,
)
from .supabase_client import Approach2SupabaseClient, subject_id_from_avatar_id
from .photo_polish import (
    polish_photo_l1,
    identity_cosine,
    composite_face_preserve,
    skin_texture_check,
    composite_skin_preserve,
    body_drift_metrics,
    body_drift_fail,
)
from .photo_polish import calibrate_identity
from .track1_synth import (
    POSE_REQUIRES_L40_ERROR,
    POSE_TRACK1_DEFAULT_LIGHTNING_SCHEDULER,
    POSE_TRACK1_DEFAULT_QUANT_MODE,
    PoseRequiresL40Error,
    Track1Flux2KleinEngine,
    Track1QwenEngine,
    default_pose_quant_mode_for_gpu,
)
from .track2_dag import (
    ENGINE_FITDIT_UNSUPPORTED,
    LAYER_ASSET_ENGINE,
    EngineFitDiTUnsupportedError,
    Track2OcclusionDAG,
    compute_avatar_hash,
    compute_avatar_pose_cache_key,
    compute_context_hash,
    compute_layer_asset_cache_key,
    normalize_garment_photo_type,
    resolve_layer_garment_photo_type,
    resolve_layer_source_image_uri,
)
from .vlm_fallback import LocalQwenVLMFallback
from .vram_manager import VRAMResidencyManager

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    log(f"Received signal {signum}; shutting down after current job...")
    _STOP_REQUESTED = True


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] [a2-worker] {msg}", flush=True)


def _placeholder_rgb(width: int = 768, height: int = 1024, color: tuple = (220, 224, 230)) -> np.ndarray:
    return np.full((height, width, 3), color, dtype=np.uint8)


MISSING_AVATAR_ERROR = "avatar reference missing — cannot render"
IP4_HEAD_NOT_DETECTED_MAX_PX = 2.0
DEFAULT_DIGITIZE_STAGE_ESTIMATES: Dict[str, int] = {
    "upload_ack": 0,
    "pod_boot": 0,
    "cutout": 20,
    "measure": 15,
    "normalize": 20,
    "enrich": 3,
}
DEFAULT_AVATAR_STAGE_ESTIMATES: Dict[str, int] = {
    "upload_ack": 0,
    "pod_boot": 0,
    "cutout": 18,
    "measure": 12,
    "normalize": 0,
    "enrich": 3,
}


def is_cutout_edges_clean(rgba: np.ndarray) -> bool:
    """Heuristic check whether a garment RGBA cutout has clean separated edges."""
    if rgba.ndim != 3 or rgba.shape[2] < 4 or rgba.shape[0] < 4 or rgba.shape[1] < 4:
        return False
    alpha = rgba[:, :, 3]
    fg_frac = float(np.mean(alpha >= 128))
    if fg_frac < 0.03 or fg_frac > 0.97:
        return False
    border = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    border_clear_frac = float(np.mean(border < 128))
    return border_clear_frac >= 0.50


def _extract_garment_attributes(
    rgba: np.ndarray,
    *,
    slot: str,
    tag_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Lightweight CPU attribute enrichment (dominant color + parsed garment metadata)."""
    rgb = rgba[:, :, :3]
    if rgba.ndim == 3 and rgba.shape[2] >= 4:
        mask = rgba[:, :, 3] >= 128
        pixels = rgb[mask] if np.any(mask) else rgb.reshape(-1, 3)
    else:
        pixels = rgb.reshape(-1, 3)
    mean_rgb = pixels.mean(axis=0) if pixels.size > 0 else np.array([128.0, 128.0, 128.0])
    r, g, b = [int(np.clip(round(float(c)), 0, 255)) for c in mean_rgb[:3]]
    hex_color = f"#{r:02x}{g:02x}{b:02x}"
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    spread = max(r, g, b) - min(r, g, b)
    if spread < 20:
        if brightness > 210:
            color_family = "white"
        elif brightness < 55:
            color_family = "black"
        else:
            color_family = "neutral"
    elif r >= g and r >= b:
        color_family = "red" if (r - g) > 35 else "warm_neutral"
    elif b >= r and b >= g:
        color_family = "navy" if brightness < 90 else "blue"
    else:
        color_family = "green"
    return {
        "slot": slot,
        "dominant_color_hex": hex_color,
        "color_family": color_family,
        "size_label": tag_info.get("size_label"),
        "fabric_stretch": tag_info.get("fabric_stretch"),
        "specs_cm": tag_info.get("specs_cm") or {},
    }
DISK_QUOTA_ERROR_RE = re.compile(
    r"Disk quota exceeded|os error 122|Errno 122|File reconstruction error",
    re.IGNORECASE,
)


def is_disk_quota_error(exc: BaseException | str) -> bool:
    """Detect RunPod/mfs disk quota failures (errno 122 / hf-xet reconstruction IO errors)."""
    if isinstance(exc, str):
        return bool(DISK_QUOTA_ERROR_RE.search(exc))
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        err_no = getattr(cur, "errno", None)
        if err_no in (122, getattr(errno, "EDQUOT", 122)):
            return True
        if DISK_QUOTA_ERROR_RE.search(str(cur)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def capture_workspace_du_snapshot(root: str = "/workspace", max_chars: int = 600) -> str:
    """Capture a compact `du -sh <root>/*` snapshot for ops diagnosis (never raises)."""
    try:
        root_path = Path(root)
        if not root_path.exists():
            return f"{root}: missing"
        entries = sorted(str(p) for p in root_path.iterdir())
        if not entries:
            return f"{root}: empty"
        proc = subprocess.run(
            ["du", "-sh", *entries],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            err = (proc.stderr or "").strip()
            return err[:max_chars] if err else f"{root}: du returned no output"
        joined = "; ".join(lines)
        return joined[:max_chars]
    except Exception as exc:
        return f"{root}: du unavailable ({exc})"


def format_job_exception_patch(
    job_exc: BaseException,
    *,
    workspace_root: str = "/workspace",
) -> Dict[str, Any]:
    """Build the Supabase job failure patch; enrich disk quota & L40-floor errors."""
    if isinstance(job_exc, PoseRequiresL40Error):
        return {
            "status": "failed",
            "stage": "failed",
            "error": POSE_REQUIRES_L40_ERROR,
            "result": {
                "error_code": POSE_REQUIRES_L40_ERROR,
                "progress_message": str(job_exc),
            },
        }
    if isinstance(job_exc, EngineFitDiTUnsupportedError):
        return {
            "status": "failed",
            "stage": "failed",
            "error": ENGINE_FITDIT_UNSUPPORTED,
            "result": {
                "error_code": ENGINE_FITDIT_UNSUPPORTED,
                "progress_message": str(job_exc),
            },
        }
    base_err = f"{type(job_exc).__name__}: {job_exc}"
    if is_disk_quota_error(job_exc):
        du_snap = capture_workspace_du_snapshot(workspace_root)
        progress_msg = (
            f"DISK QUOTA exceeded on worker pod (os error 122) — "
            f"terminate/recreate pod or raise volumeInGb. du({workspace_root}/*): {du_snap}"
        )
        return {
            "status": "failed",
            "stage": "failed",
            "error": f"DISK QUOTA: {base_err} | du({workspace_root}/*): {du_snap}",
            "result": {
                "progress_message": progress_msg,
                "disk_quota_exceeded": True,
                "workspace_du": du_snap,
            },
        }
    return {
        "status": "failed",
        "stage": "failed",
        "error": base_err,
    }


def _load_image_rgb_strict(
    uri: Optional[str],
    supa: Optional[Approach2SupabaseClient],
) -> Optional[np.ndarray]:
    """Load an image strictly from URI or local path; NEVER returns a placeholder."""
    if not uri or not str(uri).strip():
        return None
    clean_uri = str(uri).strip()
    if clean_uri.startswith(("http://", "https://")):
        if supa is None:
            return None
        raw = supa.download_bytes(clean_uri)
        img = Image.open(io.BytesIO(raw))
        if img.mode == "RGBA":
            return np.array(img, dtype=np.uint8)
        return np.array(img.convert("RGB"), dtype=np.uint8)
    p = Path(clean_uri)
    if p.exists():
        img = Image.open(p)
        if img.mode == "RGBA":
            return np.array(img, dtype=np.uint8)
        return np.array(img.convert("RGB"), dtype=np.uint8)
    return None


def evaluate_qa_job_outcome(qa: Optional[Dict[str, Any]]) -> Tuple[str, Optional[str]]:
    """Decide job status ('complete' vs 'failed') and failure message from inter_pass_qa.

    Hard-fails when:
      - Face check AND head detection both fail:
          ip1_arcface < IP1_MIN_ARCFACE_COSINE (0.65) AND ip4_head_height_px <= 2.0
      - Or qa['passed'] is False with no soft-fail warnings recorded.

    Retried partial soft-failures remain 'complete' only when the face/head check passes.
    """
    if not qa:
        return "complete", None

    arcface = qa.get("ip1_arcface")
    head_h = qa.get("ip4_head_height_px")
    warnings = [str(w) for w in (qa.get("warnings") or []) if w]

    face_failed = isinstance(arcface, (int, float)) and float(arcface) < IP1_MIN_ARCFACE_COSINE
    head_missing = isinstance(head_h, (int, float)) and float(head_h) <= IP4_HEAD_NOT_DETECTED_MAX_PX

    if face_failed and head_missing:
        msg = (
            "; ".join(warnings)
            if warnings
            else (
                f"QA gate failed: face/head missing "
                f"(ip1_arcface={float(arcface):.3f} < {IP1_MIN_ARCFACE_COSINE}, "
                f"ip4_head_height_px={float(head_h):.1f} <= {IP4_HEAD_NOT_DETECTED_MAX_PX})"
            )
        )
        return "failed", msg

    if qa.get("passed") is False and not warnings:
        return "failed", "QA gate failed"

    return "complete", None


def scale_normalize_pose_height(
    posed_rgb: np.ndarray,
    current_height_px: float,
    target_height_px: float,
    bg_color: Tuple[int, int, int] = (238, 240, 243),
) -> np.ndarray:
    """Scale-normalize a posed studio twin so `body_height_px` stays within +/-2% of neutral."""
    if current_height_px <= 1.0 or target_height_px <= 1.0:
        return posed_rgb
    rel_delta = abs(current_height_px - target_height_px) / target_height_px
    if rel_delta <= POSE_BODY_HEIGHT_TOLERANCE_PCT:
        return posed_rgb
    h, w = posed_rgb.shape[:2]
    scale = float(target_height_px) / float(current_height_px)
    scale = max(0.5, min(2.0, scale))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = np.array(
        Image.fromarray(posed_rgb[:, :, :3].astype(np.uint8)).resize(
            (new_w, new_h), Image.LANCZOS
        ),
        dtype=np.uint8,
    )
    canvas = np.full((h, w, 3), bg_color, dtype=np.uint8)
    src_y0 = max(0, (new_h - h) // 2)
    src_x0 = max(0, (new_w - w) // 2)
    dst_y0 = max(0, (h - new_h) // 2)
    dst_x0 = max(0, (w - new_w) // 2)
    copy_h = min(h - dst_y0, new_h - src_y0)
    copy_w = min(w - dst_x0, new_w - src_x0)
    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = resized[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    return canvas


def _load_image_rgb(
    uri: Optional[str],
    supa: Optional[Approach2SupabaseClient],
    *,
    fallback_color: tuple = (220, 224, 230),
) -> np.ndarray:
    if not uri:
        return _placeholder_rgb(color=fallback_color)
    # v81 (J Part 3.1): EXIF orientation normalization. Phone photos carry
    # orientation tags; PIL applies them only via ImageOps.exif_transpose.
    from PIL import ImageOps  # type: ignore

    def _exif_fix(im: Image.Image) -> Image.Image:
        try:
            return ImageOps.exif_transpose(im)
        except Exception:
            return im

    if uri.startswith(("http://", "https://")) and supa is not None:
        raw = supa.download_bytes(uri)
        img = _exif_fix(Image.open(io.BytesIO(raw)))
        # PRESERVE RGBA: garment cutouts carry alpha that _flatten_rgba_on_white
        # composites onto white. Converting to RGB here silently discards the
        # mask and the compositing becomes a no-op (the mosaic root cause).
        if img.mode == "RGBA":
            return np.array(img, dtype=np.uint8)
        return np.array(img.convert("RGB"), dtype=np.uint8)
    p = Path(uri)
    if p.exists():
        img = _exif_fix(Image.open(p))
        if img.mode == "RGBA":
            return np.array(img, dtype=np.uint8)
        return np.array(img.convert("RGB"), dtype=np.uint8)
    return _placeholder_rgb(color=fallback_color)


class Approach2Worker:
    """Routes `approach2_jobs` rows across Perception, Track 1, Track 2 DAG, and VLM Fallback."""

    def __init__(
        self,
        config: WorkerConfig,
        supa: Optional[Approach2SupabaseClient] = None,
    ) -> None:
        self.config = config
        self.supa = supa
        self.bundle_version = WORKER_BUNDLE_VERSION
        self.vram = VRAMResidencyManager(peak_limit_gb=config.peak_vram_limit_gb)
        self.perception = PerceptionSuite(self.vram, synthetic_mode=config.synthetic_mode)
        self.track1_qwen = Track1QwenEngine(
            self.vram, self.perception, synthetic_mode=config.synthetic_mode
        )
        self.track1_flux2 = Track1Flux2KleinEngine(
            self.vram, self.perception, synthetic_mode=config.synthetic_mode
        )
        self.vlm_fallback = LocalQwenVLMFallback(self.vram, synthetic_mode=config.synthetic_mode)

    def _save_and_upload_png(self, rgb: np.ndarray, job_id: str, filename: str) -> str:
        run_dir = self.config.cache_dir / "runs" / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        local_path = run_dir / filename
        Image.fromarray(rgb).save(local_path, format="PNG")
        if self.supa is not None:
            return self.supa.upload_file(local_path, f"jobs/{job_id}/{filename}")
        return str(local_path)

    def _save_and_upload_png_at_path(
        self,
        rgb: np.ndarray,
        job_id: str,
        filename: str,
        remote_path: str,
    ) -> str:
        run_dir = self.config.cache_dir / "runs" / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        local_path = run_dir / filename
        Image.fromarray(rgb).save(local_path, format="PNG")
        if self.supa is not None:
            return self.supa.upload_file(local_path, remote_path)
        return str(local_path)

    def _emit_job_stage(
        self,
        job_id: str,
        stage: str,
        *,
        result_patch: Optional[Dict[str, Any]] = None,
        render_uri: Optional[str] = None,
    ) -> None:
        """Best-effort live stage write to Supabase `approach2_jobs` (never raises)."""
        if self.supa is None or not job_id:
            return
        patch: Dict[str, Any] = {"stage": stage}
        if render_uri is not None:
            patch["render_uri"] = render_uri
        if result_patch is not None:
            patch["result"] = result_patch
        try:
            self.supa.update_job(job_id, patch)
        except Exception as exc:
            log(f"WARN stage update ({stage}) failed for job={job_id}: {exc}")

    def _notify_engine_fanout_reconcile(
        self,
        *,
        job_id: str,
        job_type: str,
        subject_id: Optional[str] = None,
    ) -> bool:
        """B1 fire-and-forget post-completion hook to Engine POST /v2/fanout/reconcile."""
        if job_type not in ("avatar", "garment_digitize", "avatar_pose", "garment_pose_render"):
            return False
        engine_url = str(getattr(self.config, "engine_url", "") or "").strip().rstrip("/")
        if not engine_url:
            return False
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        svc_key = str(getattr(self.config, "supabase_service_key", "") or "").strip()
        if svc_key:
            headers["Authorization"] = f"Bearer {svc_key}"
        body: Dict[str, Any] = {"job_id": job_id}
        if subject_id:
            body["subject_id"] = subject_id
        try:
            resp = requests.post(
                f"{engine_url}/v2/fanout/reconcile",
                headers=headers,
                json=body,
                timeout=5,
            )
            return bool(resp.ok)
        except Exception as exc:
            log(f"WARN fanout reconcile hook failed for job={job_id}: {exc}")
            return False

    @staticmethod
    def _diffusers_supports_fitdit() -> bool:
        """Return True iff installed `diffusers` exposes `StableDiffusion3TryOnPipeline`."""
        try:
            import diffusers  # type: ignore
        except Exception:
            return False
        return getattr(diffusers, "StableDiffusion3TryOnPipeline", None) is not None

    def _select_track2_backend(self, engine_name: str, vton_provider: Optional[str] = None) -> str:
        prov = str(vton_provider or "").strip().lower()
        if prov in ("fashn", "fashn15", "fashn-vton-1.5"):
            return "fashn15"
        if prov == "catvton":
            return "catvton"
        if prov == "fitdit":
            return "fitdit"
        if engine_name in ("track2_dag_fashn15", "track2_vton", "track2_vton_fashn"):
            return "fashn15"
        if engine_name in ("track2_dag_catvton", "track2_vton_catvton"):
            return "catvton"
        if engine_name == "track2_dag_fitdit":
            return "fitdit"
        # Default for bare "track2_dag" would be "fitdit", which requires
        # diffusers.StableDiffusion3TryOnPipeline. Fall back to "fashn15" when unavailable.
        if not self._diffusers_supports_fitdit():
            log(
                f"WARN _select_track2_backend: engine={engine_name!r} default 'fitdit' unsupported "
                "(diffusers lacks StableDiffusion3TryOnPipeline); substituting 'fashn15'"
            )
            return "fashn15"
        return "fitdit"

    def process_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a single `approach2_jobs` record and return result payload."""
        job_id = str(job.get("id", "local_job"))
        job_type = str(job.get("job_type", "outfit_render"))
        payload = job.get("payload") or {}
        engine = str(payload.get("engine") or job.get("engine") or "track1_qwen")
        # Per-job precision steering for Track 1 A/B diagnosis.
        _prec = str(payload.get("precision") or "").strip().lower()
        if _prec:
            os.environ["APPROACH2_QWEN_PRECISION"] = _prec

        # Per-job H3/H4/H5 debug steering (v24) — lora_off_40step control run,
        # clean-prompt A/B, and raw-frame debug uploads.
        _dbg_flags = {
            "lora_off_40step": bool(payload.get("lora_off_40step")),
            "clean_prompt": bool(payload.get("clean_prompt")),
            "upload_debug_images": bool(payload.get("upload_debug_images")),
            "letterbox_refs": payload.get("letterbox_refs", True),
            "render_size": payload.get("render_size"),
            "ref_mode": payload.get("ref_mode"),
            "ref_scale": payload.get("ref_scale"),
            "fit_mode": payload.get("fit_mode"),
            "drape_mode": payload.get("drape_mode"),
            "quant_mode": payload.get("quant_mode"),
            "aspect_fix": bool(payload.get("aspect_fix")),
            "vertical_qa": payload.get("vertical_qa", True),
            "lightning_scheduler": bool(payload.get("lightning_scheduler")),
            "apply_lock_control": bool(
                payload.get("apply_lock_control") or payload.get("appply_lock_control")
            ),
        }
        # Pose jobs (`avatar_pose` and `garment_pose_render`) run Track1QwenEngine
        # directly (avatar re-posing, plus Track-1 slot/accessory passes inside
        # `garment_pose_render`). Defaulting to pod env `APPROACH2_QWEN_PRECISION=nf4`
        # without sensitive-layer skip-modules or the Lightning scheduler caused
        # full-body NF4 Van-Gogh/mosaic corruption (arcface 0.05-0.12). Apply the
        # repo's proven mosaic-free Track-1 steering (`int8` transformer with BF16
        # sensitive skip-modules + `lightning_scheduler=True`) unless explicitly
        # overridden in the job payload.
        if job_type in ("avatar_pose", "garment_pose_render"):
            _explicit_qm = str(payload.get("quant_mode") or "").strip().lower()
            _gpu_label = str(os.environ.get("GPU_LABEL") or "").strip()
            _pose_default_qm = default_pose_quant_mode_for_gpu(_gpu_label)
            if not _explicit_qm and not _prec:
                os.environ["APPROACH2_QWEN_PRECISION"] = _pose_default_qm
                _dbg_flags["quant_mode"] = _pose_default_qm
            elif _explicit_qm:
                os.environ["APPROACH2_QWEN_PRECISION"] = (
                    "int8" if _explicit_qm == "nf8" else _explicit_qm
                )
                _dbg_flags["quant_mode"] = _explicit_qm
            else:
                _dbg_flags["quant_mode"] = _prec
            if "lightning_scheduler" not in payload:
                _dbg_flags["lightning_scheduler"] = POSE_TRACK1_DEFAULT_LIGHTNING_SCHEDULER
            _dbg_flags["pose_require_mosaic_free"] = True

        for _eng in (getattr(self, "track1_qwen", None), getattr(self, "track1_flux2", None)):
            if _eng is not None:
                _eng.debug_flags = dict(_dbg_flags)

        log(f"Processing job={job_id} type={job_type} engine={engine}")
        if job_type in ("avatar_pose", "garment_pose_render"):
            log(
                f"Pose Track-1 steering job={job_id} type={job_type} "
                f"gpu_label={os.environ.get('GPU_LABEL') or 'unset'} "
                f"quant_mode={_dbg_flags.get('quant_mode')} "
                f"precision_env={os.environ.get('APPROACH2_QWEN_PRECISION')} "
                f"lightning_scheduler={_dbg_flags.get('lightning_scheduler')} "
                f"lora_off_40step={_dbg_flags.get('lora_off_40step')}"
            )

        if job_type == "measure":
            images = payload.get("images") or []
            front_url = next((i.get("url") for i in images if i.get("slot") == "front"), None)
            rgb = _load_image_rgb(front_url, self.supa)
            perc = self.perception.analyze_person(rgb)
            vlm_qa = self.vlm_fallback.audit_capture(Image.fromarray(rgb))
            return {
                "stage": "complete",
                "result": {
                    "body_height_px": perc.body_height_px,
                    "silhouette_widths_px": perc.silhouette_widths_px,
                    "keypoints": {k: [round(v[0], 1), round(v[1], 1)] for k, v in perc.keypoints.items()},
                    "vlm_audit": vlm_qa,
                    "vram": self.vram.telemetry(),
                },
            }

        if job_type == "avatar":
            front_url = payload.get("front_image_url")
            mode = str(payload.get("mode", "mode3a"))
            stage_estimates = (
                dict(payload.get("stage_estimates"))
                if isinstance(payload.get("stage_estimates"), dict) and payload.get("stage_estimates")
                else {**DEFAULT_AVATAR_STAGE_ESTIMATES, "normalize": 25 if mode == "mode3b" else 0}
            )
            stage_history: List[Dict[str, Any]] = []
            self._emit_job_stage(
                job_id,
                "cutout",
                result_patch={
                    "avatar_id": payload.get("avatar_id"),
                    "stage_estimates": stage_estimates,
                    "stage_history": list(stage_history),
                },
            )
            t_cut = time.monotonic()
            rgb = _load_image_rgb(front_url, self.supa)

            # v69 photo polish: Level 1 (deterministic, always on) + Level 2
            # (generative, QA-gated by ArcFace identity, opt-out via
            # enhance_photo=false in the payload). "Never worse" semantics:
            # any gate failure ships the ORIGINAL upload.
            enhance = payload.get("enhance_photo")
            enhance_enabled = True if enhance is None else bool(enhance)
            polish_meta: Dict[str, Any] = {"l1": None, "l2": None}
            # v94 (J directive 2026-12-23): L1 deterministic polish REMOVED from
            # the test path entirely. OpenClaw-driven iterative development of
            # the generative beautify (L2) goes through the RAW upload only —
            # no white-balance/auto-level pre-pass, no L1 fallback on any
            # failure: L2 errors now FAIL LOUD (job fails with the error).
            rgb_l1 = rgb
            polish_meta["l1"] = {"applied": False, "removed_test_path": True}
            work_rgb = rgb_l1
            # v88 (J 2026-12-23): test-batch gate bypass. When skip_l2_gates
            # is set in the payload, the L2 generative output ships AS-IS —
            # ArcFace identity, body-drift, and skin-texture gates are
            # skipped (metrics still computed for telemetry, nothing is
            # enforced, no rescue composite). UNFILTERED OUTPUT FOR
            # MEASUREMENT ONLY — never use in production.
            skip_l2_gates = bool(payload.get("skip_l2_gates"))
            # v81b (J Part E): identity-metric calibration on every avatar
            # ingest — cheap (4 embeddings), builds the same-person/floor
            # distributions the 0.72 threshold was missing.
            try:
                _arc_cali = self.perception._get_models().get("arcface")
                calib = calibrate_identity(_arc_cali, rgb_l1)
                polish_meta["calibration"] = calib
                if "recommended_threshold" in calib:
                    log("identity calibration: same_min={}, floor={:.3f}, recommended_threshold={}".format(
                        calib.get("same_min"), calib.get("floor_approx", -1), calib["recommended_threshold"]))
            except Exception as cal_e:
                polish_meta["calibration"] = {"error": str(cal_e)[:120]}
                log("WARN calibration failed: {}".format(cal_e))

            # v76: generative polish RESTORED per J (2026-12-22): the person MAY
            # go through the model - the bar is photorealistic output with subtle
            # aesthetic polish (ChatGPT-editor grade). v74 shipped a re-imagined
            # body because the gate never measured the body; v76 adds the
            # body-drift gate (silhouette IoU / area / height) alongside the
            # ArcFace face gate and skin-texture QA. Any failure ships L1.
            # v79 Phase 2/3 (J-approved experiments): payload may direct
            # polish variants - exp_a2 (face-crop primary ref), exp_b (dual-ref
            # with styled target). Controlled: only when payload sets
            # polish_experiment; production path untouched.
            # v80 (J directive): verbatim prompt/negative passthrough.
            prompt_override = payload.get("polish_prompt_override")
            negative_override = payload.get("polish_negative_override")
            if negative_override:
                os.environ["APPROACH2_NEGATIVE_PROMPT"] = str(negative_override)
                log("polish: negative prompt overridden from payload (%d chars)" % len(str(negative_override)))
            if prompt_override:
                log("polish: VERBATIM prompt override active (%d chars) - no translation" % len(str(prompt_override)))
            # v81 (J constraint): open-source only. Proprietary-API backend removed.
            # v82 (J): payload-selectable open generator for the flux test.
            # v83 (J experiment C): InstantID identity-conditioned backend.
            polish_backend = None
            _backend_req = str(payload.get("polish_backend") or "").strip().lower()
            if _backend_req == "flux":
                polish_backend = self.track1_flux2
                log("polish backend: FLUX.2-klein (payload-selected)")
            elif _backend_req == "instantid":
                from .instantid_engine import InstantIDEngine

                polish_backend = getattr(self, "instantid", None)
                if polish_backend is None:
                    polish_backend = InstantIDEngine(vram_manager=self.vram)
                    self.instantid = polish_backend
                log("polish backend: SDXL+InstantID identity-conditioned (payload-selected)")
            polish_exp = payload.get("polish_experiment")
            extra_refs = []
            ref_roles = ""
            if polish_exp == "a2":
                try:
                    fh, fw = rgb.shape[:2]
                    crop = rgb[0 : int(fh * 0.42), int(fw * 0.25) : int(fw * 0.75)]
                    extra_refs = [crop]
                    ref_roles = (
                        "REFERENCE IMAGE B (highest weight for facial identity): a high-resolution "
                        "crop of the subject's face and upper torso from the same session. Match this "
                        "face exactly."
                    )
                    log("polish experiment a2: face-crop reference attached")
                except Exception as e2x:
                    log(f"WARN a2 crop failed: {e2x}")
            elif polish_exp == "b":
                refb_url = payload.get("ref_b_image_url")
                if refb_url:
                    try:
                        refb = _load_image_rgb(refb_url, self.supa)
                        extra_refs = [refb]
                        ref_roles = (
                            "REFERENCE IMAGE B (style/lighting/environment reference ONLY, not identity): "
                            "a professionally photographed version of the same scene showing the target "
                            "lighting arrangement, cinematic grade, and clean industrial environment. "
                            "Transfer its lighting, color treatment, environment cleanliness and "
                            "photographic quality. The SUBJECT must come from Picture 1 (the original "
                            "photograph) - do NOT take the face or body from Reference B."
                        )
                        log("polish experiment b: styled-target reference attached")
                    except Exception as eb:
                        log(f"WARN ref B load failed: {eb}")
            if enhance_enabled and mode != "mode3b" and not getattr(self.perception, "synthetic_mode", False):
                l2_meta = {"applied": False, "reason": "generator_returned_none"}
                try:
                    t_pol = time.monotonic()
                    _backend = polish_backend or self.track1_qwen
                    _po = str(prompt_override) if prompt_override else None
                    _is_instantid = "InstantID" in type(_backend).__name__
                    if _is_instantid:
                        _ii_kwargs: Dict[str, Any] = {}
                        if payload.get("polish_strength") is not None:
                            _ii_kwargs["polish_strength"] = float(payload["polish_strength"])
                        if payload.get("polish_ip_scale") is not None:
                            _ii_kwargs["polish_ip_scale"] = float(payload["polish_ip_scale"])
                        if payload.get("polish_cn_scale") is not None:
                            _ii_kwargs["polish_cn_scale"] = float(payload["polish_cn_scale"])
                        if payload.get("polish_steps") is not None:
                            _ii_kwargs["polish_steps"] = int(payload["polish_steps"])
                        if payload.get("polish_guidance") is not None:
                            _ii_kwargs["polish_guidance"] = float(payload["polish_guidance"])
                        if payload.get("polish_ablation") is not None:
                            _ii_kwargs["polish_ablation"] = str(payload["polish_ablation"])
                        l2_rgb = _backend.polish_subject_light(
                            rgb_l1,
                            extra_refs=extra_refs or None,
                            ref_roles=ref_roles,
                            prompt_override=_po,
                            **_ii_kwargs,
                        )
                    else:
                        l2_rgb = _backend.polish_subject_light(rgb_l1, extra_refs=extra_refs or None, ref_roles=ref_roles, prompt_override=_po)
                    _ii_run_meta = dict(getattr(_backend, "last_run_meta", {}) or {}) if _is_instantid else None
                    if l2_rgb is not None:
                        if skip_l2_gates:
                            # v88: gates disabled for this test batch — ship the
                            # raw generation unconditionally, telemetry only.
                            arcface = self.perception._get_models().get("arcface")
                            fg_ref = self.perception.cutout_foreground(rgb_l1) > 0.5
                            fg_cand = self.perception.cutout_foreground(l2_rgb) > 0.5
                            bd_raw = body_drift_metrics(fg_ref, fg_cand)
                            cos_raw = identity_cosine(arcface, rgb_l1, l2_rgb)
                            work_rgb = l2_rgb
                            l2_meta = {
                                "applied": True,
                                "gates": "skipped",
                                "backend": "instantid" if polish_backend is not None and "InstantID" in type(polish_backend).__name__ else ("flux" if isinstance(getattr(polish_backend, "group_name", ""), str) and "flux" in str(getattr(polish_backend, "group_name", "")) else "qwen"),
                                "arcface_cosine": round(float(cos_raw), 4) if cos_raw is not None else None,
                                "body_drift": bd_raw,
                                "seconds": round(time.monotonic() - t_pol, 2),
                                "face_preserve": False,
                            }
                            if _ii_run_meta:
                                l2_meta["ablation"] = _ii_run_meta.get("ablation")
                                l2_meta["instantid"] = _ii_run_meta
                            log("polish L2 shipped GATES-SKIPPED (arcface={}, ablation={})".format(
                                l2_meta["arcface_cosine"], l2_meta.get("ablation")))
                        else:
                            arcface = self.perception._get_models().get("arcface")
                            fg_ref = self.perception.cutout_foreground(rgb_l1) > 0.5
                            fg_cand = self.perception.cutout_foreground(l2_rgb) > 0.5
                            bd = body_drift_metrics(fg_ref, fg_cand)
                            cos = identity_cosine(arcface, rgb_l1, l2_rgb)
                            skin_qa = skin_texture_check(rgb_l1, l2_rgb)
                            cos_ok = cos is not None and cos >= 0.72
                            bd_ok = not body_drift_fail(bd)
                            cand_rgb, cand_meta = l2_rgb, {"face_preserve": False}
                            cand_cos = cos
                            if cos_ok and bd_ok and not skin_qa.get("fail"):
                                pass  # clean pass: generated image ships as-is
                            else:
                                # Rescue ladder on the same generation: face paste
                                # (face-only drift) then skin restore (mottling).
                                # A drifted BODY is unrescuable -> hard reject.
                                comp = composite_face_preserve(rgb_l1, l2_rgb, arcface) if bd_ok else None
                                if comp is not None:
                                    cand_rgb = comp[0]
                                    cand_meta = dict(comp[1])
                                    skin_qa = skin_texture_check(rgb_l1, cand_rgb)
                                    if skin_qa.get("fail"):
                                        sp = composite_skin_preserve(rgb_l1, cand_rgb)
                                        if sp is not None:
                                            cand_rgb = sp[0]
                                            cand_meta.update(sp[1])
                                    cand_cos = identity_cosine(arcface, rgb_l1, cand_rgb)
                                    cos_ok = cand_cos is not None and cand_cos >= 0.72
                                else:
                                    cand_rgb = None
                            if cand_rgb is not None and cos_ok and bd_ok:
                                work_rgb = cand_rgb
                                l2_meta = {
                                    "applied": True,
                                    "backend": "flux" if isinstance(getattr(polish_backend, "group_name", ""), str) and "flux" in str(getattr(polish_backend, "group_name", "")) else ("instantid" if polish_backend is not None and "InstantID" in type(polish_backend).__name__ else "qwen"),
                                    "arcface_cosine": round(float(cand_cos), 4),
                                    "body_drift": bd,
                                    "seconds": round(time.monotonic() - t_pol, 2),
                                    **cand_meta,
                                }
                                if _ii_run_meta:
                                    l2_meta["ablation"] = _ii_run_meta.get("ablation")
                                    l2_meta["instantid"] = _ii_run_meta
                                log("polish L2 accepted (arcface={:.3f}, iou={}, area={}, ablation={})".format(
                                    float(cand_cos), bd.get("iou"), bd.get("area_ratio"), l2_meta.get("ablation")))
                            else:
                                reason = "body_drift" if not bd_ok else ("identity_gate" if not cos_ok else "skin_qa")
                                l2_meta = {
                                    "applied": False,
                                    "reason": reason,
                                    "body_drift": bd,
                                    "arcface_cosine": round(float(cos), 4) if cos is not None else None,
                                    "skin_qa": skin_qa,
                                }
                                if _ii_run_meta:
                                    l2_meta["ablation"] = _ii_run_meta.get("ablation")
                                    l2_meta["instantid"] = _ii_run_meta
                                log("polish L2 rejected ({}, ablation={})".format(reason, l2_meta.get("ablation")))
                except Exception as pol_exc:
                    # v94 (J directive): NO FALLBACK in the test path. L2
                    # failure = the job fails loudly with the real error —
                    # never ship L1/original as silent cover.
                    import traceback as _tb
                    _etype = type(pol_exc).__name__
                    _emsg = str(pol_exc) or "(empty message)"
                    _tail = "\n".join(_tb.format_exception(pol_exc)[-12:])[:1800]
                    log("POLISH L2 FAILED (fail-loud v94): {}: {}".format(_etype, _emsg))
                    log("polish L2 traceback tail:\n" + _tail)
                    raise RuntimeError("polish L2 failed: {}: {}".format(_etype, _emsg)) from pol_exc
                polish_meta["l2"] = l2_meta
            rgb = work_rgb
            if mode == "mode3b":
                norm_rgb = self.track1_qwen.normalize_avatar_mode3b(rgb)
                stage_history.append({"stage": "normalize", "seconds": round(time.monotonic() - t_cut, 2)})
                t_m = time.monotonic()
                self._emit_job_stage(
                    job_id,
                    "measure",
                    result_patch={
                        "avatar_id": payload.get("avatar_id"),
                        "stage_estimates": stage_estimates,
                        "stage_history": list(stage_history),
                    },
                )
                avatar_rgb, perc = self.perception.compose_mode3a_studio_twin(norm_rgb)
                stage_history.append({"stage": "cutout", "seconds": round(time.monotonic() - t_m, 2)})
                method = "mode3b-qwen-edit-2511"
            else:
                avatar_rgb, perc = self.perception.compose_mode3a_studio_twin(rgb)
                stage_history.append({"stage": "cutout", "seconds": round(time.monotonic() - t_cut, 2)})
                method = "mode3a-real-matte"
            self._emit_job_stage(
                job_id,
                "enrich",
                result_patch={
                    "avatar_id": payload.get("avatar_id"),
                    "stage_estimates": stage_estimates,
                    "stage_history": list(stage_history),
                },
            )
            preview_uri = self._save_and_upload_png(avatar_rgb, job_id, "avatar_twin.png")
            return {
                "stage": "complete",
                "render_uri": preview_uri,
                "result": {
                    "avatar_id": payload.get("avatar_id"),
                    "preview_uri": preview_uri,
                    "method": method,
                    "polish": polish_meta,
                    "body_height_px": perc.body_height_px,
                    "stage_estimates": stage_estimates,
                    "stage_history": stage_history,
                    "vram": self.vram.telemetry(),
                },
            }

        if job_type == "garment_digitize":
            garment_url = payload.get("image_url") or payload.get("garment_image_uri")
            slot = str(payload.get("slot", "inner_top"))
            source = normalize_garment_photo_type(payload.get("source") or "flat-lay")
            normalize_flatlay = bool(payload.get("normalize_flatlay", False))
            subject_id = str(payload.get("subject_id") or "").strip() or subject_id_from_avatar_id(
                str(payload.get("avatar_id") or "")
            )
            stage_estimates = (
                dict(payload.get("stage_estimates"))
                if isinstance(payload.get("stage_estimates"), dict) and payload.get("stage_estimates")
                else {
                    **DEFAULT_DIGITIZE_STAGE_ESTIMATES,
                    "normalize": 20 if normalize_flatlay else 0,
                }
            )
            stage_history: List[Dict[str, Any]] = []
            live_result: Dict[str, Any] = {
                "garment_photo_type": source,
                "original_image_uri": garment_url,
                "stage_estimates": stage_estimates,
                "stage_history": stage_history,
            }

            # Stage 1: Cutout-first ordering -> writes `cutout_uri` BEFORE heavy work (progressive reveal trigger)
            self._emit_job_stage(job_id, "cutout", result_patch=dict(live_result))
            t_cutout = time.monotonic()
            rgb = _load_image_rgb(garment_url, self.supa)
            try:
                rgba, classes_note = self.perception.cutout_garment(rgb, slot=slot)
            except Exception as cutout_exc:
                log(
                    f"WARN garment-class cutout failed ({cutout_exc}); "
                    "falling back to salient matte"
                )
                matte = self.perception.cutout_foreground(rgb)
                rgba = np.dstack(
                    [rgb, np.clip(np.round(matte * 255), 0, 255).astype(np.uint8)]
                )
                classes_note = "salient_fallback"

            # v63: deterministic mask repair — seal tears/holes, drop floating
            # islands, inpaint healed pixels (flat-lay tearing incident fix).
            rgba, repair_meta = sanitize_garment_cutout(rgba, slot=slot)
            if repair_meta.get("torn"):
                # QA escalation: retry with salient-only matte; keep whichever
                # repair result is not torn (salient matte survives even when
                # the clothes parser misclassifies fold/shadow bands).
                matte = self.perception.cutout_foreground(rgb)
                rgba_fb = np.dstack(
                    [rgb, np.clip(np.round(matte * 255), 0, 255).astype(np.uint8)]
                )
                rgba_fb, repair_meta_fb = sanitize_garment_cutout(rgba_fb, slot=slot)
                if not repair_meta_fb.get("torn"):
                    rgba = rgba_fb
                    classes_note = f"{classes_note}|salient_qa_retry"
                    repair_meta = repair_meta_fb
                else:
                    classes_note = f"{classes_note}|torn_unresolved"

            # v68: generative de-occlusion for crossed-arms shots. When the
            # repaired mask is an occluded split (2 large pieces separated by
            # an arm band), run the Qwen edit pass that removes arms/hands and
            # reconstructs the hidden fabric, then re-cutout + repair the
            # generated image. Shipped ONLY if the result passes the same QA
            # (single clean component); otherwise the v67 behavior stands.
            if (
                repair_meta.get("occluded_split")
                and getattr(self, "track1_qwen", None) is not None
            ):
                try:
                    log("v68 generative de-occlusion pass (occluded split detected)")
                    deocc_rgb = self.track1_qwen.de_occlude_garment(rgb, slot)
                    if deocc_rgb is not None:
                        rgba_g, note_g = self.perception.cutout_garment(deocc_rgb, slot=slot)
                        rgba_g, repair_g = sanitize_garment_cutout(rgba_g, slot=slot)
                        if not repair_g.get("torn") and int(repair_g.get("fragments") or 0) <= 1:
                            rgba = rgba_g
                            classes_note = f"{classes_note}|gen_deocclude"
                            repair_meta = {
                                **repair_meta,
                                **{k: repair_g.get(k) for k in (
                                    "torn", "holes_frac", "fragments",
                                    "healed_px", "bridged_px", "occluded_split",
                                )},
                            }
                            log("v68 generative de-occlusion PASSED QA; using generated cutout")
                        else:
                            log(
                                "v68 generative de-occlusion failed QA "
                                f"(torn={repair_g.get('torn')}, fragments={repair_g.get('fragments')}); keeping v67 cutout"
                            )
                except Exception as deocc_exc:
                    log(f"WARN generative de-occlusion pass failed: {deocc_exc}")

            cutout_uri = self._save_and_upload_png(rgba, job_id, "garment_cutout.png")
            edges_clean = is_cutout_edges_clean(rgba)
            stage_history.append({"stage": "cutout", "seconds": round(time.monotonic() - t_cutout, 2)})
            live_result.update(
                {
                    "cutout_uri": cutout_uri,
                    "cutout_method": classes_note,
                    "edges_clean": edges_clean,
                    "cutout_repair": {
                        "torn": bool(repair_meta.get("torn")),
                        "holes_frac": repair_meta.get("holes_frac"),
                        "fragments": repair_meta.get("fragments"),
                        "healed_px": repair_meta.get("healed_px"),
                        "close_radius": repair_meta.get("adaptive_close_radius"),
                    },
                    "stage_history": list(stage_history),
                }
            )
            # Persist cutout_uri immediately so polling clients reveal the real garment cutout now
            self._emit_job_stage(
                job_id,
                "measure",
                render_uri=cutout_uri,
                result_patch=dict(live_result),
            )

            # Stage 2: Measure & Normalize (parallel where possible + skip-normalize fast path)
            norm_uri: Optional[str] = None
            normalize_skipped = False
            normalize_skip_reason: Optional[str] = None
            tag_info: Dict[str, Any] = {}

            def _run_measure() -> Tuple[Dict[str, Any], float]:
                t0 = time.monotonic()
                parsed = self.vlm_fallback.parse_garment_tag_or_chart(Image.fromarray(rgb))
                return parsed, round(time.monotonic() - t0, 2)

            def _run_normalize() -> Tuple[str, float]:
                t0 = time.monotonic()
                norm_rgb = self.track1_qwen.normalize_garment_flatlay(rgb, slot)
                uri = self._save_and_upload_png(norm_rgb, job_id, "garment_flatlay.png")
                return uri, round(time.monotonic() - t0, 2)

            if not normalize_flatlay:
                tag_info, measure_sec = _run_measure()
                stage_history.append({"stage": "measure", "seconds": measure_sec})
                normalize_skipped = True
                normalize_skip_reason = "not_requested"
            elif source == "flat-lay" and edges_clean and not bool(payload.get("force_normalize", False)):
                # Check VLM flat-lay confidence first; skip expensive Qwen normalize when >= 0.90
                tag_info, measure_sec = _run_measure()
                stage_history.append({"stage": "measure", "seconds": measure_sec})
                raw_conf = tag_info.get("flatlay_confidence", tag_info.get("confidence", 0.0))
                try:
                    flatlay_conf = float(raw_conf)
                except (TypeError, ValueError):
                    flatlay_conf = 0.0
                if flatlay_conf >= FLATLAY_SKIP_NORMALIZE_CONFIDENCE:
                    normalize_skipped = True
                    normalize_skip_reason = "high_confidence_clean_flatlay"
                    stage_history.append({"stage": "normalize", "seconds": 0.0, "skipped": True})
                else:
                    self._emit_job_stage(
                        job_id,
                        "normalize",
                        render_uri=cutout_uri,
                        result_patch={**live_result, "vlm_parse": tag_info, "stage_history": list(stage_history)},
                    )
                    norm_uri, norm_sec = _run_normalize()
                    stage_history.append({"stage": "normalize", "seconds": norm_sec})
            else:
                # Normalize is required (model photo or imperfect edges or forced): run measure || normalize in parallel
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_measure = pool.submit(_run_measure)
                    fut_norm = pool.submit(_run_normalize)
                    tag_info, measure_sec = fut_measure.result()
                    norm_uri, norm_sec = fut_norm.result()
                stage_history.append({"stage": "measure", "seconds": measure_sec})
                stage_history.append({"stage": "normalize", "seconds": norm_sec})

            # Stage A/B split: garment is now `usable` (cutout + measure done) — emit usable state & kick pose fan-out
            live_result.update(
                {
                    "normalized_flatlay_uri": norm_uri,
                    "normalize_skipped": normalize_skipped,
                    **(
                        {"normalize_skip_reason": normalize_skip_reason}
                        if normalize_skip_reason
                        else {}
                    ),
                    "vlm_parse": tag_info,
                    "usable": True,
                    "stage_history": list(stage_history),
                }
            )
            self._emit_job_stage(
                job_id,
                "usable",
                render_uri=norm_uri or cutout_uri,
                result_patch=dict(live_result),
            )
            self._notify_engine_fanout_reconcile(
                job_id=job_id,
                job_type="garment_digitize",
                subject_id=subject_id,
            )

            # Stage 3: Enrich (attribute extraction; pose fan-out already triggered from usable)
            self._emit_job_stage(
                job_id,
                "enrich",
                render_uri=norm_uri or cutout_uri,
                result_patch=dict(live_result),
            )
            t_enrich = time.monotonic()
            attributes = _extract_garment_attributes(rgba, slot=slot, tag_info=tag_info)
            stage_history.append({"stage": "enrich", "seconds": round(time.monotonic() - t_enrich, 2)})
            live_result.update(
                {
                    "attributes": attributes,
                    "stage_history": list(stage_history),
                    "vram": self.vram.telemetry(),
                }
            )

            return {
                "stage": "complete",
                "render_uri": norm_uri or cutout_uri,
                "result": live_result,
            }

        if job_type == "avatar_pose":
            pose_id = normalize_pose_id(payload.get("pose_id"))
            pose_spec = get_pose_spec(pose_id)
            if pose_spec is None or pose_spec.is_neutral:
                err_msg = f"Invalid or neutral pose_id for avatar_pose: {pose_id!r}"
                return {
                    "status": "failed",
                    "stage": "failed",
                    "engine": "track1_qwen",
                    "render_uri": None,
                    "inter_pass_qa": {"pose_id": pose_id, "passed": False},
                    "result": {"pose_id": pose_id, "vram": self.vram.telemetry()},
                    "error": err_msg,
                }

            avatar_id = str(payload.get("avatar_id") or "").strip()
            subject_id = (
                str(payload.get("subject_id") or "").strip()
                or subject_id_from_avatar_id(avatar_id)
                or "subject"
            )
            avatar_uri = str(payload.get("avatar_uri") or "").strip() or None
            if not avatar_uri and (avatar_id or subject_id) and self.supa is not None:
                try:
                    avatar_uri = self.supa.resolve_avatar_uri(
                        avatar_id=avatar_id, subject_id=subject_id
                    )
                except Exception as resolve_exc:
                    log(f"WARN avatar_pose avatar_uri resolve failed: {resolve_exc}")

            neutral_rgb = _load_image_rgb_strict(avatar_uri, self.supa) if avatar_uri else None
            if neutral_rgb is None:
                return {
                    "status": "failed",
                    "stage": "failed",
                    "engine": "track1_qwen",
                    "render_uri": None,
                    "inter_pass_qa": {"pose_id": pose_id, "passed": False},
                    "result": {
                        "avatar_id": avatar_id,
                        "pose_id": pose_id,
                        "vram": self.vram.telemetry(),
                    },
                    "error": MISSING_AVATAR_ERROR,
                }

            if neutral_rgb.ndim == 3 and neutral_rgb.shape[2] == 4:
                neutral_rgb = neutral_rgb[:, :, :3]

            # Dedup/cache short-circuit if pose twin already cached
            pose_cache_key = compute_avatar_pose_cache_key(avatar_id, pose_id) if avatar_id else ""
            if (
                self.supa is not None
                and pose_cache_key
                and not bool(payload.get("force_rerender", False))
            ):
                cached_pose = self.supa.get_render_cache(pose_cache_key)
                if cached_pose and cached_pose.get("render_uri"):
                    return {
                        "status": "complete",
                        "stage": "complete",
                        "engine": "track1_qwen",
                        "render_uri": str(cached_pose["render_uri"]),
                        "inter_pass_qa": cached_pose.get("inter_pass_qa") or {"pose_id": pose_id, "passed": True},
                        "result": {
                            "avatar_id": avatar_id,
                            "subject_id": subject_id,
                            "pose_id": pose_id,
                            "pose_uri": str(cached_pose["render_uri"]),
                            "cache_hit": True,
                            "vram": self.vram.telemetry(),
                        },
                        "error": None,
                    }

            baseline_perc = self.perception.analyze_person(neutral_rgb)
            base_seed = int(payload.get("seed") or 42)
            min_arcface = float(pose_spec.arcface_min_cosine)
            attempts = 1 + POSE_MAX_SEED_RETRIES

            best_rgb: Optional[np.ndarray] = None
            best_qa: Dict[str, Any] = {}
            best_arcface: float = float("-inf")
            best_fail_reason: str = "Pose QA gate failed"
            passed = False
            retried = False
            last_fail_reason = "Pose QA gate failed"

            for attempt_idx in range(attempts):
                attempt_seed = base_seed + (attempt_idx * POSE_RETRY_SEED_OFFSET)
                if attempt_idx > 0:
                    retried = True
                    log(
                        f"Retrying avatar_pose job={job_id} pose={pose_id} "
                        f"with seed={attempt_seed} (prev fail: {last_fail_reason})"
                    )
                try:
                    raw_posed = self.track1_qwen.generate_avatar_pose(
                        neutral_rgb, pose_spec, seed=attempt_seed
                    )
                except PoseRequiresL40Error as l40_exc:
                    log(
                        f"FAIL-FAST job={job_id} type=avatar_pose pose={pose_id}: {l40_exc}"
                    )
                    return {
                        "status": "failed",
                        "stage": "failed",
                        "engine": "track1_qwen",
                        "render_uri": None,
                        "inter_pass_qa": {
                            "asset_kind": "avatar_pose",
                            "avatar_id": avatar_id,
                            "pose_id": pose_id,
                            "passed": False,
                            "error_code": POSE_REQUIRES_L40_ERROR,
                        },
                        "result": {
                            "avatar_id": avatar_id,
                            "subject_id": subject_id,
                            "pose_id": pose_id,
                            "error_code": POSE_REQUIRES_L40_ERROR,
                            "progress_message": str(l40_exc),
                            "vram": self.vram.telemetry(),
                        },
                        "error": POSE_REQUIRES_L40_ERROR,
                    }
                matted_rgb, cand_perc = self.perception.compose_mode3a_studio_twin(raw_posed)
                norm_delta = abs(cand_perc.body_height_px - baseline_perc.body_height_px) / max(
                    baseline_perc.body_height_px, 1.0
                )
                if norm_delta > POSE_BODY_HEIGHT_TOLERANCE_PCT:
                    matted_rgb = scale_normalize_pose_height(
                        matted_rgb,
                        cand_perc.body_height_px,
                        baseline_perc.body_height_px,
                    )
                    matted_rgb, cand_perc = self.perception.compose_mode3a_studio_twin(matted_rgb)

                arcface_cos = float(
                    cosine_similarity(baseline_perc.face_embedding, cand_perc.face_embedding)
                )
                height_delta_pct = abs(
                    float(cand_perc.body_height_px) - float(baseline_perc.body_height_px)
                ) / max(float(baseline_perc.body_height_px), 1.0)
                distinctness_diff = float(pose_distinctness_diff(neutral_rgb, matted_rgb))

                arcface_ok = arcface_cos >= min_arcface
                height_ok = height_delta_pct <= POSE_BODY_HEIGHT_TOLERANCE_PCT
                distinct_ok = distinctness_diff >= POSE_MIN_DISTINCTNESS_DIFF
                attempt_passed = arcface_ok and height_ok and distinct_ok
                qa_record: Dict[str, Any] = {
                    "asset_kind": "avatar_pose",
                    "avatar_id": avatar_id,
                    "avatar_hash": compute_avatar_hash(avatar_id) if avatar_id else "",
                    "subject_id": subject_id,
                    "pose_id": pose_id,
                    "ip1_arcface": round(arcface_cos, 4),
                    "arcface_cosine": round(arcface_cos, 4),
                    "arcface_threshold": min_arcface,
                    "body_height_px": round(float(cand_perc.body_height_px), 2),
                    "baseline_body_height_px": round(float(baseline_perc.body_height_px), 2),
                    "height_delta_pct": round(height_delta_pct, 4),
                    "pose_distinctness": round(distinctness_diff, 4),
                    "pose_distinctness_threshold": POSE_MIN_DISTINCTNESS_DIFF,
                    "seed": attempt_seed,
                    "retried": retried,
                    "passed": attempt_passed,
                }
                if attempt_passed:
                    log(
                        f"AVATAR_POSE QA PASSED job={job_id} pose={pose_id} seed={attempt_seed} "
                        f"arcface={arcface_cos:.3f} distinctness={distinctness_diff:.2f}"
                    )
                    best_rgb = matted_rgb
                    best_qa = qa_record
                    best_arcface = arcface_cos
                    passed = True
                    break
                reasons = []
                if not arcface_ok:
                    reasons.append(f"arcface={arcface_cos:.3f} < {min_arcface:.2f}")
                if not height_ok:
                    reasons.append(
                        f"body_height_delta={height_delta_pct * 100:.2f}% > {POSE_BODY_HEIGHT_TOLERANCE_PCT * 100:.1f}%"
                    )
                if not distinct_ok:
                    reasons.append(
                        f"pose too similar to neutral (diff={distinctness_diff:.2f} < {POSE_MIN_DISTINCTNESS_DIFF:.1f})"
                    )
                last_fail_reason = f"Pose QA gate failed ({', '.join(reasons)})"
                if best_rgb is None or arcface_cos > best_arcface:
                    best_rgb = matted_rgb
                    best_qa = qa_record
                    best_arcface = arcface_cos
                    best_fail_reason = last_fail_reason

            if best_qa:
                best_qa["retried"] = retried
            fail_reason = best_fail_reason

            if not passed or best_rgb is None:
                log(f"AVATAR_POSE QA FAILED job={job_id} pose={pose_id}: {fail_reason}")
                pose_debug_uri: Optional[str] = None
                pose_debug_size: Optional[str] = None
                if best_rgb is not None:
                    try:
                        h_dbg, w_dbg = int(best_rgb.shape[0]), int(best_rgb.shape[1])
                        pose_debug_size = f"{w_dbg}x{h_dbg}"
                        debug_seed = best_qa.get("seed", base_seed)
                        debug_filename = f"avatar_pose_debug_seed{debug_seed}.png"
                        pose_debug_uri = self._save_and_upload_png(
                            best_rgb, job_id, debug_filename
                        )
                        log(
                            f"AVATAR_POSE DEBUG UPLOADED job={job_id} pose={pose_id} "
                            f"size={pose_debug_size} uri={pose_debug_uri}"
                        )
                    except Exception as dbg_exc:
                        log(
                            f"WARN avatar_pose debug artifact upload failed "
                            f"job={job_id} pose={pose_id}: {dbg_exc}"
                        )
                return {
                    "status": "failed",
                    "stage": "failed_qa",
                    "engine": "track1_qwen",
                    "render_uri": None,
                    "inter_pass_qa": best_qa,
                    "result": {
                        "avatar_id": avatar_id,
                        "subject_id": subject_id,
                        "pose_id": pose_id,
                        "retried": retried,
                        "progress_message": fail_reason,
                        "pose_debug_uri": pose_debug_uri,
                        "pose_debug_size": pose_debug_size,
                        "pose_input_uri": avatar_uri,
                        "vram": self.vram.telemetry(),
                    },
                    "error": fail_reason,
                }

            remote_path = pose_avatar_storage_path(subject_id, pose_id)
            pose_uri = self._save_and_upload_png_at_path(
                best_rgb, job_id, f"avatar_pose_{pose_id}.png", remote_path
            )
            if self.supa is not None and avatar_id and pose_cache_key:
                try:
                    av_hash = compute_avatar_hash(avatar_id)
                    self.supa.upsert_render_cache(
                        cache_key=pose_cache_key,
                        outfit_id=f"pose:{av_hash}:{pose_id}",
                        engine="track1_qwen",
                        render_uri=pose_uri,
                        inter_pass_qa=best_qa,
                    )
                except Exception as exc:
                    log(f"WARN avatar_pose cache upsert failed: {exc}")

            return {
                "status": "complete",
                "stage": "complete",
                "engine": "track1_qwen",
                "render_uri": pose_uri,
                "inter_pass_qa": best_qa,
                "result": {
                    "avatar_id": avatar_id,
                    "subject_id": subject_id,
                    "pose_id": pose_id,
                    "pose_uri": pose_uri,
                    "pose_input_uri": avatar_uri,
                    "storage_path": remote_path,
                    "arcface_cosine": best_qa.get("arcface_cosine"),
                    "body_height_px": best_qa.get("body_height_px"),
                    "retried": retried,
                    "vram": self.vram.telemetry(),
                },
                "error": None,
            }

        if job_type == "garment_pose_render":
            pose_id = normalize_pose_id(payload.get("pose_id"))
            pose_spec = get_pose_spec(pose_id)
            if pose_spec is None or pose_spec.is_neutral:
                return {
                    "status": "failed",
                    "stage": "failed",
                    "engine": LAYER_ASSET_ENGINE,
                    "render_uri": None,
                    "inter_pass_qa": {"pose_id": pose_id, "passed": False},
                    "result": {"pose_id": pose_id, "vram": self.vram.telemetry()},
                    "error": f"Invalid or neutral pose_id for garment_pose_render: {pose_id!r}",
                }

            avatar_id = str(payload.get("avatar_id") or "").strip()
            subject_id = (
                str(payload.get("subject_id") or "").strip()
                or subject_id_from_avatar_id(avatar_id)
                or "subject"
            )
            garment_id = str(payload.get("garment_id") or "").strip()
            slot = str(payload.get("slot") or "inner_top").strip()
            z_index = int(payload.get("z_index") or 20)
            size = str(payload.get("size") or "M").strip()
            garment_uri = str(payload.get("image_uri") or "").strip()
            photo_type = normalize_garment_photo_type(payload.get("garment_photo_type") or "flat-lay")
            source_uri = str(payload.get("garment_source_image_uri") or garment_uri).strip()
            seed = int(payload.get("seed") or 42)
            px_per_cm = float(payload.get("px_per_cm") or 4.8)

            pose_avatar_uri = str(payload.get("pose_avatar_uri") or "").strip() or None
            if not pose_avatar_uri and avatar_id and self.supa is not None:
                try:
                    cached_pose = self.supa.get_render_cache(
                        compute_avatar_pose_cache_key(avatar_id, pose_id)
                    )
                    if cached_pose and cached_pose.get("render_uri"):
                        pose_avatar_uri = str(cached_pose["render_uri"])
                except Exception as exc:
                    log(f"WARN garment_pose_render pose lookup failed: {exc}")

            pose_avatar_rgb = (
                _load_image_rgb_strict(pose_avatar_uri, self.supa) if pose_avatar_uri else None
            )
            if pose_avatar_rgb is None:
                err_msg = f"pose avatar missing for pose_id={pose_id} — cannot render garment_pose_render"
                return {
                    "status": "failed",
                    "stage": "failed",
                    "engine": LAYER_ASSET_ENGINE,
                    "render_uri": None,
                    "inter_pass_qa": {"pose_id": pose_id, "passed": False},
                    "result": {
                        "avatar_id": avatar_id,
                        "garment_id": garment_id,
                        "pose_id": pose_id,
                        "vram": self.vram.telemetry(),
                    },
                    "error": err_msg,
                }
            if pose_avatar_rgb.ndim == 3 and pose_avatar_rgb.shape[2] == 4:
                pose_avatar_rgb = pose_avatar_rgb[:, :, :3]

            layer_key = compute_layer_asset_cache_key(
                avatar_id=avatar_id,
                garment_id=garment_id,
                z_index=z_index,
                pose_id=pose_id,
            )
            if self.supa is not None and not bool(payload.get("force_rerender", False)):
                cached_layer = self.supa.get_render_cache(layer_key, engine=LAYER_ASSET_ENGINE)
                if cached_layer and cached_layer.get("render_uri"):
                    return {
                        "status": "complete",
                        "stage": "complete",
                        "engine": LAYER_ASSET_ENGINE,
                        "render_uri": str(cached_layer["render_uri"]),
                        "inter_pass_qa": cached_layer.get("inter_pass_qa") or {"pose_id": pose_id, "passed": True},
                        "result": {
                            "avatar_id": avatar_id,
                            "garment_id": garment_id,
                            "pose_id": pose_id,
                            "layer_cache_key": layer_key,
                            "layer_uri": str(cached_layer["render_uri"]),
                            "cache_hit": True,
                            "vram": self.vram.telemetry(),
                        },
                        "error": None,
                    }

            g_arr = _load_image_rgb(garment_uri, self.supa)
            if g_arr.ndim == 3 and g_arr.shape[2] == 4:
                a = g_arr[:, :, 3:4].astype(np.float32) / 255.0
                white = np.full_like(g_arr[:, :, :3].astype(np.float32), 255.0)
                g_rgb = np.clip(g_arr[:, :, :3].astype(np.float32) * a + white * (1.0 - a), 0, 255).astype(np.uint8)
            else:
                g_rgb = g_arr[:, :, :3]

            garment_source_images: Dict[str, np.ndarray] = {}
            if photo_type == "model" and source_uri:
                try:
                    src_arr = _load_image_rgb_strict(source_uri, self.supa)
                    if src_arr is not None:
                        garment_source_images[garment_id] = src_arr[:, :, :3]
                except Exception:
                    pass

            single_layer = [
                {
                    "garment_id": garment_id,
                    "slot": slot,
                    "z_index": z_index,
                    "size": size,
                    "image_uri": garment_uri,
                    "garment_photo_type": photo_type,
                    "garment_source_image_uri": source_uri,
                }
            ]

            dag = Track2OcclusionDAG(
                self.vram,
                self.perception,
                backend="fashn15",
                track1_fallback=self.track1_qwen,
                synthetic_mode=self.config.synthetic_mode,
            )

            stored_plain_uri: Optional[str] = None
            plain_cache_upserted: bool = False
            stored_remote_path = pose_layer_storage_path(
                subject_id, pose_id, garment_id, z_index, slot=slot
            )
            av_hash = compute_avatar_hash(avatar_id)

            def _pose_layer_store(
                z_idx: int,
                s_slot: str,
                gid: str,
                lkey: str,
                cache_eng: str,
                rgba: np.ndarray,
                meta: Dict[str, Any],
            ) -> str:
                nonlocal stored_plain_uri, plain_cache_upserted
                raw_variant = str(meta.get("variant") or "plain").strip().lower()
                variant = "context" if raw_variant == "context" else "plain"
                row_av_hash = str(meta.get("avatar_hash") or av_hash)
                rendered_over = (
                    list(meta.get("rendered_over") or []) if variant == "context" else []
                )
                if variant == "context":
                    ctx_hash = str(
                        meta.get("context_hash")
                        or compute_context_hash(rendered_over)
                    ).strip()
                    rpath = (
                        f"captures/{subject_id}/poses/{pose_id}/"
                        f"layer_{int(z_idx)}_{s_slot}_{gid}_ctx_{ctx_hash}.png"
                    )
                    layer_outfit_id = f"layer:{row_av_hash}:{gid}:{pose_id}:ctx:{ctx_hash}"
                    fname = f"layer_{int(z_idx)}_{s_slot}_{gid}_{pose_id}_ctx_{ctx_hash}.png"
                else:
                    rpath = pose_layer_storage_path(subject_id, pose_id, gid, z_idx, slot=s_slot)
                    layer_outfit_id = f"layer:{row_av_hash}:{gid}:{pose_id}"
                    fname = f"layer_{int(z_idx)}_{s_slot}_{gid}_{pose_id}.png"
                uri = self._save_and_upload_png_at_path(rgba, job_id, fname, rpath)
                if variant == "plain":
                    stored_plain_uri = uri
                row_qa: Dict[str, Any] = {
                    **meta,
                    "asset_kind": "layer",
                    "variant": variant,
                    "pose_id": pose_id,
                    "avatar_hash": row_av_hash,
                    "avatar_id": str(meta.get("avatar_id") or avatar_id),
                    "garment_id": str(gid),
                    "slot": str(s_slot),
                    "z_index": int(z_idx),
                    "rendered_over": rendered_over,
                }
                if self.supa is not None:
                    self.supa.upsert_render_cache(
                        cache_key=lkey,
                        outfit_id=layer_outfit_id,
                        engine=cache_eng,
                        render_uri=uri,
                        inter_pass_qa=row_qa,
                    )
                    if variant == "plain" and lkey == layer_key:
                        plain_cache_upserted = True
                return uri

            def _pose_layer_lookup(lkey: str, cache_eng: str) -> Optional[Dict[str, Any]]:
                if self.supa is None or bool(payload.get("force_rerender", False)):
                    return None
                return self.supa.get_render_cache(lkey, engine=cache_eng)

            try:
                dag_res = dag.render_outfit(
                    avatar_rgb=pose_avatar_rgb,
                    garment_images_by_id={garment_id: g_rgb},
                    garment_source_images_by_id=garment_source_images,
                    raw_layers=single_layer,
                    raw_styling={"tuck_mode": "untucked", "outerwear_closure": "open", "sleeve_style": "full"},
                    px_per_cm=px_per_cm,
                    seed=seed,
                    aspect_fix=bool(payload.get("aspect_fix", True)),
                    allow_track1_escalation=False,
                    avatar_id=avatar_id,
                    cache_engine=LAYER_ASSET_ENGINE,
                    layer_asset_lookup=_pose_layer_lookup,
                    layer_asset_store=_pose_layer_store,
                    pose_id=pose_id,
                )
            except PoseRequiresL40Error as l40_exc:
                log(
                    f"FAIL-FAST job={job_id} type=garment_pose_render pose={pose_id} "
                    f"garment={garment_id}: {l40_exc}"
                )
                return {
                    "status": "failed",
                    "stage": "failed",
                    "engine": LAYER_ASSET_ENGINE,
                    "render_uri": None,
                    "inter_pass_qa": {
                        "pose_id": pose_id,
                        "passed": False,
                        "error_code": POSE_REQUIRES_L40_ERROR,
                    },
                    "result": {
                        "avatar_id": avatar_id,
                        "subject_id": subject_id,
                        "garment_id": garment_id,
                        "pose_id": pose_id,
                        "error_code": POSE_REQUIRES_L40_ERROR,
                        "progress_message": str(l40_exc),
                        "vram": self.vram.telemetry(),
                    },
                    "error": POSE_REQUIRES_L40_ERROR,
                }

            qa_status, qa_error = evaluate_qa_job_outcome(dag_res.inter_pass_qa)
            if qa_status == "failed":
                return {
                    "status": "failed",
                    "stage": "failed_qa",
                    "engine": LAYER_ASSET_ENGINE,
                    "render_uri": None,
                    "inter_pass_qa": {**(dag_res.inter_pass_qa or {}), "pose_id": pose_id},
                    "result": {
                        "avatar_id": avatar_id,
                        "garment_id": garment_id,
                        "pose_id": pose_id,
                        "progress_message": qa_error,
                        "vram": self.vram.telemetry(),
                    },
                    "error": qa_error,
                }

            render_uri = stored_plain_uri or self._save_and_upload_png_at_path(
                dag_res.render_rgb, job_id, f"pose_render_{pose_id}_{garment_id}.png", stored_remote_path
            )
            layer_assets_written = list(dag_res.layer_assets_written or [])
            layer_assets = list(dag_res.layer_assets or [])
            # Belt-and-suspenders write: guarantee every successful garment_pose_render
            # persists its plain pose-scoped layer row in approach2_render_cache (ON CONFLICT
            # merge-duplicates), even when the DAG skipped layer_asset_store (e.g. empty slot
            # mask, accessories post-pass, or transient store callback failure).
            if self.supa is not None and not plain_cache_upserted:
                plain_outfit_id = f"layer:{av_hash}:{garment_id}:{pose_id}"
                plain_meta: Dict[str, Any] = {
                    "asset_kind": "layer",
                    "variant": "plain",
                    "pose_id": pose_id,
                    "avatar_hash": av_hash,
                    "avatar_id": avatar_id,
                    "garment_id": garment_id,
                    "slot": slot,
                    "z_index": z_index,
                    "rendered_over": [],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self.supa.upsert_render_cache(
                    cache_key=layer_key,
                    outfit_id=plain_outfit_id,
                    engine=LAYER_ASSET_ENGINE,
                    render_uri=render_uri,
                    inter_pass_qa=plain_meta,
                )
                plain_cache_upserted = True
                if not any(
                    a.get("cache_key") == layer_key and a.get("variant") == "plain"
                    for a in layer_assets_written
                ):
                    layer_assets_written.append(
                        {
                            "cache_key": layer_key,
                            "garment_id": garment_id,
                            "slot": slot,
                            "z_index": z_index,
                            "variant": "plain",
                            "rendered_over": [],
                            "uri": render_uri,
                        }
                    )
                if not any(
                    a.get("cache_key") == layer_key and a.get("variant") == "plain"
                    for a in layer_assets
                ):
                    layer_assets.append(
                        {
                            "garment_id": garment_id,
                            "slot": slot,
                            "z_index": z_index,
                            "uri": render_uri,
                            "variant": "plain",
                            "rendered_over": [],
                            "cache_key": layer_key,
                        }
                    )
            return {
                "status": "complete",
                "stage": "complete",
                "engine": LAYER_ASSET_ENGINE,
                "render_uri": render_uri,
                "inter_pass_qa": {**(dag_res.inter_pass_qa or {}), "pose_id": pose_id},
                "result": {
                    "avatar_id": avatar_id,
                    "subject_id": subject_id,
                    "garment_id": garment_id,
                    "pose_id": pose_id,
                    "layer_cache_key": layer_key,
                    "layer_uri": render_uri,
                    "storage_path": stored_remote_path,
                    "layer_assets_written": layer_assets_written,
                    "layer_assets": layer_assets,
                    "latency_sec": dag_res.latency_sec,
                    "vram": self.vram.telemetry(),
                },
                "error": None,
            }

        if job_type == "vlm_audit":
            img_url = payload.get("image_url")
            task = str(payload.get("task", "capture_qa"))
            rgb = _load_image_rgb(img_url, self.supa)
            pil = Image.fromarray(rgb)
            parsed = (
                self.vlm_fallback.parse_garment_tag_or_chart(pil)
                if task == "garment_parse"
                else self.vlm_fallback.audit_capture(pil)
            )
            return {"stage": "complete", "result": {"vlm": parsed, "vram": self.vram.telemetry()}}

        # Default: `outfit_render` (Multi-Garment Outfit-First Core)
        avatar_uri = str(payload.get("avatar_uri") or "").strip() or None
        avatar_id = str(payload.get("avatar_id") or "").strip()
        subject_id = str(payload.get("subject_id") or "").strip() or subject_id_from_avatar_id(avatar_id)
        if not avatar_uri and (avatar_id or subject_id) and self.supa is not None:
            try:
                avatar_uri = self.supa.resolve_avatar_uri(avatar_id=avatar_id, subject_id=subject_id)
                if avatar_uri:
                    log(
                        f"Resolved missing avatar_uri from Supabase for "
                        f"avatar_id={avatar_id or 'none'} subject_id={subject_id or 'none'} -> {avatar_uri}"
                    )
            except Exception as resolve_exc:
                log(f"WARN avatar_uri resolution failed for avatar_id={avatar_id}: {resolve_exc}")

        avatar_rgb: Optional[np.ndarray] = None
        if avatar_uri:
            try:
                avatar_rgb = _load_image_rgb_strict(avatar_uri, self.supa)
            except Exception as load_exc:
                log(f"ERROR failed to load avatar_uri={avatar_uri}: {load_exc}")
                avatar_rgb = None

        if avatar_rgb is None:
            log(
                f"FAIL-FAST job={job_id}: {MISSING_AVATAR_ERROR} "
                f"(avatar_id={avatar_id or 'none'}, avatar_uri={avatar_uri!r})"
            )
            return {
                "status": "failed",
                "stage": "failed",
                "engine": engine,
                "render_uri": None,
                "inter_pass_qa": {},
                "result": {
                    "progress_message": MISSING_AVATAR_ERROR,
                    "avatar_id": avatar_id or None,
                    "vram": self.vram.telemetry(),
                },
                "error": MISSING_AVATAR_ERROR,
            }

        layers = payload.get("layers") or []
        accessories = payload.get("accessories") or []
        styling = payload.get("styling") or {}
        px_per_cm = float(payload.get("px_per_cm") or 4.8)
        fit_deltas = filter_fit_deltas_for_layers(payload.get("fit_deltas") or [], layers)
        seed = int(payload.get("seed") or 42)

        def _flatten_rgba_on_white(arr: np.ndarray) -> np.ndarray:
            """RGBA cutouts MUST be composited before hitting the model.

            Image.open(...).convert('RGB') silently DROPS alpha, leaving the
            original photo's person/background pixels burned into the RGB
            channels wherever the garment mask is transparent. The DiT then
            renders that patchwork as literal fabric print (the 'mosaic'
            artifact in renders 2-5). Compositing onto white is the fix.
            """
            if arr.ndim == 3 and arr.shape[2] == 4:
                a = arr[:, :, 3:4].astype(np.float32) / 255.0
                rgb = arr[:, :, :3].astype(np.float32)
                white = np.full_like(rgb, 255.0)
                return np.clip(rgb * a + white * (1.0 - a), 0, 255).astype(np.uint8)
            return arr

        garment_images: Dict[str, np.ndarray] = {}
        garment_source_images: Dict[str, np.ndarray] = {}
        palette = [(60, 90, 140), (195, 195, 200), (75, 95, 70), (50, 55, 65)]
        for idx, layer in enumerate(layers):
            gid = str(layer.get("garment_id", f"g_{idx}"))
            g_uri = layer.get("image_uri") or (layer.get("garment") or {}).get("imageUri")
            g_arr = _load_image_rgb(
                g_uri, self.supa, fallback_color=palette[idx % len(palette)]
            )
            garment_images[gid] = _flatten_rgba_on_white(g_arr)

            # For model-mode garments, FASHN v1.5 expects the ORIGINAL person-wearing-garment
            # photo rather than the SegFormer garment-only cutout. Flat-lay layers skip this
            # fetch entirely to stay bit-identical to pre-v36 behavior.
            if resolve_layer_garment_photo_type(layer) == "model":
                src_uri = resolve_layer_source_image_uri(layer)
                if src_uri:
                    try:
                        src_arr = _load_image_rgb_strict(src_uri, self.supa)
                        if src_arr is not None:
                            garment_source_images[gid] = _flatten_rgba_on_white(src_arr)
                    except Exception as src_exc:
                        log(
                            f"WARN failed to load garment_source_image_uri={src_uri} "
                            f"for garment_id={gid}; falling back to cutout: {src_exc}"
                        )

        for idx, acc in enumerate(accessories):
            if not isinstance(acc, dict):
                continue
            aid = str(acc.get("garment_id", f"acc_{idx}"))
            if aid in garment_images:
                continue
            a_uri = acc.get("image_uri") or (acc.get("garment") or {}).get("imageUri")
            a_arr = _load_image_rgb(
                a_uri, self.supa, fallback_color=palette[(len(layers) + idx) % len(palette)]
            )
            garment_images[aid] = _flatten_rgba_on_white(a_arr)

        if engine in ("track1_qwen", "auto"):
            t1_layers = list(layers) + [
                {**a, "slot": "accessories"} for a in accessories if isinstance(a, dict)
            ]
            res = self.track1_qwen.render_outfit(
                avatar_rgb=avatar_rgb,
                garment_images_by_id=garment_images,
                raw_layers=t1_layers,
                raw_styling=styling,
                px_per_cm=px_per_cm,
                fit_deltas=fit_deltas,
                seed=seed,
            )
            render_uri = self._save_and_upload_png(res.render_rgb, job_id, "outfit_render.png")
            # H4 debug frame uploads (zero extra GPU cost).
            for _fname, _rgb in getattr(res, "debug_frames", {}).items():
                try:
                    self._save_and_upload_png(_rgb, job_id, _fname)
                    print(f"[a2-worker] debug frame uploaded: {_fname}")
                except Exception as _dbg_exc:
                    print(f"[a2-worker] WARN debug upload {_fname} failed: {_dbg_exc}")
            out_qa = res.inter_pass_qa
            engine_used = res.engine_used
            extra = {
                "seed": seed,
                "stages_run": res.stages_run,
                "latency_sec": res.latency_sec,
                "prompt_used": res.prompt_used,
                "pixel_lock_stats": res.pixel_lock_stats,
            }

        elif engine == "track1_flux2_klein":
            res = self.track1_flux2.render_outfit(
                avatar_rgb=avatar_rgb,
                garment_images_by_id=garment_images,
                raw_layers=layers,
                raw_styling=styling,
                px_per_cm=px_per_cm,
                fit_deltas=fit_deltas,
                seed=seed,
            )
            render_uri = self._save_and_upload_png(res.render_rgb, job_id, "outfit_render.png")
            out_qa = res.inter_pass_qa
            engine_used = res.engine_used
            extra = {
                "seed": seed,
                "stages_run": res.stages_run,
                "latency_sec": res.latency_sec,
                "prompt_used": res.prompt_used,
                "pixel_lock_stats": res.pixel_lock_stats,
            }

        elif engine.startswith("track2_dag") or engine.startswith("track2_vton"):
            backend = self._select_track2_backend(engine, payload.get("vton_provider"))
            dag = Track2OcclusionDAG(
                self.vram,
                self.perception,
                backend=backend,
                track1_fallback=self.track1_qwen,
                synthetic_mode=self.config.synthetic_mode,
            )

            def _progress(stage_label: str, qa_dict: Dict[str, Any]) -> None:
                if self.supa is not None:
                    try:
                        self.supa.update_job(
                            job_id,
                            {"stage": stage_label, "inter_pass_qa": qa_dict},
                        )
                    except Exception:
                        pass

            # track2_vton evaluates Track 2 directly without silently escalating to Track 1
            allow_esc = bool(
                payload.get("allow_track1_escalation", engine.startswith("track2_dag"))
            )
            prefix_cache_engine = str(payload.get("engine") or job.get("engine") or "track2_vton")
            prefix_engine_ver = str(
                payload.get("engine_version")
                or os.environ.get("APPROACH2_ENGINE_VERSION")
                or "a2-v2.0"
            )
            prefix_outfit_base = str(payload.get("outfit_id") or job.get("outfit_id") or job_id)

            _prefix_lookup = None
            _prefix_load_image = None
            _prefix_store = None
            _layer_lookup = None
            _layer_store = None
            if self.supa is not None and avatar_id:
                if not bool(payload.get("force_rerender", False)):
                    def _prefix_lookup(pkey: str, cache_eng: str) -> Optional[Dict[str, Any]]:
                        return self.supa.get_render_cache(pkey, engine=cache_eng)

                    def _prefix_load_image(uri: str) -> Optional[np.ndarray]:
                        return _load_image_rgb_strict(uri, self.supa)

                def _prefix_store(
                    pass_idx: int,
                    pkey: str,
                    cache_eng: str,
                    rgb: np.ndarray,
                    meta: Dict[str, Any],
                ) -> None:
                    prefix_uri = self._save_and_upload_png(
                        rgb, job_id, f"pass_{pass_idx}_prefix.png"
                    )
                    self.supa.upsert_render_cache(
                        cache_key=pkey,
                        outfit_id=f"{prefix_outfit_base}:pass_{pass_idx}",
                        engine=cache_eng,
                        render_uri=prefix_uri,
                        inter_pass_qa=meta,
                    )

                def _layer_lookup(lkey: str, cache_eng: str) -> Optional[Dict[str, Any]]:
                    return self.supa.get_render_cache(lkey, engine=cache_eng)

                def _layer_store(
                    z_index: int,
                    slot: str,
                    garment_id: str,
                    lkey: str,
                    cache_eng: str,
                    rgba: np.ndarray,
                    meta: Dict[str, Any],
                ) -> str:
                    safe_gid = re.sub(r"[^A-Za-z0-9._-]", "_", str(garment_id or "garment"))
                    safe_slot = re.sub(r"[^A-Za-z0-9._-]", "_", str(slot or "layer"))
                    variant = str(meta.get("variant") or "plain").strip().lower()
                    av_hash = str(meta.get("avatar_hash") or "")
                    if variant == "context":
                        ctx_hash = str(
                            meta.get("context_hash")
                            or compute_context_hash(meta.get("rendered_over") or [])
                        ).strip()
                        filename = f"layer_{int(z_index)}_{safe_slot}_{safe_gid}_ctx_{ctx_hash}.png"
                        layer_outfit_id = f"layer:{av_hash}:{garment_id}:ctx:{ctx_hash}"
                    else:
                        filename = f"layer_{int(z_index)}_{safe_slot}_{safe_gid}.png"
                        layer_outfit_id = f"layer:{av_hash}:{garment_id}"
                    layer_uri = self._save_and_upload_png(rgba, job_id, filename)
                    self.supa.upsert_render_cache(
                        cache_key=lkey,
                        outfit_id=layer_outfit_id,
                        engine=cache_eng,
                        render_uri=layer_uri,
                        inter_pass_qa=meta,
                    )
                    return layer_uri

            dag_res = dag.render_outfit(
                avatar_rgb=avatar_rgb,
                garment_images_by_id=garment_images,
                garment_source_images_by_id=garment_source_images,
                raw_layers=layers,
                raw_styling=styling,
                px_per_cm=px_per_cm,
                fit_deltas=fit_deltas,
                seed=seed,
                aspect_fix=bool(payload.get("aspect_fix", True)),
                allow_track1_escalation=allow_esc,
                upload_debug_images=bool(payload.get("upload_debug_images")),
                progress_cb=_progress,
                avatar_id=avatar_id,
                engine_version=prefix_engine_ver,
                cache_engine=prefix_cache_engine,
                prefix_cache_lookup=_prefix_lookup,
                prefix_cache_load_image=_prefix_load_image,
                prefix_cache_store=_prefix_store,
                layer_asset_lookup=_layer_lookup,
                layer_asset_store=_layer_store,
                source_combo_key=str(payload.get("cache_key") or ""),
                raw_accessories=accessories or None,
                pose_id=normalize_pose_id(payload.get("pose_id")),
            )
            render_uri = self._save_and_upload_png(dag_res.render_rgb, job_id, "outfit_render.png")
            for _fname, _rgb in getattr(dag_res, "debug_frames", {}).items():
                try:
                    self._save_and_upload_png(_rgb, job_id, _fname)
                    print(f"[a2-worker] debug frame uploaded: {_fname}")
                except Exception as _dbg_exc:
                    print(f"[a2-worker] WARN debug upload {_fname} failed: {_dbg_exc}")
            out_qa = dag_res.inter_pass_qa
            engine_used = dag_res.engine_used
            extra = {
                "seed": seed,
                "backend": dag_res.backend,
                "compiled_plan": dag_res.compiled_plan,
                "retried": dag_res.retried,
                "escalated_to_track1": dag_res.escalated_to_track1,
                "latency_sec": dag_res.latency_sec,
                "prefix_cache_hit": dag_res.prefix_cache_hit,
                "prefix_passes_skipped": dag_res.prefix_passes_skipped,
                "prefix_cache_key": dag_res.prefix_cache_key,
                "layer_assets_written": dag_res.layer_assets_written,
                "layer_assets": dag_res.layer_assets,
                **(
                    {"pass_backends": dict(dag_res.pass_backends)}
                    if dag_res.pass_backends
                    else {}
                ),
                **(
                    {"accessories_post_pass": dag_res.accessories_post_pass}
                    if dag_res.accessories_post_pass is not None
                    else {}
                ),
            }
        else:
            raise ValueError(f"Unknown engine track: {engine}")

        qa_status, qa_error = evaluate_qa_job_outcome(out_qa)
        if qa_status == "failed":
            log(f"QA GATE FAILED job={job_id}: {qa_error}")
            return {
                "status": "failed",
                "stage": "failed_qa",
                "engine": engine_used,
                "render_uri": None,
                "inter_pass_qa": out_qa,
                "result": {
                    **extra,
                    "failed_render_uri": render_uri,
                    "progress_message": qa_error,
                    "vram": self.vram.telemetry(),
                },
                "error": qa_error,
            }

        cache_key = payload.get("cache_key")
        outfit_id = payload.get("outfit_id")
        # Cache MUST be written under the REQUESTED engine name (payload.engine,
        # e.g. track2_vton) — the engine's cache lookup queries that exact name.
        # engine_used (e.g. track2_vton_fashn15) here caused a permanent
        # write/lookup mismatch: every garment cycle re-rendered instead of
        # hitting the cache (J report 2026-12-03: 3-min waits cycling garments).
        engine_for_cache = str(
            payload.get("engine") or job.get("engine") or engine_used
        )
        if self.supa is not None and cache_key and outfit_id:
            try:
                self.supa.upsert_render_cache(
                    cache_key=str(cache_key),
                    outfit_id=str(outfit_id),
                    engine=engine_for_cache,
                    render_uri=render_uri,
                    inter_pass_qa=out_qa,
                )
            except Exception as exc:
                log(f"WARN render_cache upsert failed: {exc}")

        return {
            "status": "complete",
            "stage": "complete",
            "engine": engine_used,
            "render_uri": render_uri,
            "inter_pass_qa": out_qa,
            "result": {**extra, "vram": self.vram.telemetry()},
            "error": None,
        }

    def run_loop(self, *, run_once: bool = False) -> None:
        if self.supa is None:
            raise RuntimeError("Supabase credentials missing; set SUPABASE_URL & SUPABASE_SERVICE_ROLE_KEY.")

        recovered = self.supa.recover_stale_running_jobs(self.config.stale_job_minutes)
        if recovered:
            log(f"Recovered {recovered} stale running job(s) back to pending.")

        # Arm the idle clock at READY — a pod that never claims a job must also
        # honor post_job_exit (v39 bug: last_active_ts stayed 0 forever and such
        # pods idled for hours). J directive: job done (+60s) -> pod dies.
        last_active_ts = time.time()
        # Burst-poll only while hot jobs are expected (v49 fix: `in_burst` was
        # referenced but never defined -> NameError spam in the idle branch and
        # a degraded 10s idle cadence; observed in pod log 20261204_032249).
        in_burst = False
        log(
            f"BUNDLE {self.bundle_version} worker ready (active_poll={self.config.active_poll_sec}s, "
            f"idle_poll={self.config.idle_poll_sec}s, "
            f"post_job_exit={self.config.post_job_exit_sec}s, "
            f"vram_cap={self.config.peak_vram_limit_gb}GB, "
            f"synthetic={self.config.synthetic_mode})."
        )

        while not _STOP_REQUESTED:
            try:
                pending = self.supa.fetch_next_pending_job()
                if pending is None:
                    if run_once:
                        log("No pending jobs (--once). Exiting.")
                        return
                    idle_for = time.time() - (last_active_ts or 0.0)
                    if last_active_ts > 0 and idle_for >= self.config.post_job_exit_sec:
                            log(
                                f"No work for {idle_for:.0f}s (>= post_job_exit "
                                f"{self.config.post_job_exit_sec:.0f}s); worker exiting cleanly. "
                                f"Engine idle-terminator will kill the idle pod within its own 60s budget."
                            )
                            return
                    sleep_s = self.config.active_poll_sec if in_burst else self.config.idle_poll_sec
                    time.sleep(sleep_s)
                    continue

                claimed = self.supa.claim_job(str(pending["id"]))
                if claimed is None:
                    continue

                last_active_ts = time.time()
                in_burst = True
                job_id = str(claimed["id"])
                try:
                    outcome = self.process_job(claimed)
                    # QA-aware status: fail-fast missing-avatar or catastrophic face/head
                    # QA failures are marked `failed` with explicit error/progress_message;
                    # honest semantics so clients never display a faceless render.
                    qa = outcome.get("inter_pass_qa") or {}
                    status = outcome.get("status")
                    err_msg = outcome.get("error")
                    if status is None:
                        status, qa_err = evaluate_qa_job_outcome(qa)
                        if qa_err and not err_msg:
                            err_msg = qa_err
                    result_dict = dict(outcome.get("result") or {})
                    if status == "failed" and err_msg and "progress_message" not in result_dict:
                        result_dict["progress_message"] = err_msg
                    stage = outcome.get("stage") or ("failed" if status == "failed" else "complete")
                    self.supa.update_job(
                        job_id,
                        {
                            "status": status,
                            "stage": stage,
                            "engine": outcome.get("engine", claimed.get("engine")),
                            "render_uri": None if status == "failed" else outcome.get("render_uri"),
                            "inter_pass_qa": qa,
                            "result": result_dict,
                            "error": err_msg if status == "failed" else None,
                        },
                    )
                    if status == "failed":
                        log(f"Failed job={job_id} error={err_msg} vram={self.vram.telemetry()}")
                    else:
                        log(f"Completed job={job_id} vram={self.vram.telemetry()}")
                    # B1: fire-and-forget reconcile hook on completion/failure of fanout-linked jobs
                    claimed_payload = claimed.get("payload") if isinstance(claimed.get("payload"), dict) else {}
                    claimed_sid = (
                        str(claimed_payload.get("subject_id") or "").strip()
                        or subject_id_from_avatar_id(str(claimed_payload.get("avatar_id") or ""))
                        or None
                    )
                    self._notify_engine_fanout_reconcile(
                        job_id=job_id,
                        job_type=str(claimed.get("job_type") or ""),
                        subject_id=claimed_sid,
                    )
                except Exception as job_exc:
                    tb = traceback.format_exc()
                    log(f"ERROR job={job_id}: {job_exc}\n{tb}")
                    fail_patch = format_job_exception_patch(job_exc)
                    if (fail_patch.get("result") or {}).get("disk_quota_exceeded"):
                        log(
                            f"DISK QUOTA job={job_id} du_snapshot="
                            f"{fail_patch['result']['workspace_du']}"
                        )
                    self.supa.update_job(job_id, fail_patch)
                if run_once:
                    return
            except Exception as loop_exc:
                log(f"Poll error: {loop_exc}")
                if run_once:
                    return
                time.sleep(self.config.idle_poll_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Approach 2 Self-Hosted Colab L4 GPU Worker")
    parser.add_argument("--active-poll", type=float, default=ACTIVE_POLL_SECONDS)
    parser.add_argument("--idle-poll", type=float, default=IDLE_POLL_SECONDS)
    parser.add_argument(
        "--post-job-exit",
        type=float,
        default=POST_JOB_EXIT_SECONDS,
        help="Self-extract N seconds after the last job when queue stays empty (billing stop).",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--once", action="store_true", help="Process at most one pending job and exit")
    parser.add_argument("--synthetic", action="store_true", help="Dry-run without GPU weights")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    cfg = load_worker_config(
        cache_dir=args.cache_dir,
        active_poll_sec=args.active_poll,
        idle_poll_sec=args.idle_poll,
        post_job_exit_sec=args.post_job_exit,
        synthetic_mode=args.synthetic,
    )
    if not cfg.supabase_url or not cfg.supabase_service_key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in environment."
        )

    supa = Approach2SupabaseClient(
        url=cfg.supabase_url,
        service_role_key=cfg.supabase_service_key,
        bucket=cfg.storage_bucket,
    )
    worker = Approach2Worker(cfg, supa)
    worker.run_loop(run_once=args.once)


if __name__ == "__main__":
    main()
