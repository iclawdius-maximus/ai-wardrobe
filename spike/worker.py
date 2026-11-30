"""Headless Colab GPU Worker for the AI Wardrobe Feasibility Spike.

Long-polling daemon designed to run inside Google Colab (Cell 2 of
`spike/m0_reconstruct.ipynb`) or locally with `--synthetic` for dry-runs.

Loop behavior:
  1. Polls Supabase `spike_jobs` for `status = 'pending'` every `--poll-interval`
     seconds (default: 15s).
  2. Atomically claims a pending job (`status = 'running'`).
  3. Downloads `photo_url` (if supplied) into a checkpointed subject workspace on
     Google Drive cache (`<cache_dir>/runs/<subject_id>/`).
  4. Executes the existing spike pipeline scripts in-process:
       - `m0_reconstruct` -> `m0_mhr_to_anny` -> `m0_measurements`
       - plus `m2_drape` (for M2a/M2b/M5) and `m3_compose` (for M3a/M3b/M4b/M5)
  5. Uploads produced artifacts (`.glb` meshes, band/drape/compose PNG overlays,
     and `measurements.json`) to Supabase Storage bucket `spike-artifacts`.
  6. Updates `spike_jobs` (`status = 'complete'`, `artifact_urls`) and upserts
     `spike_gates` (`ready_for_review` unless already `confirmed`).

Environment variables required:
  SUPABASE_URL              e.g. https://<project-ref>.supabase.co
  SUPABASE_SERVICE_ROLE_KEY Supabase service role key (recommended for headless worker)
                            (falls back to SUPABASE_KEY / EXPO_PUBLIC_SUPABASE_ANON_KEY)

Usage:
  python spike/worker.py --poll-interval 15
  python spike/worker.py --once --synthetic
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import signal
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import requests

# Ensure `spike/` siblings are importable whether launched from repo root or `spike/`
SPIKE_DIR = Path(__file__).resolve().parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from common import (  # noqa: E402
    atomic_write_json,
    ensure_drive_cache,
    export_glb,
    is_colab,
    patch_torch_load_compat,
    set_deterministic,
)
from m0_measurements import (  # noqa: E402
    DEFAULT_TUNING_SEEDS,
    M1B_HARD_GATE_MAE_CM,
    run_measurements_and_tuning,
)
from m0_mhr_to_anny import convert_subject  # noqa: E402
from m0_reconstruct import (  # noqa: E402
    DEFAULT_HF_REPO,
    load_sam_3d_body_estimator,
    reconstruct_subject,
)
from m2_drape import (  # noqa: E402
    STANDARD_POSES,
    aggregate_drape_sanity,
    get_pose_label,
    resolve_body_npz,
    run_drape,
)
from m3_compose import run_compose  # noqa: E402
from photo_appearance import extract_photo_appearance  # noqa: E402
from photo_texture_bake import bake_subject_texture_atlas  # noqa: E402
from photoreal_still import generate_photoreal_still  # noqa: E402

DEFAULT_BUCKET = "spike-artifacts"
DEFAULT_POLL_INTERVAL = 15.0
DEFAULT_STALE_MINUTES = 30

CONTENT_TYPES = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
}

_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    log(f"Received signal {signum}; finishing current step and shutting down cleanly...")
    _STOP_REQUESTED = True


def log(message: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] [spike-worker] {message}", flush=True)


def sanitize_segment(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in raw.strip())
    return cleaned or "subject"


def normalize_measurements(raw: Any) -> Optional[Dict[str, float]]:
    """Accept {chest, waist, hips, height} or {chest_cm, waist_cm, hips_cm, height_cm}."""
    if not isinstance(raw, dict):
        return None
    mapping = {
        "chest": "chest_cm",
        "chest_cm": "chest_cm",
        "waist": "waist_cm",
        "waist_cm": "waist_cm",
        "hips": "hips_cm",
        "hips_cm": "hips_cm",
        "height": "height_cm",
        "height_cm": "height_cm",
    }
    normalized: Dict[str, float] = {}
    for src_key, dst_key in mapping.items():
        val = raw.get(src_key)
        if val is None or val == "":
            continue
        try:
            num = float(val)
            if num > 0:
                normalized[dst_key] = num
        except (TypeError, ValueError):
            continue
    return normalized or None


def has_circumference_targets(targets: Optional[Dict[str, float]]) -> bool:
    """Return True when targets include at least one tape circumference (chest/waist/hips)."""
    if not targets:
        return False
    return any(
        targets.get(k) is not None and float(targets[k]) > 0
        for k in ("chest_cm", "waist_cm", "hips_cm")
    )


class SupabaseRestClient:
    """Minimal, dependency-light Supabase PostgREST + Storage client using `requests`."""

    def __init__(self, url: str, api_key: str, bucket: str = DEFAULT_BUCKET, timeout: int = 60):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.bucket = bucket
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
        })

    def _rest(self, path: str) -> str:
        return f"{self.url}/rest/v1/{path.lstrip('/')}"

    def recover_stale_running_jobs(self, stale_minutes: int) -> int:
        """Reset jobs left in `running` from a crashed Colab runtime back to `pending`."""
        if stale_minutes <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=stale_minutes)).isoformat()
        resp = self.session.patch(
            self._rest("spike_jobs"),
            params={
                "status": "eq.running",
                "updated_at": f"lt.{cutoff}",
            },
            headers={
                "Content-Type": "application/json",
                "Prefer": "return=representation",
            },
            json={
                "status": "pending",
                "progress_message": "Re-queued automatically after worker restart",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        return len(rows) if isinstance(rows, list) else 0

    def fetch_next_pending_job(self) -> Optional[Dict[str, Any]]:
        resp = self.session.get(
            self._rest("spike_jobs"),
            params={
                "select": "*",
                "status": "eq.pending",
                "order": "created_at.asc",
                "limit": "1",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0]
        return None

    def claim_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Atomically transition `pending -> running` to avoid double-processing."""
        resp = self.session.patch(
            self._rest("spike_jobs"),
            params={
                "id": f"eq.{job_id}",
                "status": "eq.pending",
            },
            headers={
                "Content-Type": "application/json",
                "Prefer": "return=representation",
            },
            json={
                "status": "running",
                "progress_message": "Claimed by Colab GPU worker",
                "error": None,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0]
        return None

    def update_job(self, job_id: str, payload: Dict[str, Any]) -> None:
        resp = self.session.patch(
            self._rest("spike_jobs"),
            params={"id": f"eq.{job_id}"},
            headers={"Content-Type": "application/json", "Prefer": "return=minimal"},
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def get_gate_row(self, gate: str) -> Optional[Dict[str, Any]]:
        resp = self.session.get(
            self._rest("spike_gates"),
            params={"select": "*", "gate": f"eq.{gate}", "limit": "1"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = resp.json()
        return rows[0] if isinstance(rows, list) and rows else None

    def sync_gate_ready(
        self,
        gate: str,
        job_id: str,
        artifact_urls: Dict[str, Any],
        metrics: Dict[str, Any],
        summary: str,
        hard_gate_passed: Optional[bool] = None,
    ) -> None:
        """Update `spike_gates` with latest artifacts without un-confirming a confirmed gate."""
        existing = self.get_gate_row(gate)
        if existing and existing.get("status") == "confirmed":
            next_status = "confirmed"
        elif hard_gate_passed is False:
            next_status = "failed"
        else:
            next_status = "ready_for_review"
        payload = {
            "gate": gate,
            "status": next_status,
            "latest_job_id": job_id,
            "artifact_urls": artifact_urls,
            "metrics": metrics,
            "summary": summary,
        }
        resp = self.session.post(
            self._rest("spike_gates"),
            params={"on_conflict": "gate"},
            headers={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()

    def upload_file(self, local_path: Path, object_path: str) -> str:
        """Upload a local file to `self.bucket` (upsert) and return its public URL."""
        local_path = Path(local_path)
        ext = local_path.suffix.lower()
        content_type = CONTENT_TYPES.get(ext) or mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
        encoded_path = "/".join(quote(seg, safe="") for seg in object_path.strip("/").split("/"))
        upload_url = f"{self.url}/storage/v1/object/{self.bucket}/{encoded_path}"

        with open(local_path, "rb") as f:
            data = f.read()

        resp = self.session.post(
            upload_url,
            headers={
                "Content-Type": content_type,
                "x-upsert": "true",
            },
            data=data,
            timeout=max(self.timeout, 120),
        )
        if resp.status_code not in (200, 201):
            raise RuntimeError(
                f"Storage upload failed ({resp.status_code}) for {object_path}: {resp.text[:300]}"
            )
        return f"{self.url}/storage/v1/object/public/{self.bucket}/{encoded_path}"

    def download_photo(self, photo_url: str, dest_dir: Path, filename_stem: str = "input_photo") -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        parsed = urlparse(photo_url)
        ext = Path(parsed.path).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        dest_path = dest_dir / f"{filename_stem}{ext}"
        resp = requests.get(photo_url, timeout=self.timeout)
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            f.write(resp.content)
        return dest_path


class SpikeJobWorker:
    """Executes queued `spike_jobs` using the existing M0–M3 pipeline modules."""

    def __init__(
        self,
        client: SupabaseRestClient,
        out_dir: Path,
        cache_dir: Path,
        hf_repo_id: str = DEFAULT_HF_REPO,
        synthetic: bool = False,
        force: bool = False,
    ):
        self.client = client
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir)
        self.hf_repo_id = hf_repo_id
        self.synthetic = synthetic
        self.force = force
        self._estimator: Optional[Any] = None

    def _get_estimator(self) -> Optional[Any]:
        if self.synthetic:
            return None
        if self._estimator is None:
            log(f"Loading SAM 3D Body estimator ({self.hf_repo_id}) from cache {self.cache_dir}...")
            self._estimator = load_sam_3d_body_estimator(self.hf_repo_id, self.cache_dir)
            log("SAM 3D Body estimator loaded and cached in GPU memory.")
        return self._estimator

    def _set_progress(self, job_id: str, message: str) -> None:
        log(f"[job {job_id[:8]}] {message}")
        try:
            self.client.update_job(job_id, {"progress_message": message})
        except Exception as exc:
            log(f"[job {job_id[:8]}] Warning: failed to update progress_message: {exc}")

    def _maybe_upload(
        self,
        local_path: Optional[str],
        prefix: str,
        remote_name: str,
    ) -> Optional[str]:
        if not local_path:
            return None
        p = Path(local_path)
        if not p.exists():
            return None
        url = self.client.upload_file(p, f"{prefix}/{remote_name}")
        log(f"  uploaded {p.name} -> {url}")
        return url

    def process_job(self, job: Dict[str, Any]) -> None:
        job_id = str(job["id"])
        gate = str(job.get("gate") or "M0a")
        subject_id = sanitize_segment(str(job.get("subject_id") or f"subject_{job_id[:6]}"))
        photo_url = job.get("photo_url")
        targets = normalize_measurements(job.get("measurements"))

        log(
            f"=== Starting job {job_id} | gate={gate} | subject={subject_id} | "
            f"photo={'yes' if photo_url else 'no'} | targets={targets or 'none'} ==="
        )
        set_deterministic(42)

        subject_dir = self.out_dir / subject_id
        subject_dir.mkdir(parents=True, exist_ok=True)
        artifact_prefix = f"runs/{subject_id}/{job_id}"
        stage_timings: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        try:
            # 1. Download primary + optional multi-view photos (zero-migration `_photo_urls` inside measurements)
            image_path: Optional[Path] = None
            raw_meas = job.get("measurements") if isinstance(job.get("measurements"), dict) else {}
            multi_urls = job.get("photo_urls") or raw_meas.get("_photo_urls") or {}
            if not isinstance(multi_urls, dict):
                multi_urls = {}

            front_url = photo_url or multi_urls.get("front")
            view_photo_paths: Dict[str, Path] = {}
            inputs_dir = subject_dir / "inputs" / job_id
            if front_url:
                self._set_progress(job_id, "Downloading subject photo(s)...")
                image_path = self.client.download_photo(str(front_url), inputs_dir, filename_stem="input_photo")
                view_photo_paths["front"] = image_path
                log(f"[job {job_id[:8]}] Downloaded front photo to {image_path}")
            for vkey in ("right", "back", "left", "portrait"):
                vurl = multi_urls.get(vkey)
                if vurl and isinstance(vurl, str) and vurl.strip():
                    try:
                        vpath = self.client.download_photo(vurl.strip(), inputs_dir, filename_stem=f"input_{vkey}")
                        view_photo_paths[vkey] = vpath
                        log(f"[job {job_id[:8]}] Downloaded {vkey} photo to {vpath}")
                    except Exception as vexc:
                        log(f"[job {job_id[:8]}] Warning: optional {vkey} photo download failed: {vexc}")

            # 2. M0a -> M0b -> M0c (+ M1b tuning when targets provided)
            # For M2a/M2b, reuse an existing tuned (M1) or untuned (M0) Anny body when
            # no new photo or measurement targets were provided.
            mhr_npz = subject_dir / "mhr_params.npz"
            anny_npz = subject_dir / "anny_mesh.npz"
            tuned_npz = subject_dir / "anny_tuned.npz"
            reuse_existing_body = (
                gate in ("M2a", "M2b")
                and image_path is None
                and not targets
                and (tuned_npz.exists() or anny_npz.exists())
                and not self.force
            )

            m0a_res: Optional[Dict[str, Any]] = None
            m0b_res: Optional[Dict[str, Any]] = None
            m0c_res: Dict[str, Any] = {}

            tuning_targets: Optional[Dict[str, float]] = None
            if not reuse_existing_body:
                need_reconstruct = bool(image_path) or not mhr_npz.exists() or gate in ("M0a", "M1a", "M5")
                if need_reconstruct:
                    if not self.synthetic and image_path is None and not mhr_npz.exists():
                        raise ValueError(
                            f"Gate {gate} requires a subject photo (`photo_url`) because no prior "
                            f"reconstruction exists for subject '{subject_id}'."
                        )
                    if image_path is not None or self.synthetic or not mhr_npz.exists():
                        self._set_progress(job_id, "Stage 1/3: Running SAM 3D Body reconstruction (M0a)...")
                        m0a_res = reconstruct_subject(
                            subject_id=subject_id,
                            image_path=image_path,
                            out_dir=self.out_dir,
                            cache_dir=self.cache_dir,
                            hf_repo_id=self.hf_repo_id,
                            synthetic=self.synthetic,
                            force=self.force or (image_path is not None),
                            estimator=self._get_estimator(),
                        )
                        if m0a_res.get("metrics"):
                            stage_timings.append(m0a_res["metrics"])

                need_anny = bool(m0a_res) or not anny_npz.exists() or gate in ("M0a", "M0b", "M0c", "M1a", "M1b", "M4a", "M5")
                if need_anny:
                    self._set_progress(job_id, "Stage 2/3: Converting Meta MHR -> Naver Anny (M0b)...")
                    m0b_res = convert_subject(
                        mhr_npz=mhr_npz,
                        subject_id=subject_id,
                        out_dir=self.out_dir,
                        cache_dir=self.cache_dir,
                        synthetic=self.synthetic,
                        force=self.force or bool(m0a_res),
                    )
                    if m0b_res.get("metrics"):
                        stage_timings.append(m0b_res["metrics"])

                has_circ_targets = has_circumference_targets(targets)
                if gate == "M1b" and not has_circ_targets:
                    raise ValueError(
                        "Gate M1b requires target tape measurements (chest, waist, or hips in cm) in the job payload."
                    )

                # Backward-compatible with M0 jobs: M0 jobs without measurements run extraction only.
                # For M1a/M1b (or any job supplying circumference targets), run multi-seed Anny tuning.
                should_run_tuning = has_circ_targets or (bool(targets) and gate not in ("M0a", "M0b", "M0c"))
                tuning_targets = targets if should_run_tuning else None

                self._set_progress(
                    job_id,
                    f"Stage 3/3: Running {gate} multi-seed measurement tuning ({len(DEFAULT_TUNING_SEEDS)} seeds)..."
                    if tuning_targets
                    else "Stage 3/3: Extracting ISO 8559-1 measurements (M0c)...",
                )
                m0c_res = run_measurements_and_tuning(
                    anny_dir=subject_dir,
                    subject_id=subject_id,
                    targets=tuning_targets,
                    synthetic=self.synthetic,
                    force=self.force or bool(m0b_res) or bool(tuning_targets),
                    seeds=DEFAULT_TUNING_SEEDS if tuning_targets else None,
                )
                if m0c_res.get("metrics"):
                    stage_timings.append({
                        "stage": m0c_res["metrics"].get("stage", "m0c_m1b"),
                        "elapsed_sec": m0c_res["metrics"].get("elapsed_sec", 0.0),
                        "estimated_cost_usd": m0c_res["metrics"].get("estimated_cost_usd", 0.0),
                    })

                if tuning_targets and not tuned_npz.exists():
                    raise RuntimeError(
                        f"Measurement tuning completed for {subject_id} ({gate}) but did not produce {tuned_npz}."
                    )

            body_npz_for_drape, body_source_for_drape = resolve_body_npz(
                tuned_npz if tuned_npz.exists() else anny_npz,
                subject_dir=subject_dir,
            )

            # 2b. M-R2 photo appearance + M-R5 multi-view photo texture projection (strictly post-M1b, read-only on body)
            appearance_data: Optional[Dict[str, Any]] = None
            bake_res: Optional[Dict[str, Any]] = None
            appearance_json_path = subject_dir / "appearance.json"
            if image_path is not None and body_npz_for_drape.exists():
                try:
                    import numpy as np_worker

                    self._set_progress(job_id, "Baking M-R2/M-R5 photo appearance & skin UV atlas...")
                    bdata = np_worker.load(body_npz_for_drape)
                    b_verts = np_worker.asarray(bdata["vertices"], dtype=np_worker.float32)
                    b_faces = np_worker.asarray(bdata["faces"], dtype=np_worker.int32)
                    mhr_meta_front: Optional[Dict[str, Any]] = None
                    if mhr_npz.exists():
                        mdata = np_worker.load(mhr_npz)
                        mhr_meta_front = {k: np_worker.asarray(mdata[k]) for k in mdata.files}

                    appearance_data = extract_photo_appearance(
                        photo_path=image_path,
                        anny_verts=b_verts,
                        anny_faces=b_faces,
                        mhr_verts=mhr_meta_front.get("vertices") if mhr_meta_front else None,
                        mhr_faces=mhr_meta_front.get("faces") if mhr_meta_front else None,
                        mhr_meta=mhr_meta_front,
                        out_json=appearance_json_path,
                    )
                    bake_views: List[Dict[str, Any]] = [
                        {"name": "front", "photo_path": image_path, "mhr_meta": mhr_meta_front}
                    ]
                    for vname in ("right", "back", "left"):
                        if vname in view_photo_paths:
                            bake_views.append({"name": vname, "photo_path": view_photo_paths[vname]})

                    bake_res = bake_subject_texture_atlas(
                        anny_verts=b_verts,
                        anny_faces=b_faces,
                        views=bake_views,
                        out_dir=subject_dir / "textures",
                        appearance=appearance_data,
                    )
                    stage_timings.append({
                        "stage": "mr5_photo_texture_bake",
                        "elapsed_sec": bake_res["diagnostics"].get("elapsed_sec", 0.0),
                        "estimated_cost_usd": 0.0005,
                    })
                    log(
                        f"[job {job_id[:8]}] M-R5 atlas baked ({bake_res['diagnostics']['view_count']} view(s), "
                        f"exposed_skin={bake_res['diagnostics']['exposed_skin_coverage_pct']}%, "
                        f"{bake_res['diagnostics']['albedo_jpeg_kb']}KB)"
                    )
                except Exception as bake_exc:
                    log(f"[job {job_id[:8]}] Warning: M-R5 photo texture bake skipped: {bake_exc}")

            # 3. Optional downstream M2 drape / M3 compose stages when requested by gate
            m2_res: Optional[Dict[str, Any]] = None
            m3_res: Optional[Dict[str, Any]] = None
            drape_summary: Optional[Dict[str, Any]] = None
            drape_pose_urls: Dict[str, Optional[str]] = {}

            if gate in ("M2a", "M2b"):
                poses = list(STANDARD_POSES)
                live_poses: List[Dict[str, Any]] = [
                    {
                        "pose": p,
                        "label": get_pose_label(p),
                        "status": "pending",
                        "glb_url": None,
                        "elapsed_sec": None,
                        "error": None,
                        "sanity": None,
                    }
                    for p in poses
                ]
                pose_index = {p: idx for idx, p in enumerate(poses)}

                def _push_live_drape_progress(progress_msg: str) -> None:
                    done_count = sum(1 for item in live_poses if item["status"] == "complete")
                    partial_drape = {
                        "gate": gate,
                        "garment_type": "tee",
                        "garment_source": "bundled_standin_quad_tee",
                        "is_stand_in": True,
                        "body_source": body_source_for_drape,
                        "engine": "pbd",
                        "contact_sheet_url": None,
                        "total_poses": len(poses),
                        "completed_poses": done_count,
                        "all_poses_complete": False,
                        "sanity_check": aggregate_drape_sanity(live_poses) if done_count > 0 else None,
                        "poses": live_poses,
                    }
                    log(f"[job {job_id[:8]}] {progress_msg}")
                    try:
                        self.client.update_job(
                            job_id,
                            {
                                "progress_message": progress_msg,
                                "artifact_urls": {"drape": partial_drape},
                            },
                        )
                    except Exception as exc:
                        log(f"[job {job_id[:8]}] Warning: failed to push per-pose drape progress: {exc}")

                def _on_pose_event(
                    pose_name: str,
                    status: str,
                    idx: int,
                    total: int,
                    entry: Optional[Dict[str, Any]],
                ) -> None:
                    slot = live_poses[pose_index[pose_name]]
                    slot["status"] = status
                    label = slot["label"]
                    if status == "running":
                        _push_live_drape_progress(
                            f"Draping {gate} ({body_source_for_drape} body): pose {idx + 1}/{total} ({label})..."
                        )
                    elif status == "complete" and entry:
                        uploaded_url = self._maybe_upload(
                            entry.get("draped_glb"),
                            artifact_prefix,
                            f"{gate.lower()}_{pose_name}_draped.glb",
                        )
                        drape_pose_urls[pose_name] = uploaded_url
                        slot["glb_url"] = uploaded_url
                        slot["elapsed_sec"] = entry.get("elapsed_sec")
                        slot["sanity"] = entry.get("sanity")
                        slot["error"] = None
                        done_count = sum(1 for item in live_poses if item["status"] == "complete")
                        sanity_flag = "OK" if (entry.get("sanity") or {}).get("passed") else "WARN"
                        _push_live_drape_progress(
                            f"Draping {gate}: {done_count}/{total} poses complete ({label}: sanity {sanity_flag})"
                        )
                    elif status == "failed" and entry:
                        slot["error"] = entry.get("error")
                        slot["elapsed_sec"] = entry.get("elapsed_sec")
                        _push_live_drape_progress(
                            f"Draping {gate}: pose {label} failed ({entry.get('error')})"
                        )

                _push_live_drape_progress(
                    f"Starting {gate} 4-pose garment drape ({body_source_for_drape} Anny body)..."
                )
                m2_res = run_drape(
                    body_npz=body_npz_for_drape,
                    subject_id=subject_id,
                    garment_type="tee",
                    poses=poses,
                    out_dir=self.out_dir,
                    engine="pbd",
                    force=self.force,
                    on_pose_event=_on_pose_event,
                    gate_id=gate,
                )
                if m2_res.get("metrics"):
                    stage_timings.append({
                        "stage": m2_res["metrics"].get("stage", "m2_drape"),
                        "elapsed_sec": m2_res["metrics"].get("elapsed_sec", 0.0),
                        "estimated_cost_usd": m2_res["metrics"].get("estimated_cost_usd", 0.0),
                    })
            elif gate == "M5":
                self._set_progress(job_id, "Running physics garment drape (M5: a_pose)...")
                m2_res = run_drape(
                    body_npz=body_npz_for_drape,
                    subject_id=subject_id,
                    garment_type="tee",
                    poses=["a_pose"],
                    out_dir=self.out_dir,
                    engine="pbd",
                    force=self.force,
                )
                if m2_res.get("metrics"):
                    stage_timings.append({
                        "stage": m2_res["metrics"].get("stage", "m2_drape"),
                        "elapsed_sec": m2_res["metrics"].get("elapsed_sec", 0.0),
                        "estimated_cost_usd": m2_res["metrics"].get("estimated_cost_usd", 0.0),
                    })
                run_drape(
                    body_npz=body_npz_for_drape,
                    subject_id=subject_id,
                    garment_type="pants",
                    poses=["a_pose"],
                    out_dir=self.out_dir,
                    engine="pbd",
                    force=self.force,
                )

            photoreal_res: Optional[Dict[str, Any]] = None
            photoreal_cfg = raw_meas.get("_photoreal") if isinstance(raw_meas.get("_photoreal"), dict) else {}
            want_photoreal = bool(photoreal_cfg.get("enabled")) or gate == "M5"

            if gate in ("M3a", "M3b", "M4b", "M5"):
                layers = ["pants", "tee"] if gate in ("M3a", "M5") else ["pants", "tee", "jacket"]
                self._set_progress(job_id, f"Running deterministic multi-garment composition ({' + '.join(layers)})...")
                m3_res = run_compose(
                    body_npz=body_npz_for_drape,
                    subject_id=subject_id,
                    layers=layers,
                    tuck_mode="untucked",
                    pose_name="a_pose",
                    out_dir=self.out_dir,
                    seed=42,
                    force=self.force,
                    input_photo=image_path,
                    export_gbuffers=want_photoreal,
                )
                if m3_res.get("report", {}).get("timing"):
                    stage_timings.append(m3_res["report"]["timing"])

                gbuf_dir = (m3_res.get("outputs") or {}).get("gbuffer_dir")
                if want_photoreal and gbuf_dir:
                    try:
                        head_mode = str(photoreal_cfg.get("head_mode") or "sculptural")
                        pr_backend = str(photoreal_cfg.get("backend") or "auto")
                        portrait_ref = view_photo_paths.get("portrait") or image_path
                        self._set_progress(
                            job_id,
                            f"Running M-R7b photoreal still render (backend={pr_backend}, head_mode={head_mode})...",
                        )
                        photoreal_res = generate_photoreal_still(
                            gbuffer_dir=Path(gbuf_dir),
                            out_dir=subject_dir / "photoreal" / job_id,
                            backend=pr_backend,
                            head_mode=head_mode,
                            portrait_path=portrait_ref,
                            appearance=appearance_data,
                            seed=42,
                        )
                        stage_timings.append({
                            "stage": "mr7b_photoreal_still",
                            "elapsed_sec": photoreal_res.get("elapsed_sec", 0.0),
                            "estimated_cost_usd": photoreal_res.get("estimated_cost_usd", 0.0),
                        })
                    except Exception as pr_exc:
                        log(f"[job {job_id[:8]}] Warning: M-R7b photoreal still skipped: {pr_exc}")

            # 4. Build consolidated measurements JSON and upload all artifacts to Supabase Storage
            self._set_progress(job_id, "Uploading 3D meshes, overlays, and measurement JSON...")

            m0c_metrics = m0c_res.get("metrics", {})
            m1b_data = m0c_metrics.get("m1b") or {}
            did_tune = bool(tuning_targets and m1b_data)
            tuned_params_path = subject_dir / "anny_tuned_params.json"
            tuned_measurements = None
            if did_tune and tuned_params_path.exists():
                tuned_params = json.loads(tuned_params_path.read_text(encoding="utf-8"))
                tuned_measurements = tuned_params.get("measurements_after")

            measurements_summary: Dict[str, Any] = {
                "subject_id": subject_id,
                "gate": gate,
                "untuned": m0c_metrics.get("untuned_measurements") or {},
                "tuned": tuned_measurements,
                "targets": tuning_targets,
                "mae_before_cm": (
                    m1b_data.get("mae_before_cm")
                    if m1b_data.get("mae_before_cm") is not None
                    else (m1b_data.get("before_tuning") or {}).get("mae_cm")
                ),
                "mae_after_cm": (
                    m1b_data.get("mae_after_cm")
                    if m1b_data.get("mae_after_cm") is not None
                    else (m1b_data.get("after_tuning") or {}).get("mae_cm")
                ),
                "mae_reduction_cm": m1b_data.get("mae_reduction_cm"),
                "hard_gate_threshold_cm": m1b_data.get("hard_gate_threshold_cm", M1B_HARD_GATE_MAE_CM),
                "passes_m1b_gate": m1b_data.get("passed") if did_tune else None,
                "verdict": m1b_data.get("verdict") if did_tune else None,
                "go_no_go": m1b_data.get("go_no_go") if did_tune else None,
                "rows": (m1b_data.get("after_tuning") or {}).get("rows") or [],
                "before_rows": (m1b_data.get("before_tuning") or {}).get("rows") or [],
                "before_after_table": m1b_data.get("before_after_table") or [],
                "multi_seed": m1b_data.get("multi_seed") if did_tune else None,
                "tuning_backend": m1b_data.get("tuning_backend") if did_tune else None,
                "tuned_npz_generated": bool(did_tune and tuned_npz.exists()),
                "synthetic": self.synthetic,
            }
            measurements_json_path = subject_dir / f"measurements_{job_id}.json"
            atomic_write_json(measurements_json_path, measurements_summary)

            m0a_out = (m0a_res or {}).get("outputs") or {}
            m0b_out = (m0b_res or {}).get("outputs") or {}
            m0c_out = (m0c_res or {}).get("outputs") or {}

            mhr_glb_url = self._maybe_upload(
                str(subject_dir / "mhr_mesh.glb"), artifact_prefix, "mhr_mesh.glb"
            )
            anny_glb_url = self._maybe_upload(
                str(subject_dir / "anny_mesh.glb"), artifact_prefix, "anny_mesh.glb"
            )
            tuned_glb_url = self._maybe_upload(
                m0c_out.get("tuned_glb"), artifact_prefix, "anny_tuned.glb"
            )

            drape_glb_url: Optional[str] = None
            contact_sheet_url: Optional[str] = None
            if m2_res:
                m2_out = m2_res.get("outputs") or {}
                m2_metrics = m2_res.get("metrics") or {}
                poses_out = m2_out.get("poses") or {}
                ordered_pose_names = list(m2_metrics.get("poses") or poses_out.keys())

                contact_sheet_url = self._maybe_upload(
                    m2_out.get("contact_sheet_png") or m2_out.get("sheet_png"),
                    artifact_prefix,
                    f"{gate.lower()}_contact_sheet.png",
                )
                drape_metrics_url = self._maybe_upload(
                    m2_out.get("metrics_json"),
                    artifact_prefix,
                    f"{gate.lower()}_drape_metrics.json",
                )

                pose_artifacts: List[Dict[str, Any]] = []
                for pose_name in ordered_pose_names:
                    pose_info = poses_out.get(pose_name) or {}
                    pose_status = str(pose_info.get("status") or ("complete" if pose_info.get("draped_glb") else "failed"))
                    glb_url = drape_pose_urls.get(pose_name)
                    if not glb_url and pose_status == "complete":
                        glb_url = self._maybe_upload(
                            pose_info.get("draped_glb"),
                            artifact_prefix,
                            f"{gate.lower()}_{pose_name}_draped.glb",
                        )
                    if glb_url and drape_glb_url is None:
                        drape_glb_url = glb_url
                    pose_artifacts.append({
                        "pose": pose_name,
                        "label": pose_info.get("label") or get_pose_label(pose_name),
                        "status": pose_status,
                        "glb_url": glb_url,
                        "elapsed_sec": pose_info.get("elapsed_sec"),
                        "error": pose_info.get("error"),
                        "sanity": pose_info.get("sanity"),
                    })

                completed_pose_count = sum(1 for p in pose_artifacts if p["status"] == "complete")
                total_pose_count = len(pose_artifacts)
                sanity_rollup = m2_metrics.get("sanity_check") or aggregate_drape_sanity(pose_artifacts)

                drape_summary = {
                    "gate": gate,
                    "garment_type": m2_metrics.get("garment_type", "tee"),
                    "garment_source": m2_metrics.get("garment_source", "bundled_standin_quad_tee"),
                    "is_stand_in": bool(m2_metrics.get("is_stand_in", True)),
                    "body_source": m2_metrics.get("body_source", body_source_for_drape),
                    "engine": m2_metrics.get("engine", "pbd"),
                    "contact_sheet_url": contact_sheet_url,
                    "metrics_json_url": drape_metrics_url,
                    "total_poses": total_pose_count,
                    "completed_poses": completed_pose_count,
                    "all_poses_complete": (
                        completed_pose_count == total_pose_count and total_pose_count > 0
                    ),
                    "elapsed_sec": m2_metrics.get("elapsed_sec"),
                    "estimated_cost_usd": m2_metrics.get("estimated_cost_usd"),
                    "within_budget": m2_metrics.get("within_budget"),
                    "sanity_check": sanity_rollup,
                    "poses": pose_artifacts,
                }

            dressed_glb_url: Optional[str] = None
            mobile_glb_url: Optional[str] = None
            if m3_res:
                m3_outputs = m3_res.get("outputs") or {}
                dressed_local = m3_outputs.get("dressed_glb")
                mobile_local = m3_outputs.get("mobile_glb") or dressed_local
                dressed_glb_url = self._maybe_upload(
                    dressed_local,
                    artifact_prefix,
                    f"{gate.lower()}_dressed_avatar.glb",
                )
                if mobile_local and mobile_local != dressed_local:
                    mobile_glb_url = self._maybe_upload(
                        mobile_local,
                        artifact_prefix,
                        f"{gate.lower()}_mobile_avatar.glb",
                    )
                else:
                    mobile_glb_url = dressed_glb_url

            overlays: List[Dict[str, str]] = []

            overlay_candidates: List[Tuple[str, Optional[str], str]] = [
                ("M0a — SAM 3D Body MHR", m0a_out.get("preview_png"), "m0a_reconstruct.png"),
                ("M0b — MHR vs Naver Anny", m0b_out.get("preview_png"), "m0b_mhr_vs_anny.png"),
                ("M0c — Circumference Bands", m0c_out.get("m0c_preview_png"), "m0c_measurements.png"),
            ]
            if did_tune:
                overlay_candidates.append(
                    ("M1b — Before/After Tuning Overlay", m0c_out.get("m1b_preview_png"), "m1b_tuning_overlay.png")
                )
                overlay_candidates.append(
                    ("M1b — Before/After MAE Table", m0c_out.get("m1b_mae_table_png"), "m1b_mae_table.png")
                )
            if m3_res:
                m3_out = m3_res.get("outputs") or {}
                overlay_candidates.append(
                    (f"{gate} — Multi-Garment Compose", m3_out.get("render_png"), f"{gate.lower()}_compose.png")
                )
                overlay_candidates.append(
                    (f"{gate} — Determinism Diff Frame", m3_out.get("diff_png"), f"{gate.lower()}_diff.png")
                )
                if m3_out.get("side_by_side_png"):
                    overlay_candidates.append(
                        (f"{gate} — M-R6 Side-by-Side Gate Sheet", m3_out.get("side_by_side_png"), f"{gate.lower()}_side_by_side.png")
                    )
            if photoreal_res:
                pr_out = photoreal_res.get("outputs") or {}
                if pr_out.get("photoreal_still_png"):
                    overlay_candidates.append(
                        ("M-R7b — Photoreal Digital Twin Still", pr_out.get("photoreal_still_png"), "photoreal_still.png")
                    )
                if pr_out.get("lockback_overlay_png"):
                    overlay_candidates.append(
                        ("M-R7a — Lockback QA Overlay", pr_out.get("lockback_overlay_png"), "photoreal_lockback_overlay.png")
                    )

            uploaded_by_remote: Dict[str, str] = {}
            for label, local_png, remote_png in overlay_candidates:
                url = self._maybe_upload(local_png, artifact_prefix, remote_png)
                if url:
                    overlays.append({"label": label, "url": url})
                    uploaded_by_remote[remote_png] = url

            if contact_sheet_url:
                overlays.append({"label": f"{gate} — 4-Pose Drape Contact Sheet", "url": contact_sheet_url})

            tuning_overlay_url = uploaded_by_remote.get("m1b_tuning_overlay.png")
            mae_table_url = uploaded_by_remote.get("m1b_mae_table.png")

            measurements_json_url = self._maybe_upload(
                str(measurements_json_path), artifact_prefix, "measurements.json"
            )
            accuracy_report_url = (
                self._maybe_upload(
                    m0c_out.get("accuracy_report_json"), artifact_prefix, "accuracy_report.json"
                )
                if did_tune
                else None
            )
            tuned_params_json_url = (
                self._maybe_upload(
                    m0c_out.get("tuned_params_json"), artifact_prefix, "anny_tuned_params.json"
                )
                if did_tune
                else None
            )
            determinism_json_url = (
                self._maybe_upload(
                    (m3_res.get("outputs") or {}).get("determinism_json"),
                    artifact_prefix,
                    "determinism.json",
                )
                if m3_res
                else None
            )

            # Choose the most relevant primary GLB for the requested gate
            if gate in ("M3a", "M3b", "M4b", "M5") and dressed_glb_url:
                primary_glb = dressed_glb_url
            elif gate in ("M2a", "M2b") and drape_glb_url:
                primary_glb = drape_glb_url
            elif gate in ("M1a", "M1b", "M4a") and tuned_glb_url:
                primary_glb = tuned_glb_url
            elif gate in ("M0a", "M0b") and mhr_glb_url:
                primary_glb = mhr_glb_url
            else:
                primary_glb = tuned_glb_url or anny_glb_url or mhr_glb_url or dressed_glb_url

            # Choose thumbnail matching the requested gate (latest overlay is usually the target gate)
            thumbnail_url = (
                contact_sheet_url
                if (gate in ("M2a", "M2b") and contact_sheet_url)
                else (overlays[-1]["url"] if overlays else None)
            )
            if gate == "M0a" and overlays:
                thumbnail_url = overlays[0]["url"]
            elif gate in ("M1a", "M1b") and tuning_overlay_url:
                thumbnail_url = tuning_overlay_url

            total_elapsed = round(time.perf_counter() - t0, 2)
            total_cost = round(sum(float(s.get("estimated_cost_usd", 0.0)) for s in stage_timings), 6)
            timings = {
                "total_elapsed_sec": total_elapsed,
                "total_estimated_cost_usd": total_cost,
                "stages": stage_timings,
            }

            determinism_summary = (m3_res or {}).get("report", {}).get("determinism")
            detail_mesh_qa = (m3_res or {}).get("report", {}).get("detail_mesh_qa")

            appearance_json_url = self._maybe_upload(
                str(appearance_json_path) if appearance_json_path.exists() else None,
                artifact_prefix,
                "appearance.json",
            )
            body_albedo_url = self._maybe_upload(
                (bake_res or {}).get("albedo_path"),
                artifact_prefix,
                "textures/body_albedo_1024.jpg",
            )
            bake_diagnostics_url = self._maybe_upload(
                (bake_res or {}).get("diagnostics_path"),
                artifact_prefix,
                "textures/bake_diagnostics.json",
            )
            photoreal_report_url = self._maybe_upload(
                ((photoreal_res or {}).get("outputs") or {}).get("report_json"),
                artifact_prefix,
                "photoreal_report.json",
            )
            side_by_side_url = uploaded_by_remote.get(f"{gate.lower()}_side_by_side.png")
            photoreal_still_url = uploaded_by_remote.get("photoreal_still.png")
            photoreal_overlay_url = uploaded_by_remote.get("photoreal_lockback_overlay.png")

            artifact_urls: Dict[str, Any] = {
                "primary_glb": primary_glb,
                "mhr_glb": mhr_glb_url,
                "anny_glb": anny_glb_url,
                "tuned_glb": tuned_glb_url,
                "drape_glb": drape_glb_url,
                "dressed_glb": dressed_glb_url,
                "mobile_glb": mobile_glb_url,
                "contact_sheet_url": contact_sheet_url,
                "thumbnail_url": thumbnail_url,
                "tuning_overlay_png": tuning_overlay_url,
                "mae_table_png": mae_table_url,
                "side_by_side_gate_sheet_url": side_by_side_url,
                "appearance_json": appearance_json_url,
                "body_albedo_url": body_albedo_url,
                "bake_diagnostics_url": bake_diagnostics_url,
                "bake_diagnostics": (bake_res or {}).get("diagnostics"),
                "photoreal_still_url": photoreal_still_url,
                "photoreal_lockback_overlay_url": photoreal_overlay_url,
                "photoreal_report_url": photoreal_report_url,
                "photoreal_qa": (photoreal_res or {}).get("lockback_qa"),
                "overlays": overlays,
                "measurements_json": measurements_json_url,
                "accuracy_report_json": accuracy_report_url,
                "tuned_params_json": tuned_params_json_url,
                "determinism_json": determinism_json_url,
                "measurements_summary": measurements_summary,
                "hard_gate_verdict": measurements_summary.get("verdict"),
                "go_no_go": measurements_summary.get("go_no_go"),
                "determinism": determinism_summary,
                "detail_mesh_qa": detail_mesh_qa,
                "drape": drape_summary,
                "timings": timings,
            }

            summary_parts = [f"Subject {subject_id}", f"{total_elapsed:.1f}s"]
            if drape_summary:
                sanity_info = drape_summary.get("sanity_check") or {}
                sanity_label = (
                    f"Sanity PASS (clip={sanity_info.get('total_clipping_vertices', 0)}, "
                    f"float={sanity_info.get('total_floating_vertices', 0)})"
                    if sanity_info.get("passed")
                    else (
                        f"Sanity WARN (clip_poses={sanity_info.get('clipping_poses', 0)}, "
                        f"float_poses={sanity_info.get('floating_poses', 0)})"
                    )
                )
                summary_parts.append(
                    f"Drape {drape_summary['completed_poses']}/{drape_summary['total_poses']} poses "
                    f"({drape_summary['body_source']} body)"
                )
                summary_parts.append(sanity_label)
            elif measurements_summary.get("mae_after_cm") is not None:
                mae_b = measurements_summary.get("mae_before_cm")
                mae_a = measurements_summary["mae_after_cm"]
                verdict_str = measurements_summary.get("verdict") or ("PASS" if mae_a < M1B_HARD_GATE_MAE_CM else "FAIL")
                go_str = measurements_summary.get("go_no_go") or ("GO" if verdict_str == "PASS" else "NO-GO")
                if mae_b is not None:
                    summary_parts.append(f"MAE {mae_b:.2f}->{mae_a:.2f}cm ({verdict_str}/{go_str})")
                else:
                    summary_parts.append(f"MAE {mae_a:.2f}cm ({verdict_str}/{go_str})")
            elif measurements_summary.get("untuned"):
                u = measurements_summary["untuned"]
                if "chest_cm" in u and "waist_cm" in u and "hips_cm" in u:
                    summary_parts.append(
                        f"C {u['chest_cm']} / W {u['waist_cm']} / H {u['hips_cm']} cm"
                    )
            if determinism_summary:
                summary_parts.append(
                    "Diff SOLID BLACK" if determinism_summary.get("diff_frame_solid_black") else "Diff NON-ZERO"
                )
            summary_text = " · ".join(summary_parts)

            if gate in ("M2a", "M2b") and drape_summary and not drape_summary.get("all_poses_complete"):
                failed_poses = [
                    f"{p['label']}: {p.get('error') or 'failed'}"
                    for p in drape_summary.get("poses", [])
                    if p.get("status") != "complete"
                ]
                err_msg = (
                    f"Incomplete M2 drape ({drape_summary['completed_poses']}/{drape_summary['total_poses']} poses): "
                    + "; ".join(failed_poses)
                )
                self.client.update_job(
                    job_id,
                    {
                        "status": "failed",
                        "artifact_urls": artifact_urls,
                        "progress_message": f"Incomplete ({summary_text})",
                        "error": err_msg[:2000],
                    },
                )
                log(f"!!! Job {job_id} ({gate}) incomplete: {err_msg}")
                return

            self.client.update_job(
                job_id,
                {
                    "status": "complete",
                    "artifact_urls": artifact_urls,
                    "progress_message": f"Complete ({summary_text})",
                    "error": None,
                },
            )
            self.client.sync_gate_ready(
                gate=gate,
                job_id=job_id,
                artifact_urls=artifact_urls,
                metrics={
                    "timings": timings,
                    "measurements": measurements_summary,
                    "determinism": determinism_summary,
                    "detail_mesh_qa": detail_mesh_qa,
                    "drape": drape_summary,
                },
                summary=summary_text,
                hard_gate_passed=(
                    measurements_summary.get("passes_m1b_gate")
                    if gate == "M1b"
                    else None
                ),
            )
            log(f"=== Completed job {job_id} ({gate}) in {total_elapsed:.2f}s ===")

        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            # Full traceback into the job record — the app's error view shows
            # the complete failure chain, not just the last line. This is the
            # debugging keyhole fix: every upstream frame is now visible.
            full_tb = traceback.format_exc()
            log(f"!!! Job {job_id} FAILED: {err_text}")
            log(full_tb)
            try:
                self.client.update_job(
                    job_id,
                    {
                        "status": "failed",
                        "progress_message": "Failed — see error details",
                        "error": f"{err_text}\n\n--- Full traceback ---\n{full_tb}"[:2000],
                    },
                )
            except Exception as update_exc:
                log(f"Warning: failed to persist failure status for job {job_id}: {update_exc}")

    def run_forever(
        self,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        once: bool = False,
        stale_minutes: int = DEFAULT_STALE_MINUTES,
    ) -> None:
        log(
            f"Worker started | runtime={'colab' if is_colab() else 'local'} | "
            f"mode={'synthetic' if self.synthetic else 'gpu'} | "
            f"poll_interval={poll_interval}s | out_dir={self.out_dir}"
        )

        try:
            recovered = self.client.recover_stale_running_jobs(stale_minutes)
            if recovered:
                log(f"Recovered {recovered} stale running job(s) older than {stale_minutes}m back to pending.")
        except Exception as exc:
            log(f"Warning: stale job recovery check failed: {exc}")

        idle_polls = 0
        while not _STOP_REQUESTED:
            try:
                candidate = self.client.fetch_next_pending_job()
                if candidate is None:
                    idle_polls += 1
                    if once:
                        log("No pending jobs found (--once). Exiting.")
                        return
                    if idle_polls == 1 or idle_polls % 12 == 0:
                        log(f"Waiting for pending jobs in spike_jobs (poll #{idle_polls})...")
                    time.sleep(poll_interval)
                    continue

                idle_polls = 0
                claimed = self.client.claim_job(str(candidate["id"]))
                if claimed is None:
                    log(f"Job {candidate['id']} was claimed concurrently; continuing.")
                    continue

                self.process_job(claimed)
                if once:
                    log("Processed one job (--once). Exiting.")
                    return

            except KeyboardInterrupt:
                log("Interrupted by user. Stopping worker.")
                return
            except Exception as exc:
                log(f"Poll loop error (will retry in {poll_interval}s): {exc}")
                if once:
                    raise
                time.sleep(poll_interval)

        log("Worker shut down cleanly.")


def resolve_supabase_credentials(
    cli_url: Optional[str],
    cli_key: Optional[str],
) -> Tuple[str, str]:
    url = (
        cli_url
        or os.environ.get("SUPABASE_URL")
        or os.environ.get("EXPO_PUBLIC_SUPABASE_URL")
        or ""
    ).strip()
    key = (
        cli_key
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_KEY")
        or os.environ.get("EXPO_PUBLIC_SUPABASE_ANON_KEY")
        or ""
    ).strip()

    if not url or not key:
        raise SystemExit(
            "Missing Supabase credentials. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY "
            "(or pass --supabase-url / --supabase-key)."
        )
    if not os.environ.get("SUPABASE_SERVICE_ROLE_KEY") and not cli_key:
        log(
            "Note: SUPABASE_SERVICE_ROLE_KEY not set; falling back to SUPABASE_KEY/ANON key. "
            "For headless worker writes across RLS, set SUPABASE_SERVICE_ROLE_KEY in Colab Secrets."
        )
    return url, key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless Colab GPU worker polling Supabase spike_jobs queue"
    )
    parser.add_argument("--supabase-url", type=str, default=None, help="Supabase project URL")
    parser.add_argument("--supabase-key", type=str, default=None, help="Supabase service role key")
    parser.add_argument("--bucket", type=str, default=DEFAULT_BUCKET, help="Supabase Storage bucket name")
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL,
        help="Seconds between pending job polls (default: 15)",
    )
    parser.add_argument(
        "--stale-minutes",
        type=int,
        default=DEFAULT_STALE_MINUTES,
        help="Re-queue jobs stuck in 'running' longer than this many minutes on startup",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Working/checkpoint directory (defaults to <cache_dir>/runs for Colab resumability)",
    )
    parser.add_argument("--cache-dir", type=str, default=None, help="Google Drive cache root")
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO, help="Hugging Face SAM 3D Body repo")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic CPU pipeline for testing")
    parser.add_argument("--force", action="store_true", help="Ignore local stage checkpoints")
    parser.add_argument("--once", action="store_true", help="Process at most one job and exit")
    return parser.parse_args()


def main() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Must run before any model checkpoint loads: torch>=2.6 flipped
    # torch.load to weights_only=True, which breaks MoGe2 FOV checkpoint
    # loading inside SAM 3D Body (IndexError in the weights_only unpickler).
    patch_torch_load_compat()

    args = parse_args()
    cache_dir = ensure_drive_cache(args.cache_dir)
    out_dir = args.out_dir or (cache_dir / "runs")
    supabase_url, supabase_key = resolve_supabase_credentials(args.supabase_url, args.supabase_key)

    client = SupabaseRestClient(url=supabase_url, api_key=supabase_key, bucket=args.bucket)
    worker = SpikeJobWorker(
        client=client,
        out_dir=out_dir,
        cache_dir=cache_dir,
        hf_repo_id=args.hf_repo,
        synthetic=args.synthetic,
        force=args.force,
    )
    worker.run_forever(
        poll_interval=args.poll_interval,
        once=args.once,
        stale_minutes=args.stale_minutes,
    )


if __name__ == "__main__":
    main()
