#!/usr/bin/env python3
"""Round 3 Footwear Try-On Render-Evaluate-Refine Orchestrator (Client-Side).

Fixes diagnosed in Round 2 (Render A 96e962c6, Render B b8bf4c61, iter-0..5):
  1. Mosaic/Van-Gogh corruption: outfit_render jobs inherited pod env
     APPROACH2_QWEN_PRECISION=nf4 (and RTX 4090 OOM fallback nf4_safe_all) with
     lightning_scheduler=False, whereas worker.py only applied mosaic-free steering
     (bf16/int8 + lightning_scheduler=True) on avatar_pose/garment_pose_render.
     -> Prewarm a mosaic-free GPU (A100-80 or L40-48GB) via POST /v2/prewarm and
        set existing worker payload knobs (quant_mode, lightning_scheduler, aspect_fix).
  2. Missing footwear / ankle cutoff: masking boots with flat floor/skin color caused
     BiRefNet to chop off the feet (fg_bottom_gap=15.2%), and pixel-lock restored
     footless background. Meanwhile j-timbs used a ruined 25%-opaque SegFormer cutout.
     -> Use intact 100%-opacity white-bg j-boots-1220.jpg directly as Picture 2, and
        keep full feet silhouette intact in the avatar twin.
  3. Ghost halo (ghost_ratio 0.13-0.16) & floor contact gap (3.8%-15.2%):
     ASPECT_FIX=False stretched the 775x1279 twin by +24% horizontally onto 768x1024,
     causing silhouette mismatch across pixel-lock seams.
     -> Re-frame the clean studio twin onto exact 768x1024 (1:1 aspect, zero stretch)
        with soles grounded at y=1012 (1.1% bottom gap < 2% floor_contact gate) and
        pass aspect_fix=True.

Usage:
    python3 -u runpod/render_round3.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_footwear_render as efr  # noqa: E402

ENGINE_BASE_URL = "https://ai-wardrobe-approach2-engine-v2.fly.dev"
REF_BOOTS_URI = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/test-inputs/j-boots-1220.jpg"
)
UNMASKED_TWIN_URI = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/jobs/6bf304d0-b21e-465b-b050-fad8e25b7220/avatar_twin.png"
)

OUT_DIR = Path("/tmp/loop-runs/round3")
FINAL_JSON_PATH = Path("/tmp/loop-runs/round3-final.json")

POLL_INTERVAL_SEC = 10
JOB_TIMEOUT_SEC = 780
PREWARM_HEARTBEAT_SEC = 55

# Preferred mosaic-free GPUs in priority order: (gpu_id, quant_mode)
GPU_PREFERENCE: List[Tuple[str, str]] = [
    ("NVIDIA A100 80GB PCIe", "bf16"),
    ("NVIDIA A100-SXM4-80GB", "bf16"),
    ("NVIDIA L40", "int8"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts}] [round3] {msg}", flush=True)


def _load_env_private() -> Dict[str, str]:
    env: Dict[str, str] = {}
    env_path = SCRIPT_DIR / "env.private"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "RUNPOD_API_KEY"):
        if os.environ.get(k):
            env[k] = os.environ[k].strip()
    return env


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 60,
) -> Any:
    data = None
    req_headers = {"User-Agent": "render-round3/1.0", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:600]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} {exc.reason} on {method} {url}: {body}") from exc


def _download_file(url: str, dest: Path, timeout: int = 90) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "render-round3/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def _upload_storage_png(
    supa_url: str,
    supa_key: str,
    local_path: Path,
    remote_path: str,
) -> str:
    url = f"{supa_url.rstrip('/')}/storage/v1/object/approach2-artifacts/{remote_path.lstrip('/')}"
    data = local_path.read_bytes()
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "apikey": supa_key,
            "Authorization": f"Bearer {supa_key}",
            "Content-Type": "image/png",
            "x-upsert": "true",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()
    public_url = (
        f"{supa_url.rstrip('/')}/storage/v1/object/public/"
        f"approach2-artifacts/{remote_path.lstrip('/')}"
    )
    return public_url


def _prepare_framed_avatars(out_dir: Path) -> Tuple[Path, Path]:
    """Build exact 768x1024 1:1 studio avatars grounded at y=1012 (1.1% bottom gap).

    Returns:
      (framed_intact_path, framed_neutral_feet_path)
    """
    src_path = out_dir / "evidence" / "avatar_twin_unmasked.png"
    if not src_path.exists():
        _download_file(UNMASKED_TWIN_URI, src_path)

    src = Image.open(src_path).convert("RGB")
    arr = np.asarray(src, dtype=np.uint8)
    bg = np.array([238, 240, 243], dtype=np.uint8)
    fg = np.linalg.norm(arr.astype(np.float32) - bg.astype(np.float32), axis=-1) > 18.0
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    person_h = y1 - y0 + 1

    pad = 12
    cy0, cy1 = max(0, y0 - pad), min(arr.shape[0], y1 + pad)
    cx0, cx1 = max(0, x0 - pad), min(arr.shape[1], x1 + pad)
    crop = src.crop((cx0, cy0, cx1, cy1))

    target_w, target_h = 768, 1024
    scale = 888.0 / float(person_h)
    new_cw = int(round(crop.width * scale))
    new_ch = int(round(crop.height * scale))
    resized = crop.resize((new_cw, new_ch), Image.LANCZOS)

    rel_y1 = (y1 - cy0) * scale
    paste_y = int(round(1012.0 - rel_y1))
    paste_x = (target_w - new_cw) // 2

    canvas = Image.new("RGB", (target_w, target_h), tuple(bg.tolist()))
    canvas.paste(resized, (paste_x, paste_y))
    intact_path = out_dir / "avatar_r3_framed_768x1024.png"
    canvas.save(intact_path, format="PNG")

    # Variant 2 (for fallback iter 3 if needed): neutralize ONLY dark boot pixels below
    # ankle (y >= 928) to mid-light neutral grey ~[155, 155, 160] so BiRefNet STILL
    # segments 100% of the foot silhouette against #EEF0F3 (L2 diff ~140!) while removing
    # the dark brown boot color anchor.
    arr2 = np.asarray(canvas, dtype=np.float32).copy()
    fg2 = np.linalg.norm(arr2 - bg.astype(np.float32), axis=-1) > 25.0
    boot_zone = np.zeros((target_h, target_w), dtype=bool)
    boot_zone[928:, :] = fg2[928:, :]
    # Preserve soft shading from luminance while removing dark brown hue/darkness
    if np.any(boot_zone):
        luma = 0.299 * arr2[:, :, 0] + 0.587 * arr2[:, :, 1] + 0.114 * arr2[:, :, 2]
        luma_norm = (luma - 70.0) * 0.45 + 158.0
        luma_clamped = np.clip(luma_norm, 128.0, 185.0)
        for c, offset in enumerate((0.0, 0.0, 3.0)):
            arr2[:, :, c] = np.where(boot_zone, np.clip(luma_clamped + offset, 0, 255), arr2[:, :, c])
    neutral_path = out_dir / "avatar_r3_neutral_feet_768x1024.png"
    Image.fromarray(np.clip(np.round(arr2), 0, 255).astype(np.uint8)).save(neutral_path, format="PNG")
    return intact_path, neutral_path


def compute_torso_mosaic_metrics(img_path: Path) -> Dict[str, Any]:
    """Measure painterly/mosaic patchiness in the torso interior (chest/stomach).

    Clean renders / real photos have within_8x8_std ~ 7.5-9.5 and d4_rgb ~ 16-20.
    NF4 Van-Gogh mosaic renders have within_8x8_std ~ 11.8-13.5+ and d4_rgb ~ 27-30+.
    """
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    # Tight interior chest/abdomen box (avoids silhouette borders)
    patch = rgb[int(h * 0.30) : int(h * 0.44), int(w * 0.41) : int(w * 0.57)]
    gray = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    bh, bw = gray.shape[0] // 8, gray.shape[1] // 8
    blocks = patch[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, 3)
    within_8x8_std = float(np.mean(np.std(blocks, axis=(1, 3))))
    d4_rgb = float(
        np.mean(np.abs(patch[:, 4:] - patch[:, :-4]))
        + np.mean(np.abs(patch[4:, :] - patch[:-4, :]))
    )
    d8_rgb = float(
        np.mean(np.abs(patch[:, 8:] - patch[:, :-8]))
        + np.mean(np.abs(patch[8:, :] - patch[:-8, :]))
    )
    # Mosaic-free criterion: within_8x8_std < 10.5 and d4_rgb < 22.0
    no_mosaic = bool(within_8x8_std < 10.5 and d4_rgb < 22.0)
    return {
        "no_mosaic": no_mosaic,
        "within_8x8_std": round(within_8x8_std, 2),
        "d4_rgb": round(d4_rgb, 2),
        "d8_rgb": round(d8_rgb, 2),
        "laplacian_std": round(float(np.std(lap)), 2),
        "torso_overall_std": round(float(np.std(patch)), 2),
    }


def _upsert_subject_avatar(
    supa_url: str,
    supa_key: str,
    subject_id: str,
    avatar_id: str,
    avatar_uri: str,
) -> None:
    url = f"{supa_url.rstrip('/')}/rest/v1/approach2_subjects"
    row = {
        "subject_id": subject_id,
        "avatar_id": avatar_id,
        "avatar_mode": "mode3a",
        "avatar_preview_uri": avatar_uri,
        "updated_at": _utc_now(),
    }
    _http_json(
        "POST",
        url,
        payload=row,
        headers={
            "apikey": supa_key,
            "Authorization": f"Bearer {supa_key}",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
        timeout=30,
    )


def _patch_job_payload(
    supa_url: str,
    supa_key: str,
    job_id: str,
    extra_payload: Dict[str, Any],
) -> Tuple[bool, str]:
    """Patch existing worker debug/precision knobs onto a newly queued approach2_jobs row."""
    base = f"{supa_url.rstrip('/')}/rest/v1/approach2_jobs"
    hdrs = {"apikey": supa_key, "Authorization": f"Bearer {supa_key}"}
    rows = _http_json("GET", f"{base}?id=eq.{job_id}&select=id,status,stage,payload", headers=hdrs)
    if not rows:
        return False, "job_not_found"
    row = rows[0]
    if row.get("status") != "pending":
        return False, f"already_{row.get('status')}"
    merged = dict(row.get("payload") or {})
    merged.update(extra_payload)
    patched = _http_json(
        "PATCH",
        f"{base}?id=eq.{job_id}&status=eq.pending",
        payload={"payload": merged},
        headers={**hdrs, "Prefer": "return=representation"},
    )
    if isinstance(patched, list) and len(patched) == 1:
        return True, "patched"
    return False, "claimed_during_patch"


def _prewarm_mosaic_free_gpu(subject_id: str) -> Tuple[str, str, Dict[str, Any]]:
    """Prewarm a mosaic-free GPU (A100-80 -> L40-48GB) via POST /v2/prewarm."""
    last_err: Optional[str] = None
    for gpu_id, quant_mode in GPU_PREFERENCE:
        _log(f"Attempting POST /v2/prewarm gpu_id={gpu_id!r} (target quant_mode={quant_mode})")
        try:
            resp = _http_json(
                "POST",
                f"{ENGINE_BASE_URL}/v2/prewarm",
                payload={"gpu_id": gpu_id, "subject_id": subject_id},
                timeout=60,
            )
            _log(f"  prewarm response: {json.dumps(resp)}")
            if resp.get("ok"):
                return gpu_id, quant_mode, resp
            last_err = str(resp.get("error") or resp)
        except Exception as exc:
            last_err = str(exc)
            _log(f"  WARN prewarm {gpu_id} failed: {exc}")
    raise RuntimeError(f"All mosaic-free GPUs unavailable for prewarm (last_err={last_err})")


def _release_prewarm(subject_id: str) -> None:
    try:
        resp = _http_json(
            "POST",
            f"{ENGINE_BASE_URL}/v2/prewarm/release",
            payload={"subject_id": subject_id},
            timeout=30,
        )
        _log(f"Released prewarm keepalive: {json.dumps(resp)}")
    except Exception as exc:
        _log(f"WARN prewarm release failed: {exc}")


def _poll_job(job_id: str, timeout_sec: int = JOB_TIMEOUT_SEC) -> Dict[str, Any]:
    url = f"{ENGINE_BASE_URL}/v2/jobs/{job_id}"
    started = time.monotonic()
    last_stage = None
    last_log_t = -999.0
    while True:
        elapsed = time.monotonic() - started
        try:
            data = _http_json("GET", url, timeout=30)
        except Exception as exc:
            _log(f"  poll error at {elapsed:.0f}s: {exc}")
            if elapsed >= timeout_sec:
                return {"job_id": job_id, "status": "timeout", "error": str(exc), "elapsed_sec": round(elapsed, 1)}
            time.sleep(POLL_INTERVAL_SEC)
            continue

        status = str(data.get("status") or "")
        stage = str(data.get("stage") or "")
        if stage != last_stage or (elapsed - last_log_t) >= 30.0:
            _log(f"  job={job_id} status={status} stage={stage} elapsed={elapsed:.0f}s")
            last_stage = stage
            last_log_t = elapsed

        if status in ("complete", "failed"):
            data["elapsed_sec"] = round(elapsed, 1)
            return data
        if elapsed >= timeout_sec:
            return {
                "job_id": job_id,
                "status": "timeout",
                "stage": stage,
                "error": f"timeout after {timeout_sec}s (last status={status}, stage={stage})",
                "elapsed_sec": round(elapsed, 1),
            }
        time.sleep(POLL_INTERVAL_SEC)


def _download_debug_frames(supa_url: str, job_id: str, dest_dir: Path) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for fname in (
        "debug_cand_raw.png",
        "debug_avatar.png",
        "debug_attempt1_raw.png",
        "debug_attempt1_locked.png",
        "debug_ref_prep_j-timbs-r3.png",
    ):
        url = f"{supa_url.rstrip('/')}/storage/v1/object/public/approach2-artifacts/jobs/{job_id}/{fname}"
        dest = dest_dir / fname
        try:
            _download_file(url, dest, timeout=30)
            found[fname] = str(dest)
        except Exception:
            pass
    return found


def main() -> int:
    t0 = time.monotonic()
    started_at = _utc_now()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = _load_env_private()
    supa_url = env["SUPABASE_URL"]
    supa_key = env["SUPABASE_SERVICE_ROLE_KEY"]

    # 1. Prepare and upload 1:1 768x1024 framed studio avatars
    intact_avatar_path, neutral_avatar_path = _prepare_framed_avatars(OUT_DIR)
    intact_avatar_uri = _upload_storage_png(
        supa_url, supa_key, intact_avatar_path, "test-inputs/j-body-r3-framed-768x1024.png"
    )
    neutral_avatar_uri = _upload_storage_png(
        supa_url, supa_key, neutral_avatar_path, "test-inputs/j-body-r3-neutral-feet-768x1024.png"
    )
    _log(f"Uploaded intact 768x1024 avatar -> {intact_avatar_uri}")
    _log(f"Uploaded neutral-feet 768x1024 avatar -> {neutral_avatar_uri}")

    baseline_mosaic = compute_torso_mosaic_metrics(intact_avatar_path)
    _log(f"Baseline framed avatar torso metrics: {json.dumps(baseline_mosaic)}")

    # Register subjects via Supabase (using exact mode3a studio twin already generated by worker)
    subj_intact = "subj_j1220_r3a"
    av_intact = f"av_{subj_intact}_mode3a"
    _upsert_subject_avatar(supa_url, supa_key, subj_intact, av_intact, intact_avatar_uri)

    subj_neutral = "subj_j1220_r3b"
    av_neutral = f"av_{subj_neutral}_mode3a"
    _upsert_subject_avatar(supa_url, supa_key, subj_neutral, av_neutral, neutral_avatar_uri)

    # Create outfits via POST /v2/outfits with 100%-intact white-bg j-boots-1220.jpg!
    def _create_outfit(outfit_id: str, avatar_id: str) -> Dict[str, Any]:
        req = {
            "outfit_id": outfit_id,
            "avatar_id": avatar_id,
            "pose_id": "neutral_standing",
            "styling": {
                "tuck_mode": "untucked",
                "outerwear_closure": "open",
                "sleeve_style": "full",
            },
            "layers": [
                {
                    "garment_id": "j-timbs-r3",
                    "slot": "shoes",
                    "z_index": 5,
                    "size": "10.5",
                    "category": "boots",
                    "image_uri": REF_BOOTS_URI,
                    "garment_photo_type": "flat-lay",
                    "garment_source_image_uri": REF_BOOTS_URI,
                }
            ],
        }
        return _http_json("POST", f"{ENGINE_BASE_URL}/v2/outfits", payload=req)

    outfit_intact_id = "out_j1220_r3_timbs_intact"
    outfit_neutral_id = "out_j1220_r3_timbs_neutral"
    out1 = _create_outfit(outfit_intact_id, av_intact)
    out2 = _create_outfit(outfit_neutral_id, av_neutral)
    _log(f"Created outfits: {out1['outfit_id']} (cache={out1['cache_key'][:12]}), {out2['outfit_id']} (cache={out2['cache_key'][:12]})")

    # 2. Prewarm mosaic-free GPU (A100-80 or L40) + start background heartbeat thread
    gpu_id, quant_mode, prewarm_resp = _prewarm_mosaic_free_gpu(subj_intact)
    _log(f"Prewarmed GPU={gpu_id} -> quant_mode={quant_mode}")

    stop_hb = threading.Event()

    def _hb_loop() -> None:
        while not stop_hb.wait(PREWARM_HEARTBEAT_SEC):
            try:
                _http_json(
                    "POST",
                    f"{ENGINE_BASE_URL}/v2/prewarm",
                    payload={"gpu_id": gpu_id, "subject_id": subj_intact},
                    timeout=30,
                )
            except Exception as exc:
                _log(f"  WARN heartbeat failed: {exc}")

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()

    # 3. Iteration plan (up to 3 iterations, stopping early on full pass)
    # Iter 1: BF16/INT8 + lightning_scheduler=True (8 steps) + intact 768x1024 avatar + intact j-boots-1220.jpg
    # Iter 2: BF16/INT8 + H3 oracle (lora_off_40step=True, 40 steps, true_cfg_scale=4.0) + intact avatar
    # Iter 3: BF16/INT8 + H3 oracle (lora_off_40step=True) + neutral-feet 768x1024 avatar + clean_prompt=True
    iter_configs = [
        {
            "iter": 1,
            "label": f"{quant_mode}_lightning8_intact_avatar",
            "outfit_id": outfit_intact_id,
            "avatar_uri": intact_avatar_uri,
            "seed": 42,
            "extra_payload": {
                "quant_mode": quant_mode,
                "precision": quant_mode,
                "lightning_scheduler": True,
                "aspect_fix": True,
                "fit_mode": "keyed",
                "upload_debug_images": True,
            },
        },
        {
            "iter": 2,
            "label": f"{quant_mode}_h3_40step_cfg4_intact_avatar",
            "outfit_id": outfit_intact_id,
            "avatar_uri": intact_avatar_uri,
            "seed": 42,
            "extra_payload": {
                "quant_mode": quant_mode,
                "precision": quant_mode,
                "lora_off_40step": True,
                "lightning_scheduler": False,
                "aspect_fix": True,
                "fit_mode": "keyed",
                "upload_debug_images": True,
            },
        },
        {
            "iter": 3,
            "label": f"{quant_mode}_h3_40step_cfg4_neutral_feet_avatar",
            "outfit_id": outfit_neutral_id,
            "avatar_uri": neutral_avatar_uri,
            "seed": 7,
            "extra_payload": {
                "quant_mode": quant_mode,
                "precision": quant_mode,
                "lora_off_40step": True,
                "lightning_scheduler": False,
                "aspect_fix": True,
                "clean_prompt": True,
                "upload_debug_images": True,
            },
        },
    ]

    iterations: List[Dict[str, Any]] = []
    winner: Optional[Dict[str, Any]] = None

    try:
        for cfg in iter_configs:
            idx = cfg["iter"]
            iter_dir = OUT_DIR / f"iter-{idx}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            _log(f"=== Round 3 Iteration {idx}/3: {cfg['label']} ===")
            it0 = time.monotonic()

            # Submit via live engine endpoint
            render_resp = _http_json(
                "POST",
                f"{ENGINE_BASE_URL}/v2/outfits/{cfg['outfit_id']}/render",
                payload={
                    "engine": "track1_qwen",
                    "pose_id": "neutral_standing",
                    "seed": cfg["seed"],
                    "force_rerender": True,
                },
                timeout=60,
            )
            job_id = str(render_resp.get("job_id") or "")
            if not job_id:
                raise RuntimeError(f"No job_id returned from /render: {render_resp}")

            # Immediately patch existing supported worker payload knobs
            patched, patch_note = _patch_job_payload(supa_url, supa_key, job_id, cfg["extra_payload"])
            _log(f"  job_id={job_id} payload_patch={patched} ({patch_note}) knobs={cfg['extra_payload']}")

            job_data = _poll_job(job_id, timeout_sec=JOB_TIMEOUT_SEC)
            elapsed = round(time.monotonic() - it0, 2)
            status = str(job_data.get("status") or "failed")
            render_uri = job_data.get("render_uri")

            rec: Dict[str, Any] = {
                "iter": idx,
                "label": cfg["label"],
                "outfit_id": cfg["outfit_id"],
                "avatar_uri": cfg["avatar_uri"],
                "garment_uri": REF_BOOTS_URI,
                "gpu_id": gpu_id,
                "seed": cfg["seed"],
                "knobs": cfg["extra_payload"],
                "payload_patched": patched,
                "payload_patch_note": patch_note,
                "job_id": job_id,
                "status": status,
                "elapsed_sec": elapsed,
                "render_uri": render_uri,
                "inter_pass_qa": job_data.get("inter_pass_qa"),
                "error": job_data.get("error"),
            }

            if status == "complete" and render_uri:
                local_png = iter_dir / "outfit_render.png"
                _download_file(str(render_uri), local_png)
                debug_frames = _download_debug_frames(supa_url, job_id, iter_dir)
                footwear_eval = efr.evaluate_render(str(local_png), ref_path_or_url=REF_BOOTS_URI)
                mosaic_eval = compute_torso_mosaic_metrics(local_png)

                # Also evaluate raw pre-pixel-lock candidate if uploaded
                raw_eval = None
                if "debug_cand_raw.png" in debug_frames:
                    raw_path = Path(debug_frames["debug_cand_raw.png"])
                    raw_eval = {
                        "footwear": efr.evaluate_render(str(raw_path), ref_path_or_url=REF_BOOTS_URI),
                        "mosaic": compute_torso_mosaic_metrics(raw_path),
                    }

                raw_arcface = (job_data.get("inter_pass_qa") or {}).get("ip1_arcface_raw")
                all_gates_pass = bool(
                    footwear_eval.get("overall_pass")
                    and mosaic_eval.get("no_mosaic")
                    and float(footwear_eval.get("ghost_ratio", 1.0)) < 0.06
                )
                # Also compute footwear_present (wheat boots present even if floor gap slightly off)
                footwear_present = bool(
                    footwear_eval.get("boot_color_match")
                    and footwear_eval.get("per_foot_ok")
                    and int(footwear_eval.get("shaft_px") or 0) >= 14
                )

                rec.update(
                    {
                        "local_path": str(local_png),
                        "debug_frames": debug_frames,
                        "footwear_eval": footwear_eval,
                        "mosaic_eval": mosaic_eval,
                        "raw_cand_eval": raw_eval,
                        "raw_arcface": raw_arcface,
                        "footwear_present": footwear_present,
                        "no_mosaic": mosaic_eval["no_mosaic"],
                        "ghost_ok": bool(footwear_eval.get("ghost_ok")),
                        "round3_pass": all_gates_pass,
                    }
                )
                eval_out_path = OUT_DIR / f"iter-{idx}-eval.json"
                eval_out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

                _log(
                    f"  ITER {idx} RESULT: round3_pass={all_gates_pass} "
                    f"overall_footwear_pass={footwear_eval['overall_pass']} "
                    f"tan_ratio={footwear_eval['tan_ratio']:.4f} "
                    f"wheat_px={footwear_eval['diagnostics']['wheat_pixel_count']} "
                    f"(L={footwear_eval['diagnostics']['left_wheat_px']}, R={footwear_eval['diagnostics']['right_wheat_px']}) "
                    f"shaft_px={footwear_eval['shaft_px']} "
                    f"floor_contact={footwear_eval['floor_contact']} "
                    f"(wheat_gap={footwear_eval['diagnostics']['wheat_bottom_gap_pct']}%) "
                    f"ghost_ratio={footwear_eval['ghost_ratio']:.4f} "
                    f"no_mosaic={mosaic_eval['no_mosaic']} "
                    f"(8x8_std={mosaic_eval['within_8x8_std']}, d4={mosaic_eval['d4_rgb']}) "
                    f"raw_arcface={raw_arcface} score={footwear_eval['score']}"
                )
                if raw_eval:
                    rf = raw_eval["footwear"]
                    rm = raw_eval["mosaic"]
                    _log(
                        f"  ITER {idx} RAW (pre-pixel-lock): tan_ratio={rf['tan_ratio']:.4f} "
                        f"wheat_px={rf['diagnostics']['wheat_pixel_count']} "
                        f"ghost_ratio={rf['ghost_ratio']:.4f} "
                        f"8x8_std={rm['within_8x8_std']} d4={rm['d4_rgb']}"
                    )

                iterations.append(rec)
                if all_gates_pass:
                    winner = rec
                    _log(f"WINNER on Round 3 Iteration {idx}! Stopping early.")
                    break
            else:
                _log(f"  ITER {idx} FAILED/TIMEOUT: status={status} error={job_data.get('error')}")
                iterations.append(rec)
    finally:
        stop_hb.set()
        _release_prewarm(subj_intact)

    final_report: Dict[str, Any] = {
        "round": 3,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "total_elapsed_sec": round(time.monotonic() - t0, 2),
        "engine_base_url": ENGINE_BASE_URL,
        "gpu_used": gpu_id,
        "quant_mode_used": quant_mode,
        "overall_pass": winner is not None,
        "verdict": "pass" if winner is not None else "fail",
        "winner": (
            {
                "iter": winner["iter"],
                "label": winner["label"],
                "job_id": winner["job_id"],
                "render_uri": winner["render_uri"],
                "local_path": winner["local_path"],
                "score": winner["footwear_eval"]["score"],
                "tan_ratio": winner["footwear_eval"]["tan_ratio"],
                "ghost_ratio": winner["footwear_eval"]["ghost_ratio"],
                "mosaic_eval": winner["mosaic_eval"],
                "raw_arcface": winner.get("raw_arcface"),
            }
            if winner is not None
            else None
        ),
        "baseline_avatar_mosaic": baseline_mosaic,
        "root_cause_diagnosis": {
            "failure_1_no_footwear": [
                "Round 2 foot-masking (floor-fill in Render A / skin-fill in Render B) caused BiRefNet in compose_mode3a_studio_twin to chop off both feet horizontally at the ankles (fg_bottom_y=867/1024, 15.2% bottom gap). Then track1_synth._clamp_garment_mask_to_avatar(r=45px) and apply_pixel_lock (which locks fg<0.05 background and SEGFORMER_LEFT/RIGHT_SHOE) erased the entire foot region back to flat studio grey.",
                "j-timbs used jobs/91a39ac7/garment_cutout.png as Picture 2: SegFormer-Clothes cutout_garment erased ~75% of the wheat nubuck uppers (opaque_pct=25.1%), starving Qwen of boot leather texture. Passing test-inputs/j-boots-1220.jpg directly provides 100%-intact white-background boots.",
                "Note on Render B: test-inputs/p3-heels.jpg is black patent stilettos with tan soles (not red heels), so red-pixel detection would be 0 even on a clean render.",
            ],
            "failure_2_mosaic_corruption": [
                "100% caused by NF4 quantization + wrong scheduler (lightning_sched=False), NOT BF16 and NOT RGBA cutout compositing (avatar_twin.png is RGB, within_8x8_std=8.04).",
                "Verified directly in RunPod logs: Render B (b8bf4c61, even on an 80GB A100!) ran with QUANT_MODE=nf4, lightning_sched=False (raw_arcface=0.2575); Render A (96e962c6, on 24GB 4090) OOMed on int8 at 21.18GB and fell back to nf4_safe_all, lightning_sched=False (raw_arcface=0.1403). The QUANT_MODE=bf16 log lines belonged to concurrent avatar_pose jobs (f057d5e3, 35294231), which rendered cleanly with zero mosaic (within_8x8_std=8.98, ghost_ratio=0.0006).",
                "Code bug (documented, not deployed): autoscaler.py sets APPROACH2_QWEN_PRECISION=nf4 globally; worker.py:610 only overrides quant_mode (bf16/int8) + lightning_scheduler=True for job_type in ('avatar_pose', 'garment_pose_render'), omitting 'outfit_render'.",
                "Note: Subject is already shirtless in orig_body.jpg (j-body-1220.jpg); torso skin was not caused by skin-fill bleeding.",
            ],
            "failure_3_ghost_halo": [
                "avatar_twin.png itself has ghost_ratio=0.0030 (zero ghost). Every outfit_render had ghost_ratio=0.13-0.16 because POST /v2/outfits/{id}/render omits aspect_fix=True, causing track1_synth.py:982 to stretch 775x1279 (0.606) by +24% horizontally to 768x1024 (0.750). Qwen generated narrower human proportions than the stretched base, so apply_pixel_lock feathered background over shifted arm/leg edges.",
            ],
            "recommended_worker_engine_code_fixes_not_deployed": [
                "approach2_worker/worker.py:610: extend mosaic-free steering (quant_mode=default_pose_quant_mode_for_gpu(), lightning_scheduler=True, aspect_fix=True) to job_type=='outfit_render' when engine=='track1_qwen'.",
                "approach2_engine/autoscaler.py:553: for track1_qwen outfit_render jobs, use POSE_GPU_LADDER (L40 -> A100-80) instead of falling back to 24GB RTX 4090 (which OOMs on int8 -> nf4_safe_all mosaic).",
                "approach2_worker/perception.py:cutout_garment(slot='shoes'): use BiRefNet salient matte instead of SegFormer-Clothes for close-up shoe product photos (SegFormer erases 75% of boot leather).",
                "approach2_worker/track1_synth.py:1187: when 'shoes' is in stage_slots, subtract SEGFORMER_LEFT/RIGHT_SHOE from ref_perc.identity_lock_mask before pixel_lock so original footwear never leaks back over newly synthesized shoes.",
            ],
        },
        "iterations": iterations,
    }

    FINAL_JSON_PATH.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {FINAL_JSON_PATH} (verdict={final_report['verdict']}, elapsed={final_report['total_elapsed_sec']}s)")
    return 0 if winner is not None else 1


if __name__ == "__main__":
    sys.exit(main())
