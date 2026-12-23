#!/usr/bin/env python3
"""Render-evaluate-refine loop (Round 2) for footwear try-on on Approach 2 engine.

Key design decisions:
- Always uses engine="track1_qwen" directly (bypasses FASHN15 weight load/fallback).
- Polls /v2/jobs/{job_id} every 10s with a 900s timeout per job.
- Evaluates Iteration 0 (prior completed render) as baseline before running seeds 1..6.
- Streams every iteration result immediately to /tmp/loop-runs/progress.ndjson (flushed + fsynced).
- Writes /tmp/loop-runs/final.json on overall_pass or /tmp/loop-runs/final-fail.json if all 6 seeds fail.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

ENGINE_BASE_URL = "https://ai-wardrobe-approach2-engine-v2.fly.dev"
OUTFIT_ID = "out_j1220_jim_jeans_tibs"
AVATAR_ID = "av_subj_j1220_mode3a"
GARMENT_ID = "j-timbs"
ENGINE_NAME = "track1_qwen"
POSE_ID = "neutral_standing"
SEED_SEQUENCE = [42, 7, 1234, 31337, 2026, 999]

POLL_INTERVAL_SEC = 10
JOB_TIMEOUT_SEC = 900

BASELINE_JOB_ID = "4078d605-7b3c-4021-9510-b0b83ebb1057"
BASELINE_RENDER_URI = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/jobs/4078d605-7b3c-4021-9510-b0b83ebb1057/outfit_render.png"
)
REF_BOOTS_URI = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/test-inputs/j-boots-1220.jpg"
)
GARMENT_CUTOUT_URI = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/jobs/91a39ac7-b338-4f2c-a924-00440ff8a0da/garment_cutout.png"
)

RUN_DIR = "/tmp/loop-runs"
PROGRESS_NDJSON = os.path.join(RUN_DIR, "progress.ndjson")
FINAL_PASS_JSON = os.path.join(RUN_DIR, "final.json")
FINAL_FAIL_JSON = os.path.join(RUN_DIR, "final-fail.json")
EVAL_SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_footwear_render.py")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    data = None
    headers = {"User-Agent": "render-refine-loop/2.0", "Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} {exc.reason} on {method} {url}: {body}") from exc


def _download_file(url: str, dest_path: str, timeout: int = 90) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "render-refine-loop/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp = dest_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest_path)
    return len(data)


def _append_progress(record: Dict[str, Any]) -> None:
    line = json.dumps(record, separators=(",", ":"))
    with open(PROGRESS_NDJSON, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _prepare_run_dir() -> None:
    os.makedirs(RUN_DIR, exist_ok=True)
    for entry in os.listdir(RUN_DIR):
        full = os.path.join(RUN_DIR, entry)
        if os.path.isdir(full) and not os.path.islink(full):
            shutil.rmtree(full)
        else:
            os.unlink(full)


def _run_evaluator(render_png: str, eval_json_path: str) -> Dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, EVAL_SCRIPT_PATH, render_png, eval_json_path, "--ref", REF_BOOTS_URI],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stderr.strip():
        for line in proc.stderr.strip().splitlines():
            _log(f"  [eval] {line}")
    if os.path.isfile(eval_json_path):
        try:
            with open(eval_json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    try:
        res = json.loads(proc.stdout)
        _write_json(eval_json_path, res)
        return res
    except Exception as exc:
        err_res = {
            "boot_color_match": False,
            "tan_ratio": 0.0,
            "per_foot_ok": False,
            "shaft_px": 0,
            "floor_contact": False,
            "ghost_ratio": 1.0,
            "boot_like": False,
            "ghost_ok": False,
            "overall_pass": False,
            "score": 0.0,
            "reasons": [f"evaluator_parse_error: {exc}", proc.stdout[:300]],
        }
        _write_json(eval_json_path, err_res)
        return err_res


def _post_render(seed: int) -> Dict[str, Any]:
    url = f"{ENGINE_BASE_URL}/v2/outfits/{OUTFIT_ID}/render"
    payload = {
        "engine": ENGINE_NAME,
        "pose_id": POSE_ID,
        "seed": seed,
        "force_rerender": True,
    }
    _log(f"POST {url} payload={json.dumps(payload)}")
    return _http_json("POST", url, payload=payload, timeout=60)


def _poll_job(job_id: str, timeout_sec: int = JOB_TIMEOUT_SEC) -> Dict[str, Any]:
    url = f"{ENGINE_BASE_URL}/v2/jobs/{job_id}"
    started = time.monotonic()
    last_stage: Optional[str] = None
    last_log_t = -999.0

    while True:
        elapsed = time.monotonic() - started
        try:
            data = _http_json("GET", url, timeout=30)
        except Exception as exc:
            _log(f"  poll job={job_id} transient error at {elapsed:.0f}s: {exc}")
            if elapsed >= timeout_sec:
                return {
                    "job_id": job_id,
                    "status": "timeout",
                    "stage": last_stage,
                    "error": f"timeout after {timeout_sec}s (last poll error: {exc})",
                    "elapsed_sec": round(elapsed, 1),
                }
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


def _build_iteration_notes(
    iter_idx: int,
    eval_res: Dict[str, Any],
    ghost_fail_count: int,
    dark_anchor_count: int,
) -> List[str]:
    notes: List[str] = []
    boot_color_match = bool(eval_res.get("boot_color_match"))
    ghost_ok = bool(eval_res.get("ghost_ok"))
    per_foot_ok = bool(eval_res.get("per_foot_ok"))
    shaft_px = int(eval_res.get("shaft_px") or 0)
    floor_contact = bool(eval_res.get("floor_contact"))
    diag = eval_res.get("diagnostics") or {}
    dark_ratio = float(diag.get("bottom15_dark_ratio") or 0.0)

    if eval_res.get("overall_pass"):
        notes.append("PASS: wheat 6-inch boots and clean silhouette verified.")
        return notes

    if (not boot_color_match) and ghost_ok:
        notes.append("Boot color failed while silhouette is clean (ghost_ok=true) -> advancing to next seed.")
    if not ghost_ok:
        if ghost_fail_count >= 2:
            notes.append(
                f"Repeated ghost silhouette/halo failure ({ghost_fail_count}x, "
                f"ghost_ratio={eval_res.get('ghost_ratio')}); continuing seed sweep and flagging for diagnosis."
            )
        else:
            notes.append(
                f"Ghost silhouette/halo detected (ghost_ratio={eval_res.get('ghost_ratio')} >= 0.06); "
                "continuing to next seed."
            )
    if not per_foot_ok:
        notes.append(
            f"Per-foot wheat presence failed (left={diag.get('left_wheat_px')}px, "
            f"right={diag.get('right_wheat_px')}px)."
        )
    if shaft_px < 14:
        notes.append(f"Boot shaft height below threshold ({shaft_px}px < 14px).")
    if not floor_contact:
        notes.append(
            f"No wheat pixels within bottom 2% of frame "
            f"(wheat_bottom_gap_pct={diag.get('wheat_bottom_gap_pct')}%, "
            f"fg_bottom_gap_pct={diag.get('fg_bottom_gap_pct')}%)."
        )
    if iter_idx >= 4 and (not boot_color_match) and (dark_ratio >= 0.50 or dark_anchor_count >= 3):
        notes.append(
            "PERSISTENT DARK-BOOT ANCHORING DETECTED (iter >= 4): footwear remains dark "
            f"(bottom15_dark_ratio={dark_ratio:.4f}, median_rgb={diag.get('bottom15_median_rgb')}). "
            "Model is anchoring on the dark boots in the original body photo; recommend avatar-side fix "
            "(mask/crop feet from the front image before avatar twin creation)."
        )
    return notes


def _build_final_diagnosis(
    iterations: List[Dict[str, Any]],
    winner: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    seed_iters = [it for it in iterations if int(it["iter"]) >= 1]
    completed_seed_iters = [it for it in seed_iters if it.get("status") == "complete" and isinstance(it.get("eval"), dict)]
    failed_or_timeout_iters = [it for it in seed_iters if it.get("status") != "complete"]

    ghost_fails = [it for it in completed_seed_iters if not it["eval"].get("ghost_ok")]
    color_fails = [it for it in completed_seed_iters if not it["eval"].get("boot_color_match")]
    dark_anchors = [
        it
        for it in completed_seed_iters
        if (not it["eval"].get("boot_color_match"))
        and float(((it["eval"].get("diagnostics") or {}).get("bottom15_dark_ratio") or 0.0)) >= 0.50
    ]
    floor_fails = [it for it in completed_seed_iters if not it["eval"].get("floor_contact")]
    fg_gaps = [
        float(((it["eval"].get("diagnostics") or {}).get("fg_bottom_gap_pct") or 0.0))
        for it in completed_seed_iters
    ]
    scores = [float(it["eval"].get("score") or 0.0) for it in completed_seed_iters]
    tan_ratios = [float(it["eval"].get("tan_ratio") or 0.0) for it in completed_seed_iters]
    ghost_ratios = [float(it["eval"].get("ghost_ratio") or 0.0) for it in completed_seed_iters]

    root_causes: List[str] = []
    recommendations: List[str] = []

    if winner is not None:
        return {
            "summary": (
                f"PASS achieved on iteration {winner['iter']} (seed={winner['seed']}, "
                f"score={winner['eval'].get('score')}, tan_ratio={winner['eval'].get('tan_ratio')}, "
                f"ghost_ratio={winner['eval'].get('ghost_ratio')})."
            ),
            "root_causes": [],
            "recommendations": [
                f"Promote winning render {winner['render_uri']} (local: {winner['local_path']})."
            ],
            "stats": {
                "seed_iterations_attempted": len(seed_iters),
                "completed_renders": len(completed_seed_iters),
                "failed_or_timeout_renders": len(failed_or_timeout_iters),
                "best_score": max(scores) if scores else 0.0,
                "max_tan_ratio": max(tan_ratios) if tan_ratios else 0.0,
                "min_ghost_ratio": min(ghost_ratios) if ghost_ratios else None,
            },
        }

    if failed_or_timeout_iters:
        statuses = [f"iter-{it['iter']}:{it.get('status')}({it.get('error')})" for it in failed_or_timeout_iters]
        root_causes.append(
            f"{len(failed_or_timeout_iters)}/{len(seed_iters)} track1_qwen render jobs failed or timed out: "
            + "; ".join(statuses)
        )
        recommendations.append(
            "Inspect RunPod/worker logs for track1_qwen queue/claim latency and ensure warm worker heartbeats stay active."
        )

    if color_fails:
        if len(dark_anchors) >= max(2, len(completed_seed_iters) // 2):
            root_causes.append(
                f"Persistent dark-boot anchoring across {len(dark_anchors)}/{len(completed_seed_iters)} completed renders: "
                "footwear region stays dominated by dark pixels instead of wheat Timberland nubuck, indicating the "
                "diffusion try-on model is anchoring on the dark boots already present in the avatar's source front photo."
            )
            recommendations.append(
                "Avatar-side fix (HIGH PRIORITY): mask or crop out the original shoes/feet from the subject's front "
                "body photo (or replace with neutral barefoot/socked feet) before avatar twin creation so the model "
                "does not anchor on dark existing footwear."
            )
        else:
            root_causes.append(
                f"Boot color match failed in {len(color_fails)}/{len(completed_seed_iters)} completed renders "
                f"(max tan_ratio={max(tan_ratios) if tan_ratios else 0.0:.4f} vs threshold 0.18)."
            )
            recommendations.append(
                "Inspect garment cutout quality: the current j-timbs garment_cutout.png has large interior chunks of "
                "wheat nubuck erased by background removal, starving track1_qwen of wheat texture conditioning. "
                "Re-segment j-timbs with a foreground-preserving alpha matte (or pass the clean white-background 3/4 "
                "reference photo directly) without eroding warm tan leather."
            )

    if len(color_fails) > 0 and len(dark_anchors) >= max(2, len(completed_seed_iters) // 2):
        # Also include the cutout quality finding we observed on garment_cutout.png!
        recommendations.append(
            "Garment-cutout fix (HIGH PRIORITY): audit j-timbs garment_cutout.png — background removal punched "
            "large holes through the middle of the wheat leather boot uppers; regenerate the cutout preserving full "
            "boot opacity before re-running try-on."
        )

    if len(ghost_fails) >= 2:
        root_causes.append(
            f"Repeated ghost silhouette / halo around the body in {len(ghost_fails)}/{len(completed_seed_iters)} "
            f"completed renders (ghost_ratio range: {min(ghost_ratios):.4f}..{max(ghost_ratios):.4f} vs < 0.06 limit). "
            "This points to an upstream matting/compositing halo baked into the avatar twin or post-render background "
            "replacement fringe."
        )
        recommendations.append(
            "Fix avatar/render alpha matting: tighten foreground matte erosion + color decontamination along the "
            "silhouette boundary (especially inner arm-torso gaps and inner legs) before compositing onto the studio "
            "background."
        )
    elif len(ghost_fails) == 1:
        root_causes.append(
            f"Ghost silhouette/halo occurred in 1/{len(completed_seed_iters)} renders "
            f"(max ghost_ratio={max(ghost_ratios):.4f})."
        )

    if floor_fails and fg_gaps and min(fg_gaps) > 2.0:
        root_causes.append(
            f"Floor contact (<2% bottom gap) failed across {len(floor_fails)}/{len(completed_seed_iters)} renders; "
            f"note that the avatar's foreground silhouette itself stops {min(fg_gaps):.2f}%–{max(fg_gaps):.2f}% "
            "above the bottom edge of the 768x1024 frame (studio canvas bottom padding)."
        )
        recommendations.append(
            "Either normalize avatar framing so soles sit within 2% of the bottom edge of the 768x1024 canvas, or "
            "evaluate floor contact relative to the avatar's bottommost foreground row (sole alignment)."
        )

    if not root_causes:
        root_causes.append("No iteration satisfied all footwear + silhouette gates simultaneously.")

    summary_text = (
        f"FAILED all {len(seed_iters)} track1_qwen iterations "
        f"(completed={len(completed_seed_iters)}, failed_or_timeout={len(failed_or_timeout_iters)}, "
        f"best_score={max(scores) if scores else 0.0:.2f}). "
        + " ".join(root_causes[:2])
    )

    return {
        "summary": summary_text,
        "root_causes": root_causes,
        "recommendations": recommendations,
        "stats": {
            "seed_iterations_attempted": len(seed_iters),
            "completed_renders": len(completed_seed_iters),
            "failed_or_timeout_renders": len(failed_or_timeout_iters),
            "ghost_fail_count": len(ghost_fails),
            "color_fail_count": len(color_fails),
            "dark_anchor_count": len(dark_anchors),
            "floor_fail_count": len(floor_fails),
            "best_score": max(scores) if scores else 0.0,
            "max_tan_ratio": max(tan_ratios) if tan_ratios else 0.0,
            "min_ghost_ratio": min(ghost_ratios) if ghost_ratios else None,
            "min_fg_bottom_gap_pct": min(fg_gaps) if fg_gaps else None,
        },
    }


def main() -> int:
    loop_started_at = _utc_now()
    loop_t0 = time.monotonic()

    _prepare_run_dir()
    _log(f"Prepared clean artifact directory: {RUN_DIR}")

    iterations: List[Dict[str, Any]] = []
    winner: Optional[Dict[str, Any]] = None
    ghost_fail_count = 0
    dark_anchor_count = 0

    # --- Iteration 0: Baseline (prior completed render, no re-render) ---
    _log("=== Iteration 0 (baseline prior render) ===")
    iter0_t0 = time.monotonic()
    iter0_png = os.path.join(RUN_DIR, "iter-0.png")
    iter0_eval_path = os.path.join(RUN_DIR, "iter-0-eval.json")
    try:
        nbytes = _download_file(BASELINE_RENDER_URI, iter0_png)
        _log(f"  Downloaded baseline ({nbytes} bytes) -> {iter0_png}")
        iter0_eval = _run_evaluator(iter0_png, iter0_eval_path)
        iter0_elapsed = round(time.monotonic() - iter0_t0, 2)
        iter0_rec: Dict[str, Any] = {
            "iter": 0,
            "seed": None,
            "engine": "baseline_prior",
            "job_id": BASELINE_JOB_ID,
            "status": "complete",
            "render_uri": BASELINE_RENDER_URI,
            "local_path": iter0_png,
            "eval_path": iter0_eval_path,
            "elapsed_sec": iter0_elapsed,
            "eval": iter0_eval,
            "notes": ["Baseline prior completed render (no re-render submitted)."],
        }
        _log(
            f"  Baseline eval: overall_pass={iter0_eval.get('overall_pass')} "
            f"boot_like={iter0_eval.get('boot_like')} ghost_ok={iter0_eval.get('ghost_ok')} "
            f"score={iter0_eval.get('score')} tan_ratio={iter0_eval.get('tan_ratio')} "
            f"ghost_ratio={iter0_eval.get('ghost_ratio')}"
        )
    except Exception as exc:
        iter0_elapsed = round(time.monotonic() - iter0_t0, 2)
        _log(f"  ERROR on baseline download/eval: {exc}")
        iter0_rec = {
            "iter": 0,
            "seed": None,
            "engine": "baseline_prior",
            "job_id": BASELINE_JOB_ID,
            "status": "failed",
            "render_uri": BASELINE_RENDER_URI,
            "error": str(exc),
            "elapsed_sec": iter0_elapsed,
            "eval": None,
            "notes": [f"Baseline download/eval failed: {exc}"],
        }

    iterations.append(iter0_rec)
    _append_progress(
        {
            "iter": 0,
            "seed": None,
            "job_id": BASELINE_JOB_ID,
            "status": iter0_rec["status"],
            "render_uri": BASELINE_RENDER_URI,
            "local_path": iter0_rec.get("local_path"),
            "elapsed_sec": iter0_rec["elapsed_sec"],
            "eval": iter0_rec.get("eval"),
            **({"error": iter0_rec["error"]} if iter0_rec.get("error") else {}),
        }
    )

    # --- Iterations 1..6: track1_qwen seed sweep ---
    for i, seed in enumerate(SEED_SEQUENCE, start=1):
        _log(f"=== Iteration {i}/{len(SEED_SEQUENCE)} | engine={ENGINE_NAME} | seed={seed} ===")
        iter_t0 = time.monotonic()
        iter_png = os.path.join(RUN_DIR, f"iter-{i}.png")
        iter_eval_path = os.path.join(RUN_DIR, f"iter-{i}-eval.json")

        try:
            render_resp = _post_render(seed=seed)
        except Exception as exc:
            elapsed = round(time.monotonic() - iter_t0, 2)
            err_msg = f"post_render_failed: {exc}"
            _log(f"  ERROR: {err_msg}")
            rec: Dict[str, Any] = {
                "iter": i,
                "seed": seed,
                "engine": ENGINE_NAME,
                "job_id": None,
                "status": "failed",
                "render_uri": None,
                "local_path": None,
                "eval_path": None,
                "elapsed_sec": elapsed,
                "error": err_msg,
                "eval": None,
                "notes": [err_msg],
            }
            iterations.append(rec)
            _append_progress(
                {
                    "iter": i,
                    "seed": seed,
                    "job_id": None,
                    "status": "failed",
                    "render_uri": None,
                    "elapsed_sec": elapsed,
                    "error": err_msg,
                }
            )
            continue

        job_id = render_resp.get("job_id")
        if render_resp.get("cache_hit") and render_resp.get("render_uri") and not job_id:
            job_data = {
                "status": "complete",
                "engine": render_resp.get("engine", ENGINE_NAME),
                "render_uri": render_resp.get("render_uri"),
                "inter_pass_qa": render_resp.get("inter_pass_qa") or {},
                "elapsed_sec": round(time.monotonic() - iter_t0, 2),
            }
        elif job_id:
            _log(f"  Submitted job_id={job_id}; polling every {POLL_INTERVAL_SEC}s (timeout={JOB_TIMEOUT_SEC}s)")
            job_data = _poll_job(str(job_id), timeout_sec=JOB_TIMEOUT_SEC)
        else:
            job_data = {
                "status": "failed",
                "error": f"unexpected_render_response: {render_resp}",
                "elapsed_sec": round(time.monotonic() - iter_t0, 2),
            }

        job_status = str(job_data.get("status") or "failed")
        total_elapsed = round(time.monotonic() - iter_t0, 2)

        if job_status != "complete":
            err_msg = str(job_data.get("error") or f"job ended with status={job_status}")
            _log(f"  Iteration {i} {job_status} after {total_elapsed}s: {err_msg}")
            rec = {
                "iter": i,
                "seed": seed,
                "engine": ENGINE_NAME,
                "job_engine_reported": job_data.get("engine"),
                "job_id": job_id,
                "status": job_status,
                "stage": job_data.get("stage"),
                "render_uri": None,
                "local_path": None,
                "eval_path": None,
                "elapsed_sec": total_elapsed,
                "error": err_msg,
                "inter_pass_qa": job_data.get("inter_pass_qa"),
                "eval": None,
                "notes": [f"Render job {job_status}: {err_msg} -> moving to next seed."],
            }
            iterations.append(rec)
            _append_progress(
                {
                    "iter": i,
                    "seed": seed,
                    "job_id": job_id,
                    "status": job_status,
                    "stage": job_data.get("stage"),
                    "render_uri": None,
                    "elapsed_sec": total_elapsed,
                    "error": err_msg,
                }
            )
            continue

        render_uri = job_data.get("render_uri")
        if not render_uri:
            err_msg = "job completed without render_uri"
            _log(f"  ERROR: {err_msg}")
            rec = {
                "iter": i,
                "seed": seed,
                "engine": ENGINE_NAME,
                "job_engine_reported": job_data.get("engine"),
                "job_id": job_id,
                "status": "failed",
                "render_uri": None,
                "local_path": None,
                "eval_path": None,
                "elapsed_sec": total_elapsed,
                "error": err_msg,
                "eval": None,
                "notes": [err_msg],
            }
            iterations.append(rec)
            _append_progress(
                {
                    "iter": i,
                    "seed": seed,
                    "job_id": job_id,
                    "status": "failed",
                    "render_uri": None,
                    "elapsed_sec": total_elapsed,
                    "error": err_msg,
                }
            )
            continue

        try:
            nbytes = _download_file(str(render_uri), iter_png)
            _log(f"  Downloaded render ({nbytes} bytes) {render_uri} -> {iter_png}")
        except Exception as exc:
            err_msg = f"download_failed: {exc}"
            _log(f"  ERROR: {err_msg}")
            rec = {
                "iter": i,
                "seed": seed,
                "engine": ENGINE_NAME,
                "job_engine_reported": job_data.get("engine"),
                "job_id": job_id,
                "status": "failed",
                "render_uri": str(render_uri),
                "local_path": None,
                "eval_path": None,
                "elapsed_sec": round(time.monotonic() - iter_t0, 2),
                "error": err_msg,
                "eval": None,
                "notes": [err_msg],
            }
            iterations.append(rec)
            _append_progress(
                {
                    "iter": i,
                    "seed": seed,
                    "job_id": job_id,
                    "status": "failed",
                    "render_uri": str(render_uri),
                    "elapsed_sec": rec["elapsed_sec"],
                    "error": err_msg,
                }
            )
            continue

        eval_res = _run_evaluator(iter_png, iter_eval_path)
        total_elapsed = round(time.monotonic() - iter_t0, 2)

        if not eval_res.get("ghost_ok"):
            ghost_fail_count += 1
        diag = eval_res.get("diagnostics") or {}
        if (not eval_res.get("boot_color_match")) and float(diag.get("bottom15_dark_ratio") or 0.0) >= 0.50:
            dark_anchor_count += 1

        notes = _build_iteration_notes(i, eval_res, ghost_fail_count, dark_anchor_count)
        rec = {
            "iter": i,
            "seed": seed,
            "engine": ENGINE_NAME,
            "job_engine_reported": job_data.get("engine"),
            "job_id": job_id,
            "status": "complete",
            "render_uri": str(render_uri),
            "local_path": iter_png,
            "eval_path": iter_eval_path,
            "elapsed_sec": total_elapsed,
            "inter_pass_qa": job_data.get("inter_pass_qa"),
            "eval": eval_res,
            "notes": notes,
        }
        iterations.append(rec)

        _append_progress(
            {
                "iter": i,
                "seed": seed,
                "job_id": job_id,
                "status": "complete",
                "render_uri": str(render_uri),
                "local_path": iter_png,
                "elapsed_sec": total_elapsed,
                "eval": eval_res,
            }
        )

        _log(
            f"  Iter {i} eval: overall_pass={eval_res.get('overall_pass')} "
            f"boot_like={eval_res.get('boot_like')} ghost_ok={eval_res.get('ghost_ok')} "
            f"score={eval_res.get('score')} tan_ratio={eval_res.get('tan_ratio')} "
            f"per_foot_ok={eval_res.get('per_foot_ok')} shaft_px={eval_res.get('shaft_px')} "
            f"floor_contact={eval_res.get('floor_contact')} ghost_ratio={eval_res.get('ghost_ratio')}"
        )
        for n in notes:
            _log(f"    note: {n}")

        if eval_res.get("overall_pass"):
            winner = rec
            _log(f"WINNER on iteration {i} (seed={seed})! Stopping early.")
            break

    total_loop_sec = round(time.monotonic() - loop_t0, 2)
    diagnosis = _build_final_diagnosis(iterations, winner)

    final_payload: Dict[str, Any] = {
        "round": 2,
        "outfit_id": OUTFIT_ID,
        "avatar_id": AVATAR_ID,
        "garment_id": GARMENT_ID,
        "engine": ENGINE_NAME,
        "pose_id": POSE_ID,
        "engine_base_url": ENGINE_BASE_URL,
        "ref_boots_uri": REF_BOOTS_URI,
        "garment_cutout_uri": GARMENT_CUTOUT_URI,
        "started_at": loop_started_at,
        "finished_at": _utc_now(),
        "total_elapsed_sec": total_loop_sec,
        "overall_pass": winner is not None,
        "verdict": "pass" if winner is not None else "fail",
        "winner": (
            {
                "iter": winner["iter"],
                "seed": winner["seed"],
                "job_id": winner["job_id"],
                "render_uri": winner["render_uri"],
                "local_path": winner["local_path"],
                "eval_path": winner["eval_path"],
                "score": winner["eval"].get("score"),
            }
            if winner is not None
            else None
        ),
        "artifacts_dir": RUN_DIR,
        "progress_ndjson": PROGRESS_NDJSON,
        "iterations": iterations,
        "diagnosis": diagnosis,
    }

    final_path = FINAL_PASS_JSON if winner is not None else FINAL_FAIL_JSON
    _write_json(final_path, final_payload)
    _log(f"Wrote final results to {final_path} (verdict={final_payload['verdict']}, total={total_loop_sec}s)")
    print(json.dumps(final_payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
