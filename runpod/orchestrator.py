#!/usr/bin/env python3
"""
RunPod orchestration for the Approach-2 GPU worker.
Cycle: job queued -> create pod -> stream logs via Supabase -> render lands -> terminate pod.
Usage:
  python3 runpod/orchestrator.py --api-key "$RUNPOD_API_KEY" --job-id <UUID>
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_BUNDLE_URL = (
    "https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/"
    "approach2-artifacts/worker/a2_worker_bundle_v110.zip"
)


def gql(api_key: str, query: str, variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    body = {"query": query}
    if variables is not None:
        body["variables"] = variables
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "ai-wardrobe-orchestrator/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {json.dumps(data['errors'])}")
    return data


def get_account_info(api_key: str) -> Dict[str, Any]:
    q = "{ myself { id clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr runtime { uptimeInSeconds gpus { gpuUtilPercent memoryUtilPercent } } } } }"
    return gql(api_key, q)["data"]["myself"]


def create_pod(
    api_key: str,
    gpu_id: str,
    *,
    run_id: str,
    cloud_type: str,
    image_name: str,
    bundle_url: str,
    bootstrap_path: Path,
    volume_gb: int = 120,
    container_disk_gb: int = 40,
) -> Dict[str, Any]:
    """Create an on-demand RunPod pod using env vars + dockerArgs entrypoint."""
    supabase_url = os.environ["SUPABASE_URL"].strip()
    supabase_key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    bootstrap_b64 = base64.b64encode(bootstrap_path.read_bytes()).decode("ascii")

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
    pod_input = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "volumeInGb": volume_gb,
        "containerDiskInGb": container_disk_gb,
        "minVcpuCount": 4,
        "minMemoryInGb": 24,
        "gpuTypeId": gpu_id,
        "name": f"a2-worker-{run_id}",
        "imageName": image_name,
        "dockerArgs": 'bash -c "printenv BOOTSTRAP_B64 | base64 -d > /tmp/bootstrap.sh && bash /tmp/bootstrap.sh"',
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "startJupyter": False,
        "startSsh": False,
        "supportPublicIp": True,
        "env": [
            {"key": "SUPABASE_URL", "value": supabase_url},
            {"key": "SUPABASE_SERVICE_ROLE_KEY", "value": supabase_key},
            {"key": "BUNDLE_URL", "value": bundle_url},
            {"key": "RUNPOD_RUN_ID", "value": run_id},
            {"key": "APPROACH2_QWEN_CFG", "value": os.environ.get("APPROACH2_QWEN_CFG", "1.0")},
            {"key": "APPROACH2_DIFFUSERS_SPEC", "value": os.environ.get("APPROACH2_DIFFUSERS_SPEC", "")},
            {"key": "APPROACH2_TRANSFORMERS_SPEC", "value": os.environ.get("APPROACH2_TRANSFORMERS_SPEC", "")},
            {"key": "APPROACH2_HUB_SPEC", "value": os.environ.get("APPROACH2_HUB_SPEC", "")},
            {"key": "APPROACH2_DEP_PIN_RELAX", "value": os.environ.get("APPROACH2_DEP_PIN_RELAX", "")},
            {"key": "APPROACH2_PEAK_VRAM_GB", "value": os.environ.get("APPROACH2_PEAK_VRAM_GB", "21.5")},
            {"key": "APPROACH2_TOTAL_VRAM_GB", "value": os.environ.get("APPROACH2_TOTAL_VRAM_GB", "24.0")},
            {"key": "APPROACH2_QWEN_PRECISION", "value": os.environ.get("APPROACH2_QWEN_PRECISION", "nf4")},
            {"key": "R2_ACCOUNT_ID", "value": os.environ.get("R2_ACCOUNT_ID", "").strip().strip('"').strip("'")},
            {"key": "R2_ACCESS_KEY_ID", "value": os.environ.get("R2_ACCESS_KEY_ID", "").strip().strip('"').strip("'")},
            {"key": "R2_SECRET_ACCESS_KEY", "value": os.environ.get("R2_SECRET_ACCESS_KEY", "").strip().strip('"').strip("'")},
            {"key": "R2_BUCKET", "value": os.environ.get("R2_BUCKET", "ai-wardrobe").strip().strip('"').strip("'") or "ai-wardrobe"},
            {"key": "BOOTSTRAP_B64", "value": bootstrap_b64},
        ],
    }
    resp = gql(api_key, mut, {"input": pod_input})
    pod = resp["data"]["podFindAndDeployOnDemand"]
    print(
        f"[orchestrator] pod created: id={pod['id']} status={pod.get('desiredStatus')} "
        f"costPerHr=${pod.get('costPerHr')} host={((pod.get('machine') or {}).get('podHostId'))}",
        flush=True,
    )
    return pod


def terminate_pod(api_key: str, pod_id: str) -> None:
    mut = """
    mutation TerminatePod($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    try:
        gql(api_key, mut, {"input": {"podId": pod_id}})
        print(f"[orchestrator] pod {pod_id} TERMINATED (billing stopped)", flush=True)
    except Exception as exc:
        print(f"[orchestrator] WARN podTerminate({pod_id}) error: {exc}", flush=True)


def fetch_job(supabase_url: str, supabase_key: str, job_id: str) -> Optional[Dict[str, Any]]:
    url = f"{supabase_url.rstrip('/')}/rest/v1/approach2_jobs?id=eq.{job_id}&select=id,status,stage,engine,error,render_uri,inter_pass_qa,result,updated_at"
    req = urllib.request.Request(
        url,
        headers={
            "apikey": supabase_key,
            "Authorization": f"Bearer {supabase_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        rows = json.load(r)
    return rows[0] if rows else None


def fetch_remote_log(supabase_url: str, supabase_key: str, run_id: str) -> Optional[bytes]:
    url = f"{supabase_url.rstrip('/')}/storage/v1/object/approach2-artifacts/runpod-logs/{run_id}.log?t={int(time.time())}"
    req = urllib.request.Request(
        url,
        headers={
            "apikey": supabase_key,
            "Authorization": f"Bearer {supabase_key}",
            "Cache-Control": "no-cache",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (400, 404):
            return None
        raise


def head_url(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=os.environ.get("RUNPOD_API_KEY", ""))
    ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    ap.add_argument("--cloud-type", default="ALL", choices=["ALL", "SECURE", "COMMUNITY"])
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--bundle-url", default=DEFAULT_BUNDLE_URL)
    ap.add_argument("--bootstrap", default="runpod/bootstrap.sh")
    ap.add_argument("--job-id", required=True, help="job UUID whose render we wait for")
    ap.add_argument("--max-cost-usd", type=float, default=1.50)
    ap.add_argument("--stall-timeout-min", type=float, default=10.0)
    ap.add_argument("--max-total-min", type=float, default=30.0)
    args = ap.parse_args()

    if not args.api_key:
        sys.exit("Missing --api-key or RUNPOD_API_KEY")
    if "SUPABASE_URL" not in os.environ or "SUPABASE_SERVICE_ROLE_KEY" not in os.environ:
        sys.exit("export SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY before running orchestrator")

    supabase_url = os.environ["SUPABASE_URL"].strip()
    supabase_key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + args.job_id[:8]
    log_dir = Path("runpod/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    local_log = log_dir / f"{run_id}.log"

    acct_before = get_account_info(args.api_key)
    bal_before = float(acct_before.get("clientBalance") or 0.0)
    print(f"[orchestrator] account={acct_before['id']} balance_before=${bal_before:.4f} run_id={run_id}", flush=True)

    pod_id: Optional[str] = None

    def _sig_handler(signum: int, _frame: Any) -> None:
        print(f"[orchestrator] caught signal {signum}, terminating pod...", flush=True)
        if pod_id:
            terminate_pod(args.api_key, pod_id)
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    pod = create_pod(
        args.api_key,
        args.gpu,
        run_id=run_id,
        cloud_type=args.cloud_type,
        image_name=args.image,
        bundle_url=args.bundle_url,
        bootstrap_path=Path(args.bootstrap),
    )
    pod_id = pod["id"]
    cost_per_hr = float(pod.get("costPerHr") or 0.89)

    t0 = time.time()
    last_progress_ts = t0
    last_log_len = 0
    last_job_status = None
    last_pod_status_log = 0.0
    exit_code = 1

    try:
        while True:
            now = time.time()
            elapsed = now - t0
            est_cost = (elapsed / 3600.0) * cost_per_hr

            if est_cost >= args.max_cost_usd:
                raise RuntimeError(f"Budget guardrail hit: est_cost=${est_cost:.3f} >= ${args.max_cost_usd:.2f}")
            if elapsed >= args.max_total_min * 60:
                raise TimeoutError(f"Max runtime exceeded ({args.max_total_min} min)")

            # 1. Check pod status
            acct = get_account_info(args.api_key)
            pod_info = next((p for p in acct.get("pods", []) if p["id"] == pod_id), None)
            if pod_info is None:
                raise RuntimeError(f"Pod {pod_id} disappeared from account!")
            runtime = pod_info.get("runtime") or {}
            uptime = runtime.get("uptimeInSeconds")
            gpus = runtime.get("gpus") or []
            gpu_str = ""
            if gpus:
                g0 = gpus[0]
                gpu_str = f" gpu={g0.get('gpuUtilPercent')}% mem={g0.get('memoryUtilPercent')}%"

            if now - last_pod_status_log >= 30:
                print(
                    f"[orchestrator] t={int(elapsed)}s est=${est_cost:.3f} pod={pod_info.get('desiredStatus')} "
                    f"uptime={uptime}s{gpu_str} log_bytes={last_log_len}",
                    flush=True,
                )
                last_pod_status_log = now

            # 2. Fetch live log from Supabase Storage
            log_bytes = fetch_remote_log(supabase_url, supabase_key, run_id)
            if log_bytes is not None and len(log_bytes) > last_log_len:
                delta = log_bytes[last_log_len:]
                local_log.write_bytes(log_bytes)
                text = delta.decode("utf-8", errors="replace")
                for line in text.splitlines():
                    print(f"[pod] {line}", flush=True)
                last_log_len = len(log_bytes)
                last_progress_ts = now

            # 3. Check job status in Supabase
            job = fetch_job(supabase_url, supabase_key, args.job_id)
            if job is not None:
                st = (job.get("status"), job.get("stage"))
                if st != last_job_status:
                    print(f"[orchestrator] job {args.job_id} status={st[0]} stage={st[1]}", flush=True)
                    last_job_status = st
                    last_progress_ts = now

                if job.get("status") in ("complete", "failed"):
                    # Wait briefly for pod log syncer to flush final lines
                    time.sleep(12)
                    final_log = fetch_remote_log(supabase_url, supabase_key, run_id)
                    if final_log is not None and len(final_log) > last_log_len:
                        delta = final_log[last_log_len:]
                        local_log.write_bytes(final_log)
                        for line in delta.decode("utf-8", errors="replace").splitlines():
                            print(f"[pod] {line}", flush=True)
                        last_log_len = len(final_log)

                    if job.get("status") == "complete" and job.get("render_uri"):
                        http_code = head_url(job["render_uri"])
                        print(
                            f"[orchestrator] JOB COMPLETE! render_uri={job['render_uri']} HTTP={http_code}",
                            flush=True,
                        )
                        print(f"[orchestrator] inter_pass_qa={json.dumps(job.get('inter_pass_qa'))}", flush=True)
                        print(f"[orchestrator] local_log={local_log}", flush=True)
                        exit_code = 0 if http_code == 200 else 1
                        break
                    else:
                        print(
                            f"[orchestrator] JOB FAILED: error={job.get('error')} stage={job.get('stage')}",
                            flush=True,
                        )
                        exit_code = 1
                        break

            # 4. Stall detection (no log or job progress for stall_timeout_min)
            if now - last_progress_ts >= args.stall_timeout_min * 60:
                raise TimeoutError(
                    f"No log/job progress for {args.stall_timeout_min} min "
                    f"(pod_status={pod_info.get('desiredStatus')}, uptime={uptime}, log_bytes={last_log_len})"
                )

            time.sleep(10)
    finally:
        if pod_id:
            terminate_pod(args.api_key, pod_id)
            time.sleep(3)
            try:
                acct_after = get_account_info(args.api_key)
                bal_after = float(acct_after.get("clientBalance") or 0.0)
                rem_pods = acct_after.get("pods", [])
                print(
                    f"[orchestrator] VERIFY_TERMINATED remaining_pods={len(rem_pods)} "
                    f"balance_after=${bal_after:.4f} delta_spend=${bal_before - bal_after:.4f}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[orchestrator] WARN post-terminate verify failed: {exc}", flush=True)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
