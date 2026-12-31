#!/bin/bash
# RunPod pod-side bootstrap: live log sync -> deps -> v18 bundle -> worker loop.
# Runs inside a RunPod PyTorch 2.x container (CUDA preinstalled).
set -euo pipefail

mkdir -p /workspace /workspace/a2-cache
cd /workspace

LOG_FILE="/workspace/runpod_worker.log"
: > "$LOG_FILE"

export PYTHONUNBUFFERED=1
export APPROACH2_CACHE_DIR="/workspace/a2-cache"
export HF_HOME="/workspace/a2-cache/huggingface"
export HUGGINGFACE_HUB_CACHE="/workspace/a2-cache/huggingface/hub"
export TORCH_HOME="/workspace/a2-cache/torch"
export INSIGHTFACE_HOME="/workspace/a2-cache/onnx"
export HF_HUB_DISABLE_XET=1
export HF_XET_HIGH_PERFORMANCE=0
unset HF_HUB_ENABLE_HF_TRANSFER || true
export TMPDIR="/tmp"
mkdir -p /tmp
export USE_HUB_KERNELS=0
export APPROACH2_QWEN_CFG="${APPROACH2_QWEN_CFG:-1.0}"
export R2_BUCKET="${R2_BUCKET:-ai-wardrobe}"

upload_log_once() {
  if [ -n "${SUPABASE_URL:-}" ] && [ -n "${SUPABASE_SERVICE_ROLE_KEY:-}" ] && [ -n "${RUNPOD_RUN_ID:-}" ]; then
    python3 - <<'PY' >/dev/null 2>&1 || true
import os, urllib.request
url = f"{os.environ['SUPABASE_URL'].rstrip('/')}/storage/v1/object/approach2-artifacts/runpod-logs/{os.environ['RUNPOD_RUN_ID']}.log"
key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
with open("/workspace/runpod_worker.log", "rb") as f:
    data = f.read()
req = urllib.request.Request(
    url,
    data=data,
    method="POST",
    headers={
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "text/plain",
        "x-upsert": "true",
    },
)
with urllib.request.urlopen(req, timeout=20):
    pass
PY
  fi
}

# Stream all stdout/stderr to both container logs and LOG_FILE
exec > >(tee -a "$LOG_FILE") 2>&1

# Background periodic log uploader to Supabase Storage
(
  last_size=-1
  while true; do
    if [ -f "$LOG_FILE" ]; then
      cur_size=$(wc -c < "$LOG_FILE" 2>/dev/null || echo 0)
      if [ "$cur_size" != "$last_size" ]; then
        upload_log_once
        last_size="$cur_size"
      fi
    fi
    sleep 8
  done
) &
LOG_SYNC_PID=$!

cleanup() {
  rc=$?
  echo "[bootstrap] exiting with code=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  kill "$LOG_SYNC_PID" 2>/dev/null || true
  sleep 1
  upload_log_once
}
trap cleanup EXIT

echo "[bootstrap] start $(date -u +%Y-%m-%dT%H:%M:%SZ) run_id=${RUNPOD_RUN_ID:-none}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h / /workspace || true
python3 --version

# Ensure OpenCV/insightface shared libs exist
if ! ldconfig -p 2>/dev/null | grep -q libGL.so.1; then
  echo "[bootstrap] installing libgl1 + libglib2.0-0"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libgl1 libglib2.0-0 || true
fi

if [ -n "${BUNDLE_URL:-}" ]; then
  BUNDLE_URL_SOURCE="env"
else
  BUNDLE_URL_SOURCE="default"
fi
BUNDLE_URL="${BUNDLE_URL:-https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/worker/a2_worker_bundle_v111.zip}"
export BUNDLE_URL
if [[ "$BUNDLE_URL" =~ a2_worker_bundle_(v[0-9a-z]+)\.zip ]]; then
  BUNDLE_VERSION="${BASH_REMATCH[1]}"
else
  BUNDLE_VERSION="unknown"
fi
echo "[bootstrap] bundle url resolved: source=${BUNDLE_URL_SOURCE} version=${BUNDLE_VERSION} url=${BUNDLE_URL}"

export PIP_CACHE_DIR="/workspace/a2-cache/pip"
mkdir -p "$PIP_CACHE_DIR"

run_pip_with_watchdog() {
  local label="$1"
  shift
  local attempt=1
  local max_attempts=2
  local stall_limit=360
  local heartbeat_sec=20

  while [ "$attempt" -le "$max_attempts" ]; do
    local pip_log="/tmp/pip_${label}_attempt${attempt}.log"
    : > "$pip_log"
    local extra_args=()
    if [ "$attempt" -eq 2 ]; then
      extra_args=(--no-cache-dir)
      echo "[bootstrap] pip ($label) retry #$attempt with --no-cache-dir"
    else
      extra_args=(--cache-dir "$PIP_CACHE_DIR")
      echo "[bootstrap] pip ($label) starting attempt #$attempt"
    fi

    python3 -m pip install --no-input --progress-bar off --retries 5 --timeout 60 --prefer-binary \
      "${extra_args[@]}" "$@" >"$pip_log" 2>&1 &
    local pip_pid=$!

    local start_ts last_out_ts last_size cur_size now elapsed idle stalled
    start_ts=$(date +%s)
    last_out_ts="$start_ts"
    last_size=0
    stalled=0

    while kill -0 "$pip_pid" 2>/dev/null; do
      sleep "$heartbeat_sec"
      now=$(date +%s)
      elapsed=$((now - start_ts))
      cur_size=$(wc -c < "$pip_log" 2>/dev/null || echo 0)
      if [ "$cur_size" -gt "$last_size" ]; then
        tail -c +"$((last_size + 1))" "$pip_log" 2>/dev/null || true
        last_size="$cur_size"
        last_out_ts="$now"
      fi
      idle=$((now - last_out_ts))
      echo "[bootstrap] pip ($label) still running... ${elapsed}s (bytes=${cur_size}, idle=${idle}s)"
      if [ "$idle" -ge "$stall_limit" ]; then
        echo "[bootstrap] WARN pip ($label) stalled for ${idle}s (>= ${stall_limit}s) — killing pid=${pip_pid}"
        kill -TERM "$pip_pid" 2>/dev/null || true
        sleep 3
        kill -KILL "$pip_pid" 2>/dev/null || true
        stalled=1
        break
      fi
    done

    local rc=0
    wait "$pip_pid" || rc=$?
    cur_size=$(wc -c < "$pip_log" 2>/dev/null || echo 0)
    if [ "$cur_size" -gt "$last_size" ]; then
      tail -c +"$((last_size + 1))" "$pip_log" 2>/dev/null || true
    fi

    if [ "$stalled" -eq 0 ] && [ "$rc" -eq 0 ]; then
      echo "[bootstrap] pip ($label) completed OK in $(($(date +%s) - start_ts))s"
      return 0
    fi

    echo "[bootstrap] WARN pip ($label) attempt #$attempt failed (stalled=$stalled rc=$rc)"
    attempt=$((attempt + 1))
  done

  echo "[bootstrap] FATAL pip ($label) failed after $max_attempts attempts"
  return 1
}

echo "[bootstrap] installing python deps"
# H6 (torch-stack coherence), resolved empirically 2026-12-02: pip's newest torch
# (2.15.0) is compiled for CUDA 13.2 but RunPod's 4090 fleet ships driver 12080
# (CUDA 12.8) - torch 2.15 can NEVER init CUDA on these nodes, so there is no
# point attempting it. Always install the cu124 torch stack. The worker never
# imports torchaudio - remove stale copy.
python3 -m pip uninstall -y -q torchaudio >/dev/null 2>&1 || true
run_pip_with_watchdog "torch" \
  "torch==2.6.0" "torchvision==0.21.0" \
  --index-url https://download.pytorch.org/whl/cu124

if [ -n "${APPROACH2_DEP_PIN_RELAX:-}" ]; then
  # shellcheck disable=SC2206
  DEP_ACCEL_PEFT=(${APPROACH2_DEP_PIN_RELAX})
else
  DEP_ACCEL_PEFT=("accelerate>=1.2.0,<1.12" "peft>=0.14.0,<0.19")
fi

run_pip_with_watchdog "deps" \
  "kornia>=0.7.3,<0.8" "jinja2>=3.1.6" \
  "bitsandbytes>=0.46.1" \
  "diffusers${APPROACH2_DIFFUSERS_SPEC:-==0.36.0}" \
  "transformers${APPROACH2_TRANSFORMERS_SPEC:-==4.57.1}" \
  "${DEP_ACCEL_PEFT[@]}" \
  "safetensors>=0.4.5" \
  "einops>=0.8.0" \
  "timm>=1.0.9" \
  "scipy>=1.11.0" \
  "pillow>=10.0.0" \
  "requests>=2.31.0" \
  "huggingface-hub${APPROACH2_HUB_SPEC:->=0.27.0,<1.0}" \
  "sentencepiece" \
  "protobuf" \
  "onnxruntime-gpu>=1.19.0" \
  "insightface>=0.7.3" \
  "rtmlib>=0.0.12" \
  "opencv-python-headless" \
  "matplotlib>=3.5.0" \
  "pytz"

# Track 2 FASHN VTON v1.5 (Apache-2.0, installed --no-deps so pinned torch/diffusers/cv2 stay untouched)
run_pip_with_watchdog "fashn_vton" --no-deps \
  "fashn-human-parser>=0.1.1" \
  "https://github.com/fashn-AI/fashn-vton-1.5/archive/refs/heads/main.zip"

echo "[bootstrap] verifying runtime imports and CUDA"
python3 - <<'PY'
import importlib, inspect, torch
for mod in ("torch", "diffusers", "transformers", "accelerate", "bitsandbytes", "peft", "timm", "einops", "kornia", "scipy", "onnxruntime", "insightface", "rtmlib", "cv2", "requests", "fashn_human_parser", "fashn_vton"):
    m = importlib.import_module(mod)
    print(f"[bootstrap] import OK: {mod}={getattr(m, '__version__', 'ok')}")
from diffusers import QwenImageEditPlusPipeline
import diffusers as _df, transformers as _tf
if "${APPROACH2_DIFFUSERS_SPEC:-}" == "":
    assert _df.__version__ == "0.36.0", f"H1 drift: diffusers {_df.__version__} != 0.36.0"
    assert _tf.__version__.startswith("4.57."), f"H1 drift: transformers {_tf.__version__} != 4.57.x"
    print(f"[bootstrap] H1 PINNED OK: diffusers={_df.__version__} transformers={_tf.__version__}")
else:
    print(f"[bootstrap] H9 OVERRIDE MODE: diffusers={_df.__version__} transformers={_tf.__version__}")
print("[bootstrap] QwenImageEditPlusPipeline OK")
print(f"[bootstrap] QwenImageEditPlusPipeline.__call__ signature: {inspect.signature(QwenImageEditPlusPipeline.__call__)}")
# cu124 torch matches the node driver; if CUDA is still unavailable after
# retries the node is bad - fail loudly, no reinstall loop needed anymore.
# torch 2.6.0: diffusers 0.36.0 Qwen attention path requires enable_gqa (torch
# >= 2.5); 2.4.1 fails with "unexpected keyword argument 'enable_gqa'".
import sys as _sys, time as _time
_cuda_ok = False
for _attempt in range(1, 4):
    try:
        if torch.cuda.is_available():
            _cuda_ok = True
            break
    except Exception as _e:
        print(f"[bootstrap] CUDA check raised (attempt {_attempt}/3): {_e}")
    print(f"[bootstrap] CUDA not ready (attempt {_attempt}/3) - waiting 10s")
    _time.sleep(10)
if not _cuda_ok:
    print("[bootstrap] FATAL: CUDA unavailable with torch 2.4.1+cu124 after retries - bad node")
    _sys.exit(4)
props = torch.cuda.get_device_properties(0)
print(f"[bootstrap] CUDA OK: {props.name} ({props.total_memory / 1e9:.1f} GB)")
PY

echo "[bootstrap] pre-fetching pose checkpoints via aria2c (multi-connection)"
mkdir -p /workspace/a2-cache/torch/hub/checkpoints
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq aria2 unzip >/dev/null 2>&1 || true
CKPT=/workspace/a2-cache/torch/hub/checkpoints
YOLOX_ZIP="$CKPT/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
RTMW_ZIP="$CKPT/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip"
if [ ! -f "$CKPT/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx" ]; then
  aria2c -q -x 16 -s 16 -c -d "$CKPT" -o "yolox_m_8xb8-300e_humanart-c2c7a14a.zip" \
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip" || true
  (cd "$CKPT" && unzip -o -q yolox_m_8xb8-300e_humanart-c2c7a14a.zip || true)
fi
if [ ! -f "$CKPT/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.onnx" ]; then
  aria2c -q -x 16 -s 16 -c -d "$CKPT" -o "rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip" \
    "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip" || true
  (cd "$CKPT" && unzip -o -q rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip || true)
fi
ls -la "$CKPT" | grep -E "onnx" || echo "[bootstrap] WARN checkpoints not found after prefetch"

prefetch_file_with_watchdog() {
  local label="$1"
  local url="$2"
  local dest="$3"
  local min_bytes="$4"
  local dest_dir dest_name part_file
  dest_dir="$(dirname "$dest")"
  dest_name="$(basename "$dest")"
  part_file="${dest}.part"
  mkdir -p "$dest_dir"

  if [ -f "$dest" ]; then
    local existing_bytes
    existing_bytes=$(stat -c %s "$dest" 2>/dev/null || wc -c < "$dest" 2>/dev/null || echo 0)
    if [ "$existing_bytes" -ge "$min_bytes" ]; then
      echo "[bootstrap] prefetch ($label) already present (${existing_bytes} bytes >= ${min_bytes}) — skipping"
      return 0
    fi
    echo "[bootstrap] WARN prefetch ($label) existing file too small (${existing_bytes} < ${min_bytes}) — re-downloading"
    rm -f "$dest"
  fi

  local attempt=1
  local max_attempts=2
  local stall_limit=240
  local max_total=600
  local heartbeat_sec=20

  while [ "$attempt" -le "$max_attempts" ]; do
    local dl_log="/tmp/prefetch_${label}_attempt${attempt}.log"
    : > "$dl_log"
    local dl_pid
    if [ "$attempt" -eq 1 ] && command -v aria2c >/dev/null 2>&1; then
      echo "[bootstrap] prefetch ($label) attempt #$attempt via aria2c -> $dest"
      aria2c -q -x 8 -s 8 -c --file-allocation=none \
        --max-tries=5 --retry-wait=5 --connect-timeout=30 --timeout=60 \
        -d "$dest_dir" -o "${dest_name}.part" "$url" >"$dl_log" 2>&1 &
      dl_pid=$!
    else
      rm -f "$part_file" "${part_file}.aria2"
      echo "[bootstrap] prefetch ($label) attempt #$attempt via curl -> $dest"
      curl -fsSL --retry 5 --retry-delay 5 --connect-timeout 30 --max-time "$max_total" \
        -o "$part_file" "$url" >"$dl_log" 2>&1 &
      dl_pid=$!
    fi

    local start_ts last_growth_ts last_prog cur_prog cur_size now elapsed idle stalled
    start_ts=$(date +%s)
    last_growth_ts="$start_ts"
    last_prog=""
    stalled=0

    while kill -0 "$dl_pid" 2>/dev/null; do
      sleep "$heartbeat_sec"
      now=$(date +%s)
      elapsed=$((now - start_ts))
      cur_prog=$(stat -c '%b:%s:%Y' "$part_file" 2>/dev/null || echo "0:0:0")
      cur_size=$(stat -c %s "$part_file" 2>/dev/null || wc -c < "$part_file" 2>/dev/null || echo 0)
      if [ "$cur_prog" != "$last_prog" ]; then
        last_prog="$cur_prog"
        last_growth_ts="$now"
      fi
      idle=$((now - last_growth_ts))
      echo "[bootstrap] prefetch ($label) running... ${elapsed}s (bytes=${cur_size}, idle=${idle}s)"
      if [ "$idle" -ge "$stall_limit" ] || [ "$elapsed" -ge "$max_total" ]; then
        echo "[bootstrap] WARN prefetch ($label) stalled/timed out (elapsed=${elapsed}s idle=${idle}s) — killing pid=${dl_pid}"
        kill -TERM "$dl_pid" 2>/dev/null || true
        sleep 3
        kill -KILL "$dl_pid" 2>/dev/null || true
        stalled=1
        break
      fi
    done

    local rc=0
    wait "$dl_pid" || rc=$?
    if [ -s "$dl_log" ]; then
      tail -n 20 "$dl_log" || true
    fi

    local final_bytes=0
    if [ -f "$part_file" ]; then
      final_bytes=$(stat -c %s "$part_file" 2>/dev/null || wc -c < "$part_file" 2>/dev/null || echo 0)
    fi

    if [ "$stalled" -eq 0 ] && [ "$rc" -eq 0 ] && [ "$final_bytes" -ge "$min_bytes" ]; then
      mv -f "$part_file" "$dest"
      rm -f "${part_file}.aria2"
      echo "[bootstrap] prefetch ($label) OK: ${final_bytes} bytes in $(($(date +%s) - start_ts))s"
      return 0
    fi

    echo "[bootstrap] WARN prefetch ($label) attempt #$attempt failed (stalled=$stalled rc=$rc bytes=$final_bytes min=$min_bytes)"
    rm -f "$part_file" "${part_file}.aria2"
    attempt=$((attempt + 1))
  done

  echo "[bootstrap] WARN prefetch ($label) failed after $max_attempts attempts"
  return 1
}

# Pre-fetch insightface buffalo_l so PerceptionSuite (ArcFace QA) never stalls fresh pods
# (attempt 25 killed by watchdog: github.com download at 100KB/s mid-render). insightface 2.2
# defaults to root=~/.insightface (/root/.insightface/models/buffalo_l/*.onnx); buffalo_l.zip
# unpacks flat with det_10g.onnx, w600k_r50.onnx, 2d106det.onnx, 1k3d68.onnx, genderage.onnx.
BUFFALO_MODELS_DIR="/root/.insightface/models"
BUFFALO_ZIP="${BUFFALO_MODELS_DIR}/buffalo_l.zip"
BUFFALO_DIR="${BUFFALO_MODELS_DIR}/buffalo_l"
mkdir -p "$BUFFALO_MODELS_DIR"
if [ ! -f "$BUFFALO_ZIP" ] || ! unzip -tq "$BUFFALO_ZIP" >/dev/null 2>&1; then
  rm -f "$BUFFALO_ZIP"
  aria2c -q -x 8 -s 8 -c -d "$BUFFALO_MODELS_DIR" -o buffalo_l.zip \
    "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip" || \
    curl -fsSL --retry 3 -o "$BUFFALO_ZIP" \
      "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip" || \
    echo "[bootstrap] WARN buffalo_l prefetch failed (worker will download lazily)"
fi
if [ -f "$BUFFALO_ZIP" ] && { [ ! -f "${BUFFALO_DIR}/det_10g.onnx" ] || [ ! -f "${BUFFALO_DIR}/w600k_r50.onnx" ]; }; then
  mkdir -p "$BUFFALO_DIR"
  unzip -o -q "$BUFFALO_ZIP" -d "$BUFFALO_DIR" || true
  # Guard against nested subdir layout (models/buffalo_l/buffalo_l/*.onnx -> models/buffalo_l/*.onnx)
  if [ -d "${BUFFALO_DIR}/buffalo_l" ] && [ ! -f "${BUFFALO_DIR}/det_10g.onnx" ]; then
    mv -f "${BUFFALO_DIR}/buffalo_l"/*.onnx "${BUFFALO_DIR}/" 2>/dev/null || true
    rmdir "${BUFFALO_DIR}/buffalo_l" 2>/dev/null || true
  fi
fi
echo "[bootstrap] insightface buffalo_l unpacked dir (${BUFFALO_DIR}):"
ls -lh "$BUFFALO_DIR" 2>/dev/null || echo "[bootstrap] WARN ${BUFFALO_DIR} missing after prefetch"

# Pre-fetch insightface antelopev2 (v99 bug #16): InstantID's ip-adapter.bin Resampler(512)
# was trained against antelopev2/glintr100 embeddings (official infer_img2img.py uses
# FaceAnalysis(name='antelopev2')). Download all 5 ONNX files FLAT from the ungated
# DIAMONIK7777/antelopev2 HF mirror directly into /root/.insightface/models/antelopev2/
# (top-level layout insightface 2.2 expects; no zip extraction -> no nesting).
ANTELOPE_DIR="/root/.insightface/models/antelopev2"
ANTELOPE_BASE_URL="https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main"
mkdir -p "$ANTELOPE_DIR"
prefetch_file_with_watchdog "antelopev2_glintr100" \
  "${ANTELOPE_BASE_URL}/glintr100.onnx" \
  "${ANTELOPE_DIR}/glintr100.onnx" \
  250000000 || echo "[bootstrap] WARN antelopev2 glintr100.onnx prefetch failed"
prefetch_file_with_watchdog "antelopev2_scrfd_10g_bnkps" \
  "${ANTELOPE_BASE_URL}/scrfd_10g_bnkps.onnx" \
  "${ANTELOPE_DIR}/scrfd_10g_bnkps.onnx" \
  15000000 || echo "[bootstrap] WARN antelopev2 scrfd_10g_bnkps.onnx prefetch failed"
prefetch_file_with_watchdog "antelopev2_1k3d68" \
  "${ANTELOPE_BASE_URL}/1k3d68.onnx" \
  "${ANTELOPE_DIR}/1k3d68.onnx" \
  135000000 || echo "[bootstrap] WARN antelopev2 1k3d68.onnx prefetch failed"
prefetch_file_with_watchdog "antelopev2_2d106det" \
  "${ANTELOPE_BASE_URL}/2d106det.onnx" \
  "${ANTELOPE_DIR}/2d106det.onnx" \
  4500000 || echo "[bootstrap] WARN antelopev2 2d106det.onnx prefetch failed"
prefetch_file_with_watchdog "antelopev2_genderage" \
  "${ANTELOPE_BASE_URL}/genderage.onnx" \
  "${ANTELOPE_DIR}/genderage.onnx" \
  1000000 || echo "[bootstrap] WARN antelopev2 genderage.onnx prefetch failed"
echo "[bootstrap] insightface antelopev2 unpacked dir (${ANTELOPE_DIR}):"
ls -lh "$ANTELOPE_DIR" 2>/dev/null || echo "[bootstrap] WARN ${ANTELOPE_DIR} missing after prefetch"
echo "[bootstrap] checkpoint pre-fetch done"

# Pre-fetch FASHN VTON v1.5 weights directly over plain HTTP (no hf-xet chunk reconstruction)
# into the exact layout _ensure_fashn15_weights expects (/workspace/a2-cache/fashn_vton_15),
# so first job claim skips the ~2GB download completely.
echo "[bootstrap] pre-fetching FASHN v1.5 weights -> /workspace/a2-cache/fashn_vton_15 (direct HTTP, no xet)"
FASHN_DIR="/workspace/a2-cache/fashn_vton_15"
mkdir -p "$FASHN_DIR/dwpose"
prefetch_file_with_watchdog "fashn_model" \
  "https://huggingface.co/fashn-ai/fashn-vton-1.5/resolve/main/model.safetensors" \
  "$FASHN_DIR/model.safetensors" \
  1500000000 || echo "[bootstrap] WARN fashn model.safetensors prefetch failed (worker fallback uses HF_HUB_DISABLE_XET=1)"
prefetch_file_with_watchdog "fashn_dwpose_yolox" \
  "https://huggingface.co/fashn-ai/DWPose/resolve/main/yolox_l.onnx" \
  "$FASHN_DIR/dwpose/yolox_l.onnx" \
  150000000 || echo "[bootstrap] WARN fashn dwpose yolox_l.onnx prefetch failed (worker fallback uses HF_HUB_DISABLE_XET=1)"
prefetch_file_with_watchdog "fashn_dwpose_body" \
  "https://huggingface.co/fashn-ai/DWPose/resolve/main/dw-ll_ucoco_384.onnx" \
  "$FASHN_DIR/dwpose/dw-ll_ucoco_384.onnx" \
  100000000 || echo "[bootstrap] WARN fashn dwpose dw-ll_ucoco_384.onnx prefetch failed (worker fallback uses HF_HUB_DISABLE_XET=1)"

if [ -f "$FASHN_DIR/model.safetensors" ]; then
  _fashn_bytes=$(stat -c %s "$FASHN_DIR/model.safetensors" 2>/dev/null || wc -c < "$FASHN_DIR/model.safetensors" 2>/dev/null || echo 0)
  _fashn_mb=$(( (_fashn_bytes + 524288) / 1048576 ))
  echo "[bootstrap] fashn weights pre-fetched: model.safetensors ${_fashn_mb}MB"
fi
ls -lh "$FASHN_DIR" "$FASHN_DIR/dwpose" 2>/dev/null || true
echo "[bootstrap] disk usage after prefetch:"
df -h / /workspace || true
du -sh /workspace/* /workspace/a2-cache/* 2>/dev/null || true

echo "[bootstrap] fetching bundle: $BUNDLE_URL"
if [[ "$BUNDLE_URL" == *"/storage/v1/object/public/"* ]] && [ -n "${SUPABASE_SERVICE_ROLE_KEY:-}" ]; then
  AUTH_BUNDLE_URL="$(printf '%s' "$BUNDLE_URL" | sed 's|/storage/v1/object/public/|/storage/v1/object/authenticated/|')"
  echo "[bootstrap] using authenticated Supabase Storage fetch for private bucket"
  curl -fsSL \
    -H "apikey: ${SUPABASE_SERVICE_ROLE_KEY}" \
    -H "Authorization: Bearer ${SUPABASE_SERVICE_ROLE_KEY}" \
    -o /workspace/bundle.zip "$AUTH_BUNDLE_URL"
else
  curl -fsSL -o /workspace/bundle.zip "$BUNDLE_URL"
fi
python3 - <<'PY'
import os, zipfile
z = zipfile.ZipFile('/workspace/bundle.zip')
synth = z.read('approach2_worker/track1_synth.py').decode()
wrkr = z.read('approach2_worker/worker.py').decode()
cfg = z.read('approach2_worker/config.py').decode()
assert '\nimport os\n' in synth, 'os import missing'
assert 'PIPE CALL' in synth and 'RENDER OUT' in synth and '_flatten_rgba_on_white' in wrkr
import re as _re
_bm = _re.search(r'a2_worker_bundle_(v[0-9a-z]+)\.zip', os.environ.get('BUNDLE_URL', ''))
_cm = _re.search(r'WORKER_BUNDLE_VERSION\s*=\s*"(v[0-9a-z]+)"', cfg)
assert _bm and _cm and _bm.group(1) == _cm.group(1), 'bundle version mismatch: url=%s cfg=%s' % (_bm.group(1) if _bm else None, _cm.group(1) if _cm else None)
assert 'sanitize_garment_cutout' in wrkr, 'alpha repair missing'
print('[bootstrap] bundle content-verified')
PY

mkdir -p /workspace/ai-wardrobe-a2
rm -rf /workspace/ai-wardrobe-a2/*
python3 - <<'PY'
import zipfile, tempfile, shutil
from pathlib import Path
td = tempfile.mkdtemp()
with zipfile.ZipFile('/workspace/bundle.zip') as z:
    z.extractall(td)
root = next(p.parent.parent for p in Path(td).rglob('worker.py') if p.parent.name == 'approach2_worker')
shutil.copytree(root, '/workspace/ai-wardrobe-a2', dirs_exist_ok=True)
shutil.rmtree(td)
PY

echo "[bootstrap] starting worker (render job claims from Supabase queue)"
cd /workspace/ai-wardrobe-a2
python3 -u -m approach2_worker.worker --active-poll 2 --idle-poll 10 --post-job-exit 120
WORKER_RC=$?
echo "[bootstrap] worker exited rc=$WORKER_RC at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
# J directive 2026-12-03: pod self-terminate after worker exit so billing stops
# even when the engine machine is asleep (autoscaler cannot enforce then).
if [ -n "${RUNPOD_API_KEY:-}" ]; then
  python3 - <<'PY' || true
import json, os, urllib.request
key = os.environ.get("RUNPOD_API_KEY")
run_id = os.environ.get("RUNPOD_RUN_ID", "")
q = '{ myself { pods { id name desiredStatus } } }'
req = urllib.request.Request("https://api.runpod.io/graphql",
    data=json.dumps({"query": q}).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST")
pods = (json.load(urllib.request.urlopen(req))["data"]["myself"]["pods"] or [])
me = [p for p in pods if p["name"].endswith(run_id)]
if me:
    pid = me[0]["id"]
    mut = 'mutation TerminatePod($input: PodTerminateInput!) { podTerminate(input: $input) }'
    req = urllib.request.Request("https://api.runpod.io/graphql",
        data=json.dumps({"query": mut, "variables": {"input": {"podId": pid}}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST")
    resp = json.load(urllib.request.urlopen(req))
    print(f"[bootstrap] pod self-terminate {pid}: {resp.get('data')}")
else:
    print("[bootstrap] pod self-terminate: pod not found by run_id (already gone)")
PY
fi
