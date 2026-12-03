#!/usr/bin/env bash
# run_attempt_secure.sh <job-id> [gpu] [max-total-min]
# SECURE-cloud wrapper to avoid repeating the masked-key arg mistake.
set -euo pipefail
cd "$(dirname "$0")/.."
source runpod/env.private
export SUPABASE_URL SUPABASE_SERVICE_ROLE_KEY
# Optional pod-wide dependency override (e.g. APPROACH2_DIFFUSERS_SPEC=='>=0.43.0')
if [ -n "${APPROACH2_DIFFUSERS_SPEC:-}" ]; then export APPROACH2_DIFFUSERS_SPEC; fi
if [ -n "${APPROACH2_TRANSFORMERS_SPEC:-}" ]; then export APPROACH2_TRANSFORMERS_SPEC; fi
if [ -n "${APPROACH2_HUB_SPEC:-}" ]; then export APPROACH2_HUB_SPEC; fi
if [ -n "${APPROACH2_DEP_PIN_RELAX:-}" ]; then export APPROACH2_DEP_PIN_RELAX; fi
GPU="${2:-NVIDIA GeForce RTX 4090}"
TOTAL_MIN="${3:-40}"
exec python3 -u runpod/orchestrator.py \
  --api-key "$RUNPOD_API_KEY" \
  --gpu "$GPU" \
  --cloud-type SECURE \
  --job-id "$1" \
  --max-cost-usd 2.50 \
  --stall-timeout-min 15 \
  --max-total-min "$TOTAL_MIN"
