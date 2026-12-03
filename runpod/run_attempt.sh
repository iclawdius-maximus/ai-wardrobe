#!/bin/bash
# Reusable RunPod attempt-16-style cycle runner.
# Usage: bash runpod/run_attempt.sh <job-id> [gpu]
set -euo pipefail
cd "$(dirname "$0")/.."
source runpod/env.private
export SUPABASE_URL SUPABASE_SERVICE_ROLE_KEY
echo "keys loaded: RP=${#RUNPOD_API_KEY}, SB=${#SUPABASE_SERVICE_ROLE_KEY}"
python3 -u runpod/orchestrator.py --api-key "$RUNPOD_API_KEY" --gpu "${2:-NVIDIA GeForce RTX 4090}" --job-id "$1" --max-cost-usd 1.50 --stall-timeout-min 12 --max-total-min 30
