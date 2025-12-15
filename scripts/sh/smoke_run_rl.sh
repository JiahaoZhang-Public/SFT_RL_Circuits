#!/usr/bin/env bash
set -euo pipefail

# Minimal smoke test for RL pipeline.
# Assumes an existing small SFT checkpoint at $SFT_DIR.

SFT_DIR=${SFT_DIR:-"outputs/sft/checkpoint-last"}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/rl_smoke"}

python scripts/py/run/run_rl.py \
  --sft-dir "$SFT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --total-steps 2 \
  --rollout-batch-size 2 \
  --ppo-epochs 1 \
  --eval-every 2 \
  --seed 0 \
  --project "sft-rl-circuits" \
  --run-name "rl-smoke-$(date +%s)"
