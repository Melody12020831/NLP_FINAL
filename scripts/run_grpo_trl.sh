#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

CONFIG_PATH="${CONFIG_PATH:-configs/grpo_trl.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/grpo_24game}"

ARGS=(
  --config "$CONFIG_PATH"
  --output_dir "$OUTPUT_DIR"
)

if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
  ARGS+=(--max_train_samples "$MAX_TRAIN_SAMPLES")
fi

if [[ -n "${RUN_NAME:-}" ]]; then
  ARGS+=(--run_name "$RUN_NAME")
fi

python -m src.grpo.train_trl_grpo "${ARGS[@]}"
