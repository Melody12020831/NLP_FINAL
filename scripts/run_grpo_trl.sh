#!/usr/bin/env bash
set -euo pipefail

python -m src.grpo.train_trl_grpo --config configs/grpo_trl.yaml
