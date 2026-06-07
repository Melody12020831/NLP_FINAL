#!/usr/bin/env bash
set -euo pipefail

python -m src.eval.aggregate \
  --inputs results/baseline/cot.jsonl results/baseline/best_of_n.jsonl \
  --output results/eval/metrics.json
python -m src.eval.visualize \
  --metrics results/eval/metrics.json \
  --output results/figures/success_rate.png
