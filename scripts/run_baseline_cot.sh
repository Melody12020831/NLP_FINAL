#!/usr/bin/env bash
set -euo pipefail

python -m src.baseline.cot_baseline \
  --input data/processed/test.jsonl \
  --output results/baseline/cot.jsonl
