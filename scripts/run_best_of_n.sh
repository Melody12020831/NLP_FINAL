#!/usr/bin/env bash
set -euo pipefail

python -m src.baseline.best_of_n \
  --input data/processed/test.jsonl \
  --output results/baseline/best_of_n.jsonl \
  --n 4
