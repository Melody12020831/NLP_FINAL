#!/usr/bin/env bash
set -euo pipefail

python -m src.data.prepare_24game \
  --train-path data/processed/train.jsonl \
  --test-path data/processed/test.jsonl
