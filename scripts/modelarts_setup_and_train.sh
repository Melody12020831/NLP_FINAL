#!/usr/bin/env bash
set -euo pipefail

# One-click ModelArts/server setup + smoke/debug GRPO launch.
#
# Typical usage after cloning the repo:
#   bash scripts/modelarts_setup_and_train.sh
#
# Useful overrides:
#   RUN_MODE=debug32 bash scripts/modelarts_setup_and_train.sh
#   RUN_MODE=full USE_LORA=true bash scripts/modelarts_setup_and_train.sh
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/modelarts_setup_and_train.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ENV_NAME="${ENV_NAME:-nlp-final}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-models/${MODEL_NAME//\//__}}"
RUN_MODE="${RUN_MODE:-smoke}"          # smoke | debug32 | full
BASE_CONFIG_PATH="${CONFIG_PATH:-configs/grpo_trl.yaml}"
RUNTIME_CONFIG_PATH="${RUNTIME_CONFIG_PATH:-results/grpo/modelarts_grpo_trl.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/grpo_24game}"
USE_LORA="${USE_LORA:-false}"
DOWNLOAD_MODEL="${DOWNLOAD_MODEL:-true}"
USE_LOCAL_MODEL="${USE_LOCAL_MODEL:-true}"
DOWNLOAD_DATA="${DOWNLOAD_DATA:-true}"
DATA_MODE="${DATA_MODE:-auto}"         # auto | formal | synthetic
ALLOW_SYNTHETIC_FALLBACK="${ALLOW_SYNTHETIC_FALLBACK:-true}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
RUN_NAME="${RUN_NAME:-}"

if [[ -n "${HF_ENDPOINT:-}" ]]; then
  export HF_ENDPOINT
fi
export HF_HOME="${HF_HOME:-$ROOT_DIR/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

echo "==> Repo: $ROOT_DIR"
echo "==> Run mode: $RUN_MODE"
echo "==> Model: $MODEL_NAME"
echo "==> Model local dir: $MODEL_LOCAL_DIR"
echo "==> HF_HOME: $HF_HOME"

if ! command -v conda >/dev/null 2>&1; then
  echo "[FAIL] conda not found. On ModelArts, open a Conda-enabled terminal or install Miniconda first." >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "==> Creating conda env: $ENV_NAME"
  conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
else
  echo "==> Conda env already exists: $ENV_NAME"
fi

conda activate "$ENV_NAME"
python -m pip install --upgrade pip setuptools wheel

echo "==> Installing project dependencies"
pip install -r requirements.txt
pip install peft huggingface_hub

echo "==> Environment check"
python - <<'PY'
import sys
import torch
print("python:", sys.version.replace("\n", " "))
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda_version:", torch.version.cuda)
    print("gpu_count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"gpu_{i}: {props.name}, {props.total_memory / 1024**3:.1f} GiB")
PY

if [[ "$DOWNLOAD_MODEL" == "true" ]]; then
  echo "==> Downloading model snapshot: $MODEL_NAME"
  MODEL_NAME="$MODEL_NAME" MODEL_LOCAL_DIR="$MODEL_LOCAL_DIR" python - <<'PY'
import os
from huggingface_hub import snapshot_download

model = os.environ["MODEL_NAME"]
local_dir = os.environ["MODEL_LOCAL_DIR"]
snapshot_download(
    repo_id=model,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,
)
print(f"model_local_dir={local_dir}")
PY
fi

if [[ "$DOWNLOAD_DATA" == "true" ]]; then
  echo "==> Downloading raw datasets when available"
  set +e
  python - <<'PY'
from pathlib import Path

from datasets import load_dataset

raw_nlile = Path("data/raw/nlile_24game/data")
raw_game24 = Path("data/raw/game24_tot")
raw_nlile.mkdir(parents=True, exist_ok=True)
raw_game24.mkdir(parents=True, exist_ok=True)

ok = True

try:
    ds = load_dataset("nlile/24-game", split="train")
    ds.to_parquet(str(raw_nlile / "train-00000-of-00001.parquet"))
    print("[PASS] downloaded nlile/24-game")
except Exception as exc:
    ok = False
    print(f"[WARN] failed to download nlile/24-game: {exc}")

try:
    ds = load_dataset("test-time-compute/game-of-24", split="train")
    df = ds.to_pandas()
    # prepare_24game.py expects Puzzles and Rank columns. Normalize common variants.
    if "Puzzles" not in df.columns:
        for candidate in ["puzzle", "puzzles", "input", "numbers"]:
            if candidate in df.columns:
                if candidate == "numbers":
                    df["Puzzles"] = df[candidate].apply(lambda x: " ".join(map(str, x)))
                else:
                    df["Puzzles"] = df[candidate]
                break
    if "Rank" not in df.columns:
        for candidate in ["rank", "difficulty", "solved_rate"]:
            if candidate in df.columns:
                df["Rank"] = df[candidate]
                break
    if "Rank" not in df.columns:
        df["Rank"] = range(len(df))
    df[["Rank", "Puzzles"]].to_csv(raw_game24 / "game24.csv", index=False)
    print("[PASS] downloaded test-time-compute/game-of-24")
except Exception as exc:
    ok = False
    print(f"[WARN] failed to download test-time-compute/game-of-24: {exc}")

raise SystemExit(0 if ok else 2)
PY
  data_status=$?
  set -e
  if [[ "$data_status" -ne 0 ]]; then
    if [[ "$ALLOW_SYNTHETIC_FALLBACK" == "true" ]]; then
      echo "[WARN] Raw data download incomplete; synthetic fallback will be used for smoke/debug only."
      DATA_MODE="synthetic"
    else
      echo "[FAIL] Raw data download failed and ALLOW_SYNTHETIC_FALLBACK=false." >&2
      exit 1
    fi
  fi
fi

echo "==> Preparing data: mode=$DATA_MODE"
python -m src.data.prepare_24game --mode "$DATA_MODE"
python src/data/check_data.py

echo "==> Running code/reward checks"
python scripts/check_trl_grpo_usage.py
python scripts/check_reward_boundaries.py
python -m unittest discover -s tests -v
python scripts/smoke_test_trl_grpo.py --config "$BASE_CONFIG_PATH" --max_train_samples 8

case "$RUN_MODE" in
  smoke)
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-8}"
    RUN_NAME="${RUN_NAME:-smoke}"
    ;;
  debug32)
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-32}"
    RUN_NAME="${RUN_NAME:-debug32}"
    ;;
  full)
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
    RUN_NAME="${RUN_NAME:-full_grpo}"
    ;;
  *)
    echo "[FAIL] Unknown RUN_MODE=$RUN_MODE. Use smoke, debug32, or full." >&2
    exit 1
    ;;
esac

echo "==> Patching runtime config values"
export BASE_CONFIG_PATH RUNTIME_CONFIG_PATH MODEL_NAME MODEL_LOCAL_DIR OUTPUT_DIR USE_LORA RUN_MODE USE_LOCAL_MODEL
python - <<'PY'
import os
from pathlib import Path

import yaml

path = Path(os.environ.get("BASE_CONFIG_PATH", "configs/grpo_trl.yaml"))
cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
if os.environ.get("USE_LOCAL_MODEL", "true").lower() == "true":
    cfg["model_name_or_path"] = os.environ["MODEL_LOCAL_DIR"]
else:
    cfg["model_name_or_path"] = os.environ.get("MODEL_NAME", cfg.get("model_name_or_path"))
cfg["output_dir"] = os.environ.get("OUTPUT_DIR", cfg.get("output_dir"))
cfg["use_lora"] = os.environ.get("USE_LORA", str(cfg.get("use_lora", False))).lower() == "true"
if os.environ.get("RUN_MODE") in {"smoke", "debug32"}:
    cfg["run_eval_after_train"] = False
runtime = Path(os.environ.get("RUNTIME_CONFIG_PATH", "results/grpo/modelarts_grpo_trl.yaml"))
runtime.parent.mkdir(parents=True, exist_ok=True)
runtime.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"[PASS] wrote {runtime}")
PY

echo "==> Starting GRPO training"
export CONFIG_PATH="$RUNTIME_CONFIG_PATH"
export OUTPUT_DIR RUN_NAME
if [[ -n "$MAX_TRAIN_SAMPLES" ]]; then
  export MAX_TRAIN_SAMPLES
else
  unset MAX_TRAIN_SAMPLES || true
fi
bash scripts/run_grpo_trl.sh

echo "==> Auditing GRPO logs"
python scripts/analyze_grpo_logs.py \
  --metrics results/grpo/training_metrics.jsonl \
  --output results/grpo/log_audit.json

echo "==> Done"
echo "Checkpoint/adapters: $OUTPUT_DIR"
echo "Metrics: results/grpo/training_metrics.jsonl"
echo "Log audit: results/grpo/log_audit.json"
