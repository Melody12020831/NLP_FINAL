from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.data.dataset_utils import make_sample, save_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a Game24/ToT CSV into JSONL prompts.")
    parser.add_argument("--input", default="data/raw/game24.csv")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--test-path", default="data/processed/test.jsonl")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    with Path(args.input).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            raw = row.get("Puzzles") or row.get("numbers") or row.get("input") or ""
            nums = [int(x) for x in raw.replace(",", " ").split()]
            if len(nums) == 4:
                rows.append(make_sample(nums, f"game24_tot_{i:05d}"))
    save_splits(rows, args.train_path, args.test_path, args.test_ratio, args.seed)
    print(f"converted {len(rows)} rows from {args.input}")


if __name__ == "__main__":
    main()
