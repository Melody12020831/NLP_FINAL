from __future__ import annotations

import argparse
import random

from src.data.dataset_utils import make_sample
from src.utils.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare simple Countdown-style OOD prompts.")
    parser.add_argument("--output", default="data/processed/ood.jsonl")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for i in range(args.num_samples):
        nums = [rng.randint(1, 20) for _ in range(4)]
        rows.append(make_sample(nums, f"countdown_ood_{i:05d}", target=24))
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} OOD samples to {args.output}")


if __name__ == "__main__":
    main()
