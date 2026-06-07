from __future__ import annotations

import argparse

from src.data.dataset_utils import enumerate_24_numbers, make_sample, save_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare synthetic 24 game prompts.")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--test-path", default="data/processed/test.jsonl")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    numbers = enumerate_24_numbers(args.max_samples, args.seed)
    rows = [make_sample(nums, f"24game_{i:05d}") for i, nums in enumerate(numbers)]
    save_splits(rows, args.train_path, args.test_path, args.test_ratio, args.seed)
    print(f"wrote {len(rows)} samples to {args.train_path} and {args.test_path}")


if __name__ == "__main__":
    main()
