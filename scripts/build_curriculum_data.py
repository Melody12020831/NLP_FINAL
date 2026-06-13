from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.prepare_24game import difficulty_score
from src.prompts.r1_prompt import build_chat_prompt, build_r1_user_prompt
from src.utils.io import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build difficulty-staged curriculum data for 24-game GRPO.")
    parser.add_argument("--train-file", default="data/processed/train_24game.jsonl")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--stage1-size", type=int, default=5000)
    parser.add_argument("--stage2-size", type=int, default=5000)
    parser.add_argument("--stage3-size", type=int, default=3500)
    return parser.parse_args()


def sorted_key(numbers: list[int]) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in numbers))


def load_unique_rows(path: str | Path) -> dict[tuple[int, ...], dict[str, Any]]:
    rows: dict[tuple[int, ...], dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = sorted_key(row["numbers"])
            rows.setdefault(key, row)
    return rows


def bucket_by_quantile(keys: list[tuple[int, ...]]) -> dict[str, list[tuple[int, ...]]]:
    ranked = sorted(keys, key=difficulty_score)
    n = len(ranked)
    return {
        "easy": ranked[: n // 3],
        "medium": ranked[n // 3 : 2 * n // 3],
        "hard": ranked[2 * n // 3 :],
    }


def sample_combo(pool: list[tuple[int, ...]], rng: random.Random) -> list[int]:
    nums = list(rng.choice(pool))
    rng.shuffle(nums)
    return nums


def make_row(numbers: list[int], split: str, idx: int, bucket: str) -> dict[str, Any]:
    return {
        "id": f"{split}_{idx:05d}",
        "numbers": [int(x) for x in numbers],
        "target": 24,
        "prompt": build_chat_prompt([int(x) for x in numbers], 24),
        "plain_prompt": build_r1_user_prompt([int(x) for x in numbers], 24),
        "solvable": True,
        "source": "curriculum_enumerated",
        "split": split,
        "difficulty_bucket": bucket,
    }


def build_stage(
    buckets: dict[str, list[tuple[int, ...]]],
    weights: dict[str, float],
    size: int,
    split: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    names = list(weights)
    probs = [weights[name] for name in names]
    rows = []
    for idx in range(size):
        bucket = rng.choices(names, weights=probs, k=1)[0]
        numbers = sample_combo(buckets[bucket], rng)
        rows.append(make_row(numbers, split, idx, bucket))
    return rows


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    unique_rows = load_unique_rows(args.train_file)
    buckets = bucket_by_quantile(list(unique_rows))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = {
        "train_curriculum_stage1_easy_medium_24game.jsonl": build_stage(
            buckets,
            {"easy": 0.65, "medium": 0.35},
            args.stage1_size,
            "train_curriculum_stage1",
            rng,
        ),
        "train_curriculum_stage2_balanced_24game.jsonl": build_stage(
            buckets,
            {"easy": 0.34, "medium": 0.33, "hard": 0.33},
            args.stage2_size,
            "train_curriculum_stage2",
            rng,
        ),
        "train_curriculum_stage3_hard_24game.jsonl": build_stage(
            buckets,
            {"medium": 0.20, "hard": 0.80},
            args.stage3_size,
            "train_curriculum_stage3",
            rng,
        ),
    }

    summary: dict[str, dict[str, int]] = {}
    for filename, rows in stages.items():
        write_jsonl(out_dir / filename, rows)
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[str(row["difficulty_bucket"])] += 1
        summary[filename] = dict(sorted(counts.items()))
        print(f"{out_dir / filename}: {len(rows)} rows {summary[filename]}")


if __name__ == "__main__":
    main()
