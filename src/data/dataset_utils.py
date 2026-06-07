from __future__ import annotations

import itertools
import random
from pathlib import Path

from src.prompts.r1_prompt import build_chat_prompt, build_r1_user_prompt
from src.utils.io import read_jsonl, write_jsonl


EXAMPLE_NUMBERS = [
    [1, 3, 4, 6],
    [2, 3, 4, 6],
    [3, 3, 8, 8],
    [5, 5, 5, 1],
    [7, 7, 3, 3],
]


def make_sample(numbers: list[int], sample_id: str, target: int = 24) -> dict:
    return {
        "id": sample_id,
        "numbers": numbers,
        "target": target,
        "prompt": build_chat_prompt(numbers, target),
        "plain_prompt": build_r1_user_prompt(numbers, target),
    }


def enumerate_24_numbers(max_samples: int | None = None, seed: int = 42) -> list[list[int]]:
    combos = [list(c) for c in itertools.combinations_with_replacement(range(1, 14), 4)]
    rng = random.Random(seed)
    rng.shuffle(combos)
    return combos[:max_samples] if max_samples else combos


def split_rows(rows: list[dict], test_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    test_size = max(1, int(len(shuffled) * test_ratio)) if shuffled else 0
    return shuffled[test_size:], shuffled[:test_size]


def load_or_examples(path: str | Path) -> list[dict]:
    rows = read_jsonl(path)
    if rows:
        return rows
    return [make_sample(nums, f"example_{i:04d}") for i, nums in enumerate(EXAMPLE_NUMBERS)]


def save_splits(rows: list[dict], train_path: str, test_path: str, test_ratio: float, seed: int) -> None:
    train_rows, test_rows = split_rows(rows, test_ratio, seed)
    write_jsonl(train_path, train_rows)
    write_jsonl(test_path, test_rows)
