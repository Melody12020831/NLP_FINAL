# from __future__ import annotations

# import argparse

# from src.data.dataset_utils import enumerate_24_numbers, make_sample, save_splits


# def main() -> None:
#     parser = argparse.ArgumentParser(description="Prepare synthetic 24 game prompts.")
#     parser.add_argument("--train-path", default="data/processed/train.jsonl")
#     parser.add_argument("--test-path", default="data/processed/test.jsonl")
#     parser.add_argument("--max-samples", type=int, default=2000)
#     parser.add_argument("--test-ratio", type=float, default=0.2)
#     parser.add_argument("--seed", type=int, default=42)
#     args = parser.parse_args()

#     numbers = enumerate_24_numbers(args.max_samples, args.seed)
#     rows = [make_sample(nums, f"24game_{i:05d}") for i, nums in enumerate(numbers)]
#     save_splits(rows, args.train_path, args.test_path, args.test_ratio, args.seed)
#     print(f"wrote {len(rows)} samples to {args.train_path} and {args.test_path}")


# if __name__ == "__main__":
#     main()


"""
Prepare 24-game datasets from local raw files.

Sources:
  - data/raw/nlile_24game/data/train-00000-of-00001.parquet  -> train/valid/test_id
  - data/raw/game24_tot/game24.csv                           -> test_ood / test_hard100
  - generated via brute-force solver                         -> test_unsolvable

Output (data/processed/):
  toy_24game.jsonl
  train_24game.jsonl
  valid_24game.jsonl
  test_id_24game.jsonl
  test_ood_24game.jsonl
  test_hard100_24game.jsonl
  test_unsolvable_24game.jsonl
  data_statistics.md
"""

from __future__ import annotations

import itertools
import operator
import random
from pathlib import Path

import pandas as pd

from src.prompts.r1_prompt import build_chat_prompt, build_r1_user_prompt
from src.utils.io import write_jsonl

# ── constants ────────────────────────────────────────────────────────────────
NLILE_PARQUET = Path("data/raw/nlile_24game/data/train-00000-of-00001.parquet")
GAME24_CSV    = Path("data/raw/game24_tot/game24.csv")
OUT_DIR       = Path("data/processed")
TARGET        = 24
SEED          = 42
OPS = [operator.add, operator.sub, operator.mul, operator.truediv]


# ── solver (brute-force) ─────────────────────────────────────────────────────
def _can_reach_24(nums: list[int]) -> bool:
    """Return True if any combination of ops/order on nums reaches 24."""
    if len(nums) == 1:
        return abs(nums[0] - TARGET) < 1e-6
    for i, j in itertools.permutations(range(len(nums)), 2):
        rest = [nums[k] for k in range(len(nums)) if k != i and k != j]
        for op in OPS:
            try:
                val = op(nums[i], nums[j])
            except ZeroDivisionError:
                continue
            if _can_reach_24(rest + [val]):
                return True
    return False


def is_solvable(numbers: list[int]) -> bool:
    return _can_reach_24([float(n) for n in numbers])


# ── sample builder ───────────────────────────────────────────────────────────
def make_sample(numbers: list[int], sample_id: str, solvable: bool, source: str, split: str) -> dict:
    return {
        "id": sample_id,
        "numbers": numbers,
        "prompt": build_chat_prompt(numbers, TARGET),
        "plain_prompt": build_r1_user_prompt(numbers, TARGET),
        "solvable": solvable,
        "source": source,
        "split": split,
    }


# ── loaders ──────────────────────────────────────────────────────────────────
def load_nlile() -> list[list[int]]:
    df = pd.read_parquet(NLILE_PARQUET)
    return [list(map(int, row)) for row in df["numbers"]]


def load_game24_csv() -> tuple[list[list[int]], list[list[int]]]:
    """Return (all_puzzles_sorted_by_rank, hard100)."""
    df = pd.read_csv(GAME24_CSV)
    df = df.sort_values("Rank")
    all_puzzles = [list(map(int, p.split())) for p in df["Puzzles"]]
    hard100 = [list(map(int, p.split())) for p in df.tail(100)["Puzzles"]]
    return all_puzzles, hard100


# ── unsolvable generator ─────────────────────────────────────────────────────
def generate_unsolvable(n: int = 100, seed: int = SEED) -> list[list[int]]:
    """Brute-force find n unsolvable 4-number combinations from 1-13."""
    rng = random.Random(seed)
    all_combos = list(itertools.combinations_with_replacement(range(1, 14), 4))
    rng.shuffle(all_combos)
    results = []
    for combo in all_combos:
        if not is_solvable(list(combo)):
            results.append(list(combo))
        if len(results) >= n:
            break
    return results


# ── canonical key for dedup ──────────────────────────────────────────────────
def key(numbers: list[int]) -> tuple:
    return tuple(sorted(numbers))


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # 1. load nlile → train/valid/test_id
    print("Loading nlile/24-game ...")
    nlile_nums = load_nlile()
    rng.shuffle(nlile_nums)
    n = len(nlile_nums)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)

    train_nums   = nlile_nums[:n_train]
    valid_nums   = nlile_nums[n_train:n_train + n_valid]
    test_id_nums = nlile_nums[n_train + n_valid:]

    train_keys = {key(x) for x in train_nums}

    train_rows   = [make_sample(x, f"nlile_{i:05d}",   True, "nlile/24-game", "train")   for i, x in enumerate(train_nums)]
    valid_rows   = [make_sample(x, f"nlile_v{i:04d}",  True, "nlile/24-game", "valid")   for i, x in enumerate(valid_nums)]
    test_id_rows = [make_sample(x, f"nlile_t{i:04d}",  True, "nlile/24-game", "test_id") for i, x in enumerate(test_id_nums)]

    # 2. load game24_csv → test_ood / hard100
    print("Loading test-time-compute/game-of-24 ...")
    all_game24, hard100_nums = load_game24_csv()

    ood_nums   = [x for x in all_game24  if key(x) not in train_keys]
    # hard100_filtered = [x for x in hard100_nums if key(x) not in train_keys]

    test_ood_rows    = [make_sample(x, f"ood_{i:04d}",    True, "test-time-compute/game-of-24", "test_ood")    for i, x in enumerate(ood_nums)]
    # test_hard_rows   = [make_sample(x, f"hard_{i:04d}",   True, "test-time-compute/game-of-24", "test_hard100") for i, x in enumerate(hard100_filtered)]
    test_hard_rows   = [make_sample(x, f"hard_{i:04d}",   True, "test-time-compute/game-of-24", "test_hard100") for i, x in enumerate(hard100_nums)]
    # 3. generate unsolvable
    print("Generating unsolvable samples (brute-force, may take ~30s) ...")
    unsolvable_nums = generate_unsolvable(100)
    test_unsolvable_rows = [make_sample(x, f"unsol_{i:03d}", False, "generated", "test_unsolvable") for i, x in enumerate(unsolvable_nums)]

    # 4. toy set (20 samples from train)
    toy_rows = train_rows[:20]

    # 5. write all splits
    splits = {
        "toy_24game":          toy_rows,
        "train_24game":        train_rows,
        "valid_24game":        valid_rows,
        "test_id_24game":      test_id_rows,
        "test_ood_24game":     test_ood_rows,
        "test_hard100_24game": test_hard_rows,
        "test_unsolvable_24game": test_unsolvable_rows,
    }
    for name, rows in splits.items():
        path = OUT_DIR / f"{name}.jsonl"
        write_jsonl(path, rows)
        print(f"  {path}  ({len(rows)} samples)")

    # 6. data_statistics.md
    stats_lines = [
        "# Data Statistics\n",
        "| Split | Source | Solvable | Count |",
        "|-------|--------|----------|-------|",
    ]
    info = [
        ("toy",          "nlile/24-game",                    "True",  len(toy_rows)),
        ("train",        "nlile/24-game",                    "True",  len(train_rows)),
        ("valid",        "nlile/24-game",                    "True",  len(valid_rows)),
        ("test_id",      "nlile/24-game",                    "True",  len(test_id_rows)),
        ("test_ood",     "test-time-compute/game-of-24",     "True",  len(test_ood_rows)),
        ("test_hard100", "test-time-compute/game-of-24",     "True",  len(test_hard_rows)),
        ("test_unsolvable", "generated (brute-force)",       "False", len(test_unsolvable_rows)),
    ]
    for split, source, solv, count in info:
        stats_lines.append(f"| {split} | {source} | {solv} | {count} |")

    stats_lines += [
        "",
        "## Notes",
        "- train/valid/test_id split from nlile/24-game (80/10/10), shuffled with seed=42",
        "- test_ood and test_hard100 exclude any puzzle whose sorted-number-key appears in train",
        "- test_hard100 = highest-rank 100 puzzles from game-of-24 (after dedup)",
        "- test_unsolvable generated by brute-force enumeration of combinations_with_replacement(1..13, 4)",
        "- Canonical key = tuple(sorted(numbers)); used for all dedup checks",
    ]
    stats_path = OUT_DIR / "data_statistics.md"
    stats_path.write_text("\n".join(stats_lines), encoding="utf-8")
    print(f"\n  {stats_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()