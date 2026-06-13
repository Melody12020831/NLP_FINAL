"""Prepare 24-game datasets.

When the expected raw files are available, this script builds the formal
train/valid/ID/OOD/hard/unsolvable splits. When raw files are not present, it
falls back to a deterministic synthetic split so local smoke tests keep working.
"""

from __future__ import annotations

import argparse
import itertools
import operator
import random
from functools import lru_cache
from pathlib import Path

from src.prompts.r1_prompt import build_chat_prompt, build_r1_user_prompt
from src.utils.io import write_jsonl

NLILE_PARQUET = Path("data/raw/nlile_24game/data/train-00000-of-00001.parquet")
GAME24_CSV = Path("data/raw/game24_tot/game24.csv")
TARGET = 24
OPS = [operator.add, operator.sub, operator.mul, operator.truediv]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare formal or synthetic 24-game data splits.")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--test-path", default="data/processed/test.jsonl")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["auto", "formal", "synthetic", "enumerated"], default="auto")
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--valid-size", type=int, default=150)
    parser.add_argument("--test-size", type=int, default=150)
    parser.add_argument("--ood-size", type=int, default=150)
    parser.add_argument("--hard-size", type=int, default=200)
    parser.add_argument("--unsolvable-size", type=int, default=200)
    return parser.parse_args()


@lru_cache(maxsize=None)
def _can_reach_24_cached(nums: tuple[float, ...]) -> bool:
    if len(nums) == 1:
        return abs(nums[0] - TARGET) < 1e-6
    for i, j in itertools.permutations(range(len(nums)), 2):
        rest = [nums[k] for k in range(len(nums)) if k != i and k != j]
        for op in OPS:
            try:
                val = op(nums[i], nums[j])
            except ZeroDivisionError:
                continue
            if _can_reach_24_cached(tuple(sorted(rest + [val]))):
                return True
    return False


def is_solvable(numbers: list[int]) -> bool:
    return _can_reach_24_cached(tuple(sorted(float(n) for n in numbers)))


@lru_cache(maxsize=None)
def _count_solution_paths_cached(nums: tuple[float, ...]) -> int:
    if len(nums) == 1:
        return 1 if abs(nums[0] - TARGET) < 1e-6 else 0
    count = 0
    for i, j in itertools.permutations(range(len(nums)), 2):
        rest = [nums[k] for k in range(len(nums)) if k != i and k != j]
        for op in OPS:
            try:
                val = op(nums[i], nums[j])
            except ZeroDivisionError:
                continue
            count += _count_solution_paths_cached(tuple(sorted(rest + [val])))
    return count


def count_solution_paths(numbers: tuple[int, ...]) -> int:
    return _count_solution_paths_cached(tuple(sorted(float(n) for n in numbers)))


def key(numbers: list[int]) -> tuple[int, ...]:
    return tuple(sorted(int(n) for n in numbers))


def make_sample(numbers: list[int], sample_id: str, solvable: bool, source: str, split: str) -> dict:
    return {
        "id": sample_id,
        "numbers": [int(n) for n in numbers],
        "target": TARGET,
        "prompt": build_chat_prompt([int(n) for n in numbers], TARGET),
        "plain_prompt": build_r1_user_prompt([int(n) for n in numbers], TARGET),
        "solvable": bool(solvable),
        "source": source,
        "split": split,
    }


def load_nlile(path: Path = NLILE_PARQUET) -> list[list[int]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Formal data preparation requires pandas and pyarrow. Install requirements.txt.") from exc
    df = pd.read_parquet(path)
    return [list(map(int, row)) for row in df["numbers"]]


def load_game24_csv(path: Path = GAME24_CSV) -> tuple[list[list[int]], list[list[int]]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Formal data preparation requires pandas. Install requirements.txt.") from exc
    df = pd.read_csv(path).sort_values("Rank")
    all_puzzles = [list(map(int, str(p).split())) for p in df["Puzzles"]]
    hard100 = [list(map(int, str(p).split())) for p in df.tail(100)["Puzzles"]]
    return all_puzzles, hard100


def generate_unsolvable(n: int = 100, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    all_combos = list(itertools.combinations_with_replacement(range(1, 14), 4))
    rng.shuffle(all_combos)
    results = []
    for combo in all_combos:
        nums = list(combo)
        if not is_solvable(nums):
            results.append(nums)
        if len(results) >= n:
            break
    return results


def enumerate_solvable_and_unsolvable() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    solvable = []
    unsolvable = []
    for combo in itertools.combinations_with_replacement(range(1, 14), 4):
        if is_solvable(list(combo)):
            solvable.append(tuple(int(x) for x in combo))
        else:
            unsolvable.append(tuple(int(x) for x in combo))
    return solvable, unsolvable


def difficulty_score(combo: tuple[int, ...]) -> float:
    solution_paths = count_solution_paths(combo)
    has_large = any(x >= 10 for x in combo)
    has_duplicate = len(set(combo)) < len(combo)
    spread = max(combo) - min(combo)
    return (1.0 / (solution_paths + 1.0)) + (0.25 * has_large) + (0.15 * has_duplicate) + (0.01 * spread)


def shuffled_numbers(combo: tuple[int, ...], rng: random.Random) -> list[int]:
    nums = list(combo)
    rng.shuffle(nums)
    return nums


def stratified_take(
    pools: list[list[tuple[int, ...]]],
    size: int,
    rng: random.Random,
) -> list[tuple[int, ...]]:
    selected: list[tuple[int, ...]] = []
    while len(selected) < size and any(pools):
        for pool in pools:
            if pool and len(selected) < size:
                selected.append(pool.pop())
    rng.shuffle(selected)
    return selected


def augment_train_combos(combos: list[tuple[int, ...]], target_size: int, rng: random.Random) -> list[list[int]]:
    if not combos:
        raise ValueError("Cannot augment an empty train combo pool")
    rows: list[list[int]] = []
    shuffled_combos = list(combos)
    rng.shuffle(shuffled_combos)
    for combo in shuffled_combos:
        rows.append(shuffled_numbers(combo, rng))
        if len(rows) >= target_size:
            return rows
    while len(rows) < target_size:
        rows.append(shuffled_numbers(rng.choice(shuffled_combos), rng))
    return rows


def split_rows(numbers: list[list[int]], seed: int) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    rng = random.Random(seed)
    shuffled = list(numbers)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)
    return shuffled[:n_train], shuffled[n_train : n_train + n_valid], shuffled[n_train + n_valid :]


def write_splits(out_dir: Path, splits: dict[str, list[dict]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        write_jsonl(path, rows)
        print(f"  {path} ({len(rows)} samples)")


def write_legacy_aliases(train_path: Path, test_path: Path, train_rows: list[dict], test_rows: list[dict]) -> None:
    write_jsonl(train_path, train_rows)
    write_jsonl(test_path, test_rows)
    print(f"  {train_path} ({len(train_rows)} samples)")
    print(f"  {test_path} ({len(test_rows)} samples)")


def write_statistics(out_dir: Path, info: list[tuple[str, str, str, int]], notes: list[str]) -> None:
    lines = [
        "# Data Statistics\n",
        "| Split | Source | Solvable | Count |",
        "|-------|--------|----------|-------|",
    ]
    for split, source, solvable, count in info:
        lines.append(f"| {split} | {source} | {solvable} | {count} |")
    lines += ["", "## Notes", *[f"- {note}" for note in notes]]
    path = out_dir / "data_statistics.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path}")


def prepare_formal(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    rng = random.Random(args.seed)

    print("Loading nlile/24-game ...")
    nlile_nums = load_nlile()
    train_nums, valid_nums, test_id_nums = split_rows(nlile_nums, args.seed)
    train_keys = {key(x) for x in train_nums}

    train_rows = [make_sample(x, f"nlile_{i:05d}", True, "nlile/24-game", "train") for i, x in enumerate(train_nums)]
    valid_rows = [make_sample(x, f"nlile_v{i:04d}", True, "nlile/24-game", "valid") for i, x in enumerate(valid_nums)]
    test_id_rows = [make_sample(x, f"nlile_t{i:04d}", True, "nlile/24-game", "test_id") for i, x in enumerate(test_id_nums)]

    print("Loading test-time-compute/game-of-24 ...")
    all_game24, hard100_nums = load_game24_csv()
    ood_nums = [x for x in all_game24 if key(x) not in train_keys]
    hard100_filtered = [x for x in hard100_nums if key(x) not in train_keys]
    rng.shuffle(ood_nums)

    test_ood_rows = [
        make_sample(x, f"ood_{i:04d}", True, "test-time-compute/game-of-24", "test_ood")
        for i, x in enumerate(ood_nums)
    ]
    test_hard_rows = [
        make_sample(x, f"hard_{i:04d}", True, "test-time-compute/game-of-24", "test_hard100")
        for i, x in enumerate(hard100_filtered)
    ]

    print("Generating unsolvable samples ...")
    unsolvable_nums = generate_unsolvable(100, args.seed)
    test_unsolvable_rows = [
        make_sample(x, f"unsol_{i:03d}", False, "generated", "test_unsolvable")
        for i, x in enumerate(unsolvable_nums)
    ]

    toy_rows = train_rows[:20]
    write_splits(
        out_dir,
        {
            "toy_24game": toy_rows,
            "train_24game": train_rows,
            "valid_24game": valid_rows,
            "test_id_24game": test_id_rows,
            "test_ood_24game": test_ood_rows,
            "test_hard100_24game": test_hard_rows,
            "test_unsolvable_24game": test_unsolvable_rows,
        },
    )
    write_legacy_aliases(Path(args.train_path), Path(args.test_path), train_rows, test_id_rows)
    write_statistics(
        out_dir,
        [
            ("toy", "nlile/24-game", "True", len(toy_rows)),
            ("train", "nlile/24-game", "True", len(train_rows)),
            ("valid", "nlile/24-game", "True", len(valid_rows)),
            ("test_id", "nlile/24-game", "True", len(test_id_rows)),
            ("test_ood", "test-time-compute/game-of-24", "True", len(test_ood_rows)),
            ("test_hard100", "test-time-compute/game-of-24", "True", len(test_hard_rows)),
            ("test_unsolvable", "generated (brute-force)", "False", len(test_unsolvable_rows)),
        ],
        [
            "train/valid/test_id split from nlile/24-game (80/10/10), shuffled with seed=42",
            "test_ood and test_hard100 exclude puzzles whose sorted-number key appears in train",
            "test_hard100 is the highest-rank game-of-24 tail subset after train-key filtering",
            "test_unsolvable generated by brute-force enumeration of combinations_with_replacement(1..13, 4)",
            "Canonical key = tuple(sorted(numbers)); used for dedup checks",
        ],
    )


def prepare_synthetic(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    combos = [list(c) for c in itertools.combinations_with_replacement(range(1, 14), 4)]
    rng = random.Random(args.seed)
    rng.shuffle(combos)
    combos = combos[: args.max_samples]

    test_size = max(1, int(len(combos) * args.test_ratio))
    valid_size = max(1, int(len(combos) * 0.1))
    test_nums = combos[:test_size]
    valid_nums = combos[test_size : test_size + valid_size]
    train_nums = combos[test_size + valid_size :]
    unsolvable_nums = generate_unsolvable(min(100, max(10, test_size)), args.seed)

    train_rows = [
        make_sample(x, f"synthetic_{i:05d}", is_solvable(x), "synthetic/combinations_1_13", "train")
        for i, x in enumerate(train_nums)
    ]
    valid_rows = [
        make_sample(x, f"synthetic_v{i:04d}", is_solvable(x), "synthetic/combinations_1_13", "valid")
        for i, x in enumerate(valid_nums)
    ]
    test_rows = [
        make_sample(x, f"synthetic_t{i:04d}", is_solvable(x), "synthetic/combinations_1_13", "test_id")
        for i, x in enumerate(test_nums)
    ]
    unsolvable_rows = [
        make_sample(x, f"synthetic_unsol_{i:03d}", False, "synthetic/bruteforce_unsolvable", "test_unsolvable")
        for i, x in enumerate(unsolvable_nums)
    ]

    write_splits(
        out_dir,
        {
            "toy_24game": train_rows[:20],
            "train_24game": train_rows,
            "valid_24game": valid_rows,
            "test_id_24game": test_rows,
            "test_ood_24game": test_rows,
            "test_hard100_24game": test_rows[:100],
            "test_unsolvable_24game": unsolvable_rows,
        },
    )
    write_legacy_aliases(Path(args.train_path), Path(args.test_path), train_rows, test_rows)
    write_statistics(
        out_dir,
        [
            ("toy", "synthetic/combinations_1_13", "Mixed", min(20, len(train_rows))),
            ("train", "synthetic/combinations_1_13", "Mixed", len(train_rows)),
            ("valid", "synthetic/combinations_1_13", "Mixed", len(valid_rows)),
            ("test_id", "synthetic/combinations_1_13", "Mixed", len(test_rows)),
            ("test_ood", "synthetic fallback alias", "Mixed", len(test_rows)),
            ("test_hard100", "synthetic fallback alias", "Mixed", min(100, len(test_rows))),
            ("test_unsolvable", "synthetic/bruteforce_unsolvable", "False", len(unsolvable_rows)),
        ],
        [
            "Synthetic fallback was used because formal raw files were unavailable",
            "Do not use synthetic fallback splits for final report metrics",
            "Formal mode requires nlile parquet and game24 csv under data/raw",
        ],
    )


def prepare_enumerated(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    rng = random.Random(args.seed)
    solvable_pool, unsolvable_pool = enumerate_solvable_and_unsolvable()
    print(f"Enumerated {len(solvable_pool)} solvable and {len(unsolvable_pool)} unsolvable sorted-key combos.")

    ranked_hard = sorted(solvable_pool, key=difficulty_score, reverse=True)
    hard_combos = ranked_hard[: args.hard_size]
    held_out = set(hard_combos)

    remaining = [combo for combo in solvable_pool if combo not in held_out]
    ood_candidates = [
        combo for combo in remaining if any(x >= 10 for x in combo) and (len(set(combo)) < len(combo) or min(combo) <= 2)
    ]
    rng.shuffle(ood_candidates)
    test_ood_combos = ood_candidates[: args.ood_size]
    held_out.update(test_ood_combos)

    remaining = [combo for combo in remaining if combo not in held_out]
    by_difficulty = sorted(remaining, key=difficulty_score)
    third = max(1, len(by_difficulty) // 3)
    easy = by_difficulty[:third]
    medium = by_difficulty[third : 2 * third]
    hardish = by_difficulty[2 * third :]
    for pool in (easy, medium, hardish):
        rng.shuffle(pool)

    valid_combos = stratified_take([easy, medium, hardish], args.valid_size, rng)
    held_out.update(valid_combos)
    test_id_combos = stratified_take([easy, medium, hardish], args.test_size, rng)
    held_out.update(test_id_combos)

    train_combos = [combo for combo in solvable_pool if combo not in held_out]
    rng.shuffle(train_combos)
    train_nums = augment_train_combos(train_combos, args.train_size, rng)

    rng.shuffle(unsolvable_pool)
    unsolvable_combos = unsolvable_pool[: args.unsolvable_size]

    train_rows = [
        make_sample(nums, f"enum_train_{i:05d}", True, "enumerated+order_augmented", "train")
        for i, nums in enumerate(train_nums)
    ]
    valid_rows = [
        make_sample(list(combo), f"enum_valid_{i:04d}", True, "enumerated", "valid")
        for i, combo in enumerate(valid_combos)
    ]
    test_id_rows = [
        make_sample(list(combo), f"enum_test_id_{i:04d}", True, "enumerated", "test_id")
        for i, combo in enumerate(test_id_combos)
    ]
    test_ood_rows = [
        make_sample(shuffled_numbers(combo, rng), f"enum_ood_{i:04d}", True, "enumerated_large_duplicate_ood", "test_ood")
        for i, combo in enumerate(test_ood_combos)
    ]
    test_hard_rows = [
        make_sample(list(combo), f"enum_hard_{i:04d}", True, "enumerated_difficulty_hard", "test_hard100")
        for i, combo in enumerate(hard_combos)
    ]
    unsolvable_rows = [
        make_sample(list(combo), f"enum_unsol_{i:04d}", False, "enumerated_unsolvable", "test_unsolvable")
        for i, combo in enumerate(unsolvable_combos)
    ]

    write_splits(
        out_dir,
        {
            "toy_24game": train_rows[:20],
            "train_24game": train_rows,
            "valid_24game": valid_rows,
            "test_id_24game": test_id_rows,
            "test_ood_24game": test_ood_rows,
            "test_hard100_24game": test_hard_rows,
            "test_unsolvable_24game": unsolvable_rows,
        },
    )
    write_legacy_aliases(Path(args.train_path), Path(args.test_path), train_rows, test_id_rows)
    write_statistics(
        out_dir,
        [
            ("toy", "enumerated+order_augmented", "True", min(20, len(train_rows))),
            ("train", "enumerated+order_augmented", "True", len(train_rows)),
            ("valid", "enumerated", "True", len(valid_rows)),
            ("test_id", "enumerated", "True", len(test_id_rows)),
            ("test_ood", "enumerated_large_duplicate_ood", "True", len(test_ood_rows)),
            ("test_hard100", "enumerated_difficulty_hard", "True", len(test_hard_rows)),
            ("test_unsolvable", "enumerated_unsolvable", "False", len(unsolvable_rows)),
        ],
        [
            f"Enumerated all combinations_with_replacement(1..13, 4): {len(solvable_pool)} solvable, {len(unsolvable_pool)} unsolvable",
            "Training contains only solvable puzzles and is augmented by shuffling number order",
            "Evaluation splits contain one row per sorted-number key",
            "train/valid/test_id/test_ood/test_hard100 sorted keys are mutually disjoint",
            "test_hard100 is selected by the highest internal difficulty score",
            "test_unsolvable is held out and is not used for GRPO training",
            f"seed={args.seed}",
        ],
    )
def main() -> None:
    args = parse_args()
    raw_available = NLILE_PARQUET.exists() and GAME24_CSV.exists()
    if args.mode == "formal" and not raw_available:
        raise FileNotFoundError(
            f"Formal mode requires {NLILE_PARQUET} and {GAME24_CSV}. "
            "Use --mode synthetic for local smoke data."
        )
    if args.mode == "enumerated":
        prepare_enumerated(args)
    elif args.mode == "synthetic" or (args.mode == "auto" and not raw_available):
        if args.mode == "auto":
            print("Raw formal data not found; using synthetic fallback splits.")
        prepare_synthetic(args)
    else:
        prepare_formal(args)
    print("\nDone.")


if __name__ == "__main__":
    main()
