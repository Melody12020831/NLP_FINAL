from __future__ import annotations

import argparse
import json
import operator
from collections import Counter
from itertools import permutations
from pathlib import Path

OPS = [operator.add, operator.sub, operator.mul, operator.truediv]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}. Run `python -m src.data.prepare_24game` first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_keys(rows: list[dict]) -> set[tuple[int, ...]]:
    return {tuple(sorted(int(x) for x in row["numbers"])) for row in rows}


def can_reach_24(nums: list[float]) -> bool:
    if len(nums) == 1:
        return abs(nums[0] - 24) < 1e-6
    for i, j in permutations(range(len(nums)), 2):
        rest = [nums[k] for k in range(len(nums)) if k != i and k != j]
        for op in OPS:
            try:
                val = op(nums[i], nums[j])
            except ZeroDivisionError:
                continue
            if can_reach_24(rest + [val]):
                return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Check prepared 24-game split files.")
    parser.add_argument("--data-dir", default="data/processed")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    toy = load_jsonl(data_dir / "toy_24game.jsonl")
    print("=== toy[0] ===")
    print(json.dumps(toy[0], indent=2, ensure_ascii=False))

    splits = {}
    print("\n=== split counts ===")
    for name in ["train", "valid", "test_id", "test_ood", "test_hard100", "test_unsolvable"]:
        rows = load_jsonl(data_dir / f"{name}_24game.jsonl")
        splits[name] = rows
        print(f"{name:20s}: {len(rows):4d} solvable={Counter(row.get('solvable') for row in rows)}")

    overlaps = {
        "train∩valid": len(get_keys(splits["train"]) & get_keys(splits["valid"])),
        "train∩test_id": len(get_keys(splits["train"]) & get_keys(splits["test_id"])),
        "valid∩test_id": len(get_keys(splits["valid"]) & get_keys(splits["test_id"])),
        "train∩test_ood": len(get_keys(splits["train"]) & get_keys(splits["test_ood"])),
        "train∩hard100": len(get_keys(splits["train"]) & get_keys(splits["test_hard100"])),
    }
    print()
    for name, count in overlaps.items():
        print(f"{name}: {count}")

    false_solvable = [row for row in splits["test_unsolvable"] if can_reach_24([float(x) for x in row["numbers"]])]
    print(f"\nunsolvable false positives: {len(false_solvable)}")
    blocking_overlap = any(count for count in overlaps.values())
    return 1 if false_solvable or blocking_overlap else 0


if __name__ == "__main__":
    raise SystemExit(main())
