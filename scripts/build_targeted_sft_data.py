from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from scripts.build_oracle_sft_data import make_row, solve_24_expressions
from src.verifier.reward import verify_24game_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build compact solver-targeted SFT data from failed Best-of-N rows.")
    parser.add_argument("--failure-jsonl", required=True, help="Failed rows from analyze_best_of_n_failures.py.")
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--seed", type=int, default=76)
    parser.add_argument("--solutions-per-combo", type=int, default=4)
    parser.add_argument("--permutations-per-solution", type=int, default=2)
    parser.add_argument("--max-rows", type=int, default=1200)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sorted_key(numbers: list[int]) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in numbers))


def unique_failure_combos(rows: list[dict[str, Any]]) -> list[tuple[int, ...]]:
    seen = set()
    combos = []
    for row in rows:
        combo = sorted_key(row["numbers"])
        if combo not in seen:
            seen.add(combo)
            combos.append(combo)
    return combos


def shuffled_numbers(combo: tuple[int, ...], rng: random.Random) -> list[int]:
    numbers = list(combo)
    rng.shuffle(numbers)
    return numbers


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    failures = read_jsonl(args.failure_jsonl)
    combos = unique_failure_combos(failures)
    rng.shuffle(combos)

    rows = []
    skipped = []
    idx = 0
    for combo in combos:
        expressions = solve_24_expressions(combo, max_solutions=args.solutions_per_combo)
        if not expressions:
            skipped.append(combo)
            continue
        for expression in expressions[: args.solutions_per_combo]:
            for _ in range(args.permutations_per_solution):
                numbers = shuffled_numbers(combo, rng)
                row = make_row(numbers, expression, idx, combo)
                row["id"] = f"sft_targeted_{idx:05d}"
                row["source"] = "oracle_solver_from_bestof_failure"
                row["split"] = "train_sft_targeted"
                rows.append(row)
                idx += 1
                if args.max_rows and len(rows) >= args.max_rows:
                    break
            if args.max_rows and len(rows) >= args.max_rows:
                break
        if args.max_rows and len(rows) >= args.max_rows:
            break

    bad = []
    for row in rows:
        result = verify_24game_output(row["numbers"], row["completion"], 24)
        if not result["is_correct"]:
            bad.append((row["id"], row["numbers"], row["answer"], result["error_type"]))
    if bad:
        raise RuntimeError(f"Targeted SFT verification failed for {len(bad)} rows: {bad[:5]}")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"failed_rows={len(failures)}")
    print(f"unique_failed_combos={len(combos)}")
    print(f"rows={len(rows)}")
    print(f"skipped_unsolved={len(skipped)}")
    print(f"out_file={out_path}")


if __name__ == "__main__":
    main()
