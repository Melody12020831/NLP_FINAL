from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.prompts.r1_prompt import build_chat_prompt, build_r1_user_prompt
from src.verifier.reward import verify_24game_output


TARGET = Fraction(24, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build oracle-solution SFT data for 24-game.")
    parser.add_argument("--train-file", default="data/processed/train_24game.jsonl")
    parser.add_argument("--out-file", default="data/processed/train_sft_oracle_24game.jsonl")
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--samples-per-combo", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-solutions-per-combo", type=int, default=8)
    return parser.parse_args()


def sorted_key(numbers: list[int]) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in numbers))


def load_train_combos(path: str | Path) -> list[tuple[int, ...]]:
    combos = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            combo = sorted_key(row["numbers"])
            if combo not in seen:
                seen.add(combo)
                combos.append(combo)
    return combos


def _combine(a: Fraction, a_expr: str, b: Fraction, b_expr: str) -> list[tuple[Fraction, str]]:
    results = [
        (a + b, f"({a_expr} + {b_expr})"),
        (a - b, f"({a_expr} - {b_expr})"),
        (b - a, f"({b_expr} - {a_expr})"),
        (a * b, f"({a_expr} * {b_expr})"),
    ]
    if b != 0:
        results.append((a / b, f"({a_expr} / {b_expr})"))
    if a != 0:
        results.append((b / a, f"({b_expr} / {a_expr})"))
    return results


def solve_24_expression(numbers: tuple[int, ...]) -> str | None:
    states = tuple((Fraction(n, 1), str(n)) for n in numbers)

    def search(items: tuple[tuple[Fraction, str], ...]) -> str | None:
        if len(items) == 1:
            return items[0][1] if items[0][0] == TARGET else None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                rest = tuple(items[k] for k in range(len(items)) if k not in (i, j))
                a, a_expr = items[i]
                b, b_expr = items[j]
                candidates = _combine(a, a_expr, b, b_expr)
                candidates.sort(key=lambda item: (len(item[1]), item[1]))
                for value, expr in candidates:
                    found = search(rest + ((value, expr),))
                    if found is not None:
                        return found
        return None

    return search(states)


def solve_24_expressions(numbers: tuple[int, ...], max_solutions: int = 8) -> list[str]:
    states = tuple((Fraction(n, 1), str(n)) for n in numbers)
    found: list[str] = []
    seen: set[str] = set()

    def add_solution(expr: str) -> None:
        cleaned = strip_outer_parens(expr)
        compact = cleaned.replace(" ", "")
        if compact not in seen:
            seen.add(compact)
            found.append(cleaned)

    def search(items: tuple[tuple[Fraction, str], ...]) -> None:
        if len(found) >= max_solutions:
            return
        if len(items) == 1:
            if items[0][0] == TARGET:
                add_solution(items[0][1])
            return
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                rest = tuple(items[k] for k in range(len(items)) if k not in (i, j))
                a, a_expr = items[i]
                b, b_expr = items[j]
                candidates = _combine(a, a_expr, b, b_expr)
                candidates.sort(key=lambda item: (len(item[1]), item[1]))
                for value, expr in candidates:
                    search(rest + ((value, expr),))
                    if len(found) >= max_solutions:
                        return

    search(states)
    return found


def strip_outer_parens(expression: str) -> str:
    expr = expression.strip()
    if expr.startswith("(") and expr.endswith(")"):
        depth = 0
        for idx, char in enumerate(expr):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and idx != len(expr) - 1:
                    return expr
        return expr[1:-1].strip()
    return expr


def make_completion(expression: str) -> str:
    return (
        "<think>\n"
        "Use the four numbers exactly once and keep only the final arithmetic expression in the answer.\n"
        "</think>\n"
        "<answer>\n"
        f"{expression}\n"
        "</answer>"
    )


def make_row(numbers: list[int], expression: str, idx: int, combo: tuple[int, ...]) -> dict[str, Any]:
    completion = make_completion(expression)
    prompt = build_chat_prompt(numbers, 24)
    messages = [*prompt, {"role": "assistant", "content": completion}]
    return {
        "id": f"sft_oracle_{idx:05d}",
        "numbers": [int(x) for x in numbers],
        "target": 24,
        "sorted_key": list(combo),
        "prompt": prompt,
        "plain_prompt": build_r1_user_prompt(numbers, 24),
        "completion": completion,
        "messages": messages,
        "answer": expression,
        "source": "oracle_solver",
        "split": "train_sft_oracle",
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    combos = load_train_combos(args.train_file)

    solved: dict[tuple[int, ...], list[str]] = {}
    unsolved = []
    for combo in combos:
        expressions = solve_24_expressions(combo, args.max_solutions_per_combo)
        if not expressions:
            unsolved.append(combo)
            continue
        solved[combo] = expressions

    combo_list = list(solved)
    rng.shuffle(combo_list)
    rows = []
    idx = 0
    for pass_idx in range(args.samples_per_combo):
        pass_combos = list(combo_list)
        rng.shuffle(pass_combos)
        for combo in pass_combos:
            numbers = list(combo)
            rng.shuffle(numbers)
            expression = solved[combo][pass_idx % len(solved[combo])]
            rows.append(make_row(numbers, expression, idx, combo))
            idx += 1
            if args.max_samples and len(rows) >= args.max_samples:
                break
        if args.max_samples and len(rows) >= args.max_samples:
            break

    bad_rows = []
    for row in rows:
        result = verify_24game_output(row["numbers"], row["completion"], 24)
        if not result["is_correct"]:
            bad_rows.append((row["id"], row["numbers"], row["answer"], result["error_type"]))

    if bad_rows:
        preview = bad_rows[:5]
        raise RuntimeError(f"Oracle SFT verification failed for {len(bad_rows)} rows: {preview}")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(tuple(row["sorted_key"]) for row in rows)
    print(f"loaded_unique_train_combos={len(combos)}")
    print(f"solved_unique_combos={len(solved)}")
    print(f"unsolved_unique_combos={len(unsolved)}")
    print(f"total_unique_solutions={sum(len(v) for v in solved.values())}")
    print(f"rows={len(rows)}")
    print(f"unique_combos_in_output={len(counts)}")
    print(f"out_file={out_path}")


if __name__ == "__main__":
    main()
