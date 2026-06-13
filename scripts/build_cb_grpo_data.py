from __future__ import annotations

import argparse
import json
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prompts.r1_prompt import SYSTEM_PROMPT
from src.verifier.branch_search import count_successor_solutions, fraction_to_text

TARGET = Fraction(24, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build counterfactual-branch GRPO prompts for 24-game.")
    parser.add_argument("--train-file", default="data/processed/train_24game.jsonl")
    parser.add_argument("--out-file", default="data/processed/train_cb_grpo_24game.jsonl")
    parser.add_argument("--max-rows", type=int, default=6000)
    parser.add_argument("--max-traces-per-combo", type=int, default=2)
    parser.add_argument("--seed", type=int, default=88)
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


def state_text(state: list[tuple[Fraction, str]]) -> str:
    lines = []
    for idx, (value, expr) in enumerate(state):
        lines.append(f"- {idx}: {fraction_to_text(value)} from {expr}")
    return "\n".join(lines)


def build_branch_prompt(numbers: list[int], state: list[tuple[Fraction, str]], target: int = 24) -> list[dict[str, str]]:
    nums = ", ".join(str(n) for n in numbers)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Original numbers: {nums}. Target: {target}.\n"
                "Current state contains partial expressions that already use disjoint original numbers:\n"
                f"{state_text(state)}\n\n"
                "Continue from this state until one expression remains. "
                "In <think>, the first line must be exactly like `Step 1: expression = value` and must combine two current-state entries. "
                "Then finish the remaining steps. In <answer>, write only the final expression using the original numbers; no '= 24'.\n"
                "Return exactly:\n"
                "<think>\n"
                "Step 1: ... = ...\n"
                "Step 2: ... = ...\n"
                "</think>\n"
                "<answer>\n"
                "expression only\n"
                "</answer>"
            ),
        },
    ]


def action_line(step_idx: int, expr: str, value: Fraction) -> str:
    return f"Step {step_idx}: {strip_outer_parens(expr)} = {fraction_to_text(value)}"


def solve_traces(numbers: tuple[int, ...], max_traces: int) -> list[list[dict[str, Any]]]:
    initial = [(Fraction(n, 1), str(n)) for n in numbers]
    traces: list[list[dict[str, Any]]] = []
    seen = set()

    def search(state: list[tuple[Fraction, str]], trace: list[dict[str, Any]]) -> None:
        if len(traces) >= max_traces:
            return
        if len(state) == 1:
            if state[0][0] == TARGET:
                key = state[0][1].replace(" ", "")
                if key not in seen:
                    seen.add(key)
                    traces.append(list(trace))
            return
        for i in range(len(state)):
            for j in range(i + 1, len(state)):
                rest = [state[k] for k in range(len(state)) if k not in (i, j)]
                a, a_expr = state[i]
                b, b_expr = state[j]
                candidates = _combine(a, a_expr, b, b_expr)
                candidates.sort(key=lambda item: (len(item[1]), item[1]))
                for value, expr in candidates:
                    next_state = rest + [(value, expr)]
                    if not count_successor_solutions([item[0] for item in next_state], cap=1):
                        continue
                    trace.append(
                        {
                            "state": list(state),
                            "next_state": list(next_state),
                            "expr": expr,
                            "value": value,
                        }
                    )
                    search(next_state, trace)
                    trace.pop()
                    if len(traces) >= max_traces:
                        return

    search(initial, [])
    return traces


def make_completion(trace_suffix: list[dict[str, Any]]) -> str:
    lines = [action_line(idx + 1, step["expr"], step["value"]) for idx, step in enumerate(trace_suffix)]
    final_expr = strip_outer_parens(trace_suffix[-1]["expr"])
    return (
        "<think>\n"
        + "\n".join(lines)
        + "\n</think>\n"
        + "<answer>\n"
        + final_expr
        + "\n</answer>"
    )


def make_row(
    idx: int,
    numbers: list[int],
    combo: tuple[int, ...],
    trace: list[dict[str, Any]],
    step_idx: int,
) -> dict[str, Any]:
    state = trace[step_idx]["state"]
    suffix = trace[step_idx:]
    completion = make_completion(suffix)
    prompt = build_branch_prompt(numbers, state)
    state_values = [fraction_to_text(item[0]) for item in state]
    state_exprs = [item[1] for item in state]
    return {
        "id": f"cb_grpo_{idx:05d}",
        "numbers": [int(x) for x in numbers],
        "target": 24,
        "sorted_key": list(combo),
        "branch_step": step_idx,
        "branch_state_values": state_values,
        "branch_state_exprs": state_exprs,
        "branch_successor_count": count_successor_solutions([item[0] for item in state], cap=64),
        "prompt": prompt,
        "completion": completion,
        "messages": [*prompt, {"role": "assistant", "content": completion}],
        "source": "counterfactual_branch_solver",
        "split": "train_cb_grpo",
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    combos = load_train_combos(args.train_file)
    rng.shuffle(combos)

    rows = []
    idx = 0
    solved = 0
    for combo in combos:
        traces = solve_traces(combo, args.max_traces_per_combo)
        if not traces:
            continue
        solved += 1
        for trace in traces:
            numbers = list(combo)
            rng.shuffle(numbers)
            for step_idx in range(len(trace)):
                rows.append(make_row(idx, numbers, combo, trace, step_idx))
                idx += 1
                if args.max_rows and len(rows) >= args.max_rows:
                    break
            if args.max_rows and len(rows) >= args.max_rows:
                break
        if args.max_rows and len(rows) >= args.max_rows:
            break

    out = Path(args.out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"loaded_unique_train_combos={len(combos)}")
    print(f"solved_unique_combos={solved}")
    print(f"rows={len(rows)}")
    print(f"out_file={out}")


if __name__ == "__main__":
    main()
