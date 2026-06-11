#!/usr/bin/env python
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grpo.reward_funcs import debug_reward_breakdown


CASES = [
    {
        "name": "only_24",
        "numbers": [1, 2, 3, 4],
        "completion": "<think>just answer</think><answer>24</answer>",
        "expected_correct": False,
    },
    {
        "name": "repeated_number",
        "numbers": [1, 2, 3, 4],
        "completion": "<think>repeat 4</think><answer>(4+4)*3</answer>",
        "expected_correct": False,
    },
    {
        "name": "two_digit_not_split",
        "numbers": [10, 10, 4, 1],
        "completion": "<think>use tens</think><answer>10 + 10 + 4 * 1</answer>",
        "expected_correct": True,
    },
    {
        "name": "wrong_duplicate_two_digit",
        "numbers": [1, 1, 2, 12],
        "completion": "<think>repeat 12</think><answer>(12+12)*1</answer>",
        "expected_correct": False,
    },
    {
        "name": "missing_answer_tag",
        "numbers": [1, 3, 4, 6],
        "completion": "6 / (1 - 3 / 4)",
        "expected_correct": False,
        "expected_format_reward": 0.0,
    },
    {
        "name": "illegal_sqrt",
        "numbers": [1, 3, 4, 6],
        "completion": "<think>bad op</think><answer>sqrt(576)</answer>",
        "expected_correct": False,
    },
    {
        "name": "illegal_power",
        "numbers": [1, 3, 4, 6],
        "completion": "<think>bad op</think><answer>6 ** 2 - 12</answer>",
        "expected_correct": False,
    },
    {
        "name": "division_by_zero",
        "numbers": [1, 3, 3, 4],
        "completion": "<think>bad</think><answer>4 / (3 - 3) + 1</answer>",
        "expected_correct": False,
        "expected_error_type": "division_by_zero",
    },
    {
        "name": "valid_solution",
        "numbers": [1, 3, 4, 6],
        "completion": "<think>6/(1-3/4)=24</think><answer>6 / (1 - 3 / 4)</answer>",
        "expected_correct": True,
    },
]


def main() -> int:
    failures = []
    rows = []
    for case in CASES:
        breakdown = debug_reward_breakdown(case["completion"], case["numbers"])
        is_correct = bool(breakdown["is_correct"])
        format_reward = float(breakdown["format_reward"])
        ok = is_correct == case["expected_correct"]
        if "expected_format_reward" in case:
            ok = ok and format_reward == float(case["expected_format_reward"])
        if "expected_error_type" in case:
            ok = ok and breakdown["error_type"] == case["expected_error_type"]
        row = {
            "name": case["name"],
            "numbers": case["numbers"],
            "is_correct": is_correct,
            "format_reward": format_reward,
            "error_type": breakdown["error_type"],
            "status": "pass" if ok else "fail",
        }
        rows.append(row)
        if not ok:
            failures.append(row)

    output = Path("results/grpo/reward_boundary_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"status": "pass" if not failures else "fail", "cases": rows}, indent=2), encoding="utf-8")

    for row in rows:
        print(f"[{row['status'].upper()}] {row['name']}: correct={row['is_correct']} error={row['error_type']}")
    print(f"[INFO] wrote {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
