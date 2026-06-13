from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze failed rows from verifier-guided Best-of-N outputs.")
    parser.add_argument("--input", required=True, help="Best-of-N JSONL, usually *_pass32.jsonl.")
    parser.add_argument("--output", required=True, help="Markdown failure report path.")
    parser.add_argument("--failed-jsonl", default=None, help="Optional JSONL with failed examples.")
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sorted_key(numbers: list[int]) -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in numbers))


def value_bucket(value: Any) -> str:
    if value is None:
        return "none"
    try:
        rounded = round(float(value), 4)
    except (TypeError, ValueError):
        return "non_numeric"
    if rounded.is_integer():
        return str(int(rounded))
    return str(rounded)


def candidate_stats(row: dict[str, Any]) -> dict[str, Any]:
    candidates = row.get("candidates") or []
    correct = [cand for cand in candidates if cand.get("is_correct")]
    valid = [cand for cand in candidates if cand.get("valid_expr")]
    values = Counter(value_bucket(cand.get("value")) for cand in valid)
    errors = Counter(cand.get("error_type") for cand in candidates)
    return {
        "num_candidates": len(candidates),
        "num_correct_candidates": len(correct),
        "num_valid_candidates": len(valid),
        "top_values": values.most_common(5),
        "candidate_error_counts": dict(errors),
    }


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    failures = [row for row in rows if not bool(row.get("is_correct"))]
    for row in failures:
        row["failure_stats"] = candidate_stats(row)

    total = len(rows)
    error_counts = Counter(row.get("error_type") for row in failures)
    combo_counts = Counter(sorted_key(row["numbers"]) for row in failures)
    selected_values = Counter(value_bucket(row.get("value")) for row in failures)
    valid_counts = [int(row["failure_stats"]["num_valid_candidates"]) for row in failures]

    hard_patterns = defaultdict(int)
    for row in failures:
        nums = sorted_key(row["numbers"])
        if max(nums) >= 10:
            hard_patterns["contains_two_digit"] += 1
        if len(set(nums)) < 4:
            hard_patterns["repeated_numbers"] += 1
        if any(cand.get("error_type") == "arithmetic_error" for cand in row.get("candidates", [])):
            hard_patterns["valid_but_wrong_candidates"] += 1
        if any("/" in str(cand.get("answer") or "") for cand in row.get("candidates", [])):
            hard_patterns["division_attempted"] += 1

    lines = [
        "# Best-of-N Failure Report",
        "",
        f"- Input: `{args.input}`",
        f"- Total rows: {total}",
        f"- Failed rows: {len(failures)}",
        f"- Failure rate: {len(failures) / total:.2%}" if total else "- Failure rate: n/a",
        f"- Avg valid candidates among failures: {mean(valid_counts):.2f}" if valid_counts else "- Avg valid candidates among failures: n/a",
        "",
        "## Selected Error Types",
        "",
    ]
    for key, count in error_counts.most_common(args.top_k):
        lines.append(f"- `{key}`: {count}")

    lines.extend(["", "## Selected Wrong Values", ""])
    for key, count in selected_values.most_common(args.top_k):
        lines.append(f"- `{key}`: {count}")

    lines.extend(["", "## Frequent Failed Number Sets", ""])
    for key, count in combo_counts.most_common(args.top_k):
        lines.append(f"- `{list(key)}`: {count}")

    lines.extend(["", "## Pattern Counts", ""])
    for key, count in sorted(hard_patterns.items()):
        lines.append(f"- `{key}`: {count}")

    lines.extend(["", "## Example Failures", ""])
    for row in failures[: args.top_k]:
        lines.extend(
            [
                f"### {row.get('id')}",
                "",
                f"- numbers: `{row.get('numbers')}`",
                f"- selected answer: `{row.get('answer')}`",
                f"- selected value: `{row.get('value')}`",
                f"- error: `{row.get('error_type')}`",
                f"- valid candidates: `{row['failure_stats']['num_valid_candidates']}/{row['failure_stats']['num_candidates']}`",
                f"- top candidate values: `{row['failure_stats']['top_values']}`",
                "",
            ]
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.failed_jsonl:
        write_jsonl(args.failed_jsonl, failures)
    print(f"wrote report to {output}")
    if args.failed_jsonl:
        print(f"wrote failed rows to {args.failed_jsonl}")


if __name__ == "__main__":
    main()
