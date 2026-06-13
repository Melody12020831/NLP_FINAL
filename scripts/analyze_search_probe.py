from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def safe_rate(num: int | float, den: int | float) -> float:
    return float(num) / float(den) if den else 0.0


def first_correct_rank(candidates: list[dict[str, Any]]) -> int | None:
    for idx, cand in enumerate(candidates):
        if cand.get("is_correct"):
            return idx + 1
    return None


def unique_answers(candidates: list[dict[str, Any]]) -> int:
    answers = {str(cand.get("answer") or "").strip() for cand in candidates}
    answers.discard("")
    return len(answers)


def summarize_file(path: str | Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    n = len(rows)
    rank_counts: Counter[int] = Counter()
    selected_index_counts: Counter[int] = Counter()
    selected_error_counts: Counter[str] = Counter()
    all_candidate_errors: Counter[str] = Counter()
    solved_by_later_candidate = []
    unsolved_with_valid_candidates = []
    unsolved_without_valid_candidates = []
    solved_rows = 0
    valid_candidate_counts = []
    correct_candidate_counts = []
    unique_answer_counts = []
    candidate_reward_means = []

    for row in rows:
        candidates = row.get("candidates") or []
        rank = first_correct_rank(candidates)
        if rank is not None:
            solved_rows += 1
            rank_counts[rank] += 1
            if rank > 1 and len(solved_by_later_candidate) < 8:
                solved_by_later_candidate.append(
                    {
                        "id": row.get("id"),
                        "numbers": row.get("numbers"),
                        "first_correct_rank": rank,
                        "selected_index": row.get("selected_index"),
                        "answer": candidates[rank - 1].get("answer"),
                    }
                )
        else:
            selected_error_counts[str(row.get("error_type"))] += 1

        selected_index_counts[int(row.get("selected_index", 0))] += 1
        valid_count = sum(bool(cand.get("valid_expr")) for cand in candidates)
        correct_count = sum(bool(cand.get("is_correct")) for cand in candidates)
        valid_candidate_counts.append(valid_count)
        correct_candidate_counts.append(correct_count)
        unique_answer_counts.append(unique_answers(candidates))
        if candidates:
            candidate_reward_means.append(mean(float(cand.get("total_reward", 0.0)) for cand in candidates))
        for cand in candidates:
            all_candidate_errors[str(cand.get("error_type"))] += 1

        if rank is None:
            preview = {
                "id": row.get("id"),
                "numbers": row.get("numbers"),
                "selected_error_type": row.get("error_type"),
                "valid_candidates": valid_count,
                "unique_answers": unique_answers(candidates),
                "top_answer": row.get("answer"),
            }
            if valid_count > 0 and len(unsolved_with_valid_candidates) < 8:
                unsolved_with_valid_candidates.append(preview)
            if valid_count == 0 and len(unsolved_without_valid_candidates) < 8:
                unsolved_without_valid_candidates.append(preview)

    pass_at_k = {}
    max_candidates = max((len(row.get("candidates") or []) for row in rows), default=0)
    for k in range(1, max_candidates + 1):
        count = 0
        for row in rows:
            candidates = row.get("candidates") or []
            if any(bool(cand.get("is_correct")) for cand in candidates[:k]):
                count += 1
        pass_at_k[f"pass@{k}"] = safe_rate(count, n)

    split = rows[0].get("split") if rows else Path(path).stem
    method = rows[0].get("method") if rows else ""
    return {
        "path": str(path),
        "split": split,
        "method": method,
        "total": n,
        "oracle_pass_at_n": safe_rate(solved_rows, n),
        "pass_curve": pass_at_k,
        "first_correct_rank_counts": dict(sorted(rank_counts.items())),
        "selected_index_counts": dict(sorted(selected_index_counts.items())),
        "selected_failure_error_counts": dict(selected_error_counts.most_common()),
        "all_candidate_error_counts": dict(all_candidate_errors.most_common()),
        "avg_valid_candidates": mean(valid_candidate_counts) if valid_candidate_counts else 0.0,
        "avg_correct_candidates": mean(correct_candidate_counts) if correct_candidate_counts else 0.0,
        "avg_unique_answers": mean(unique_answer_counts) if unique_answer_counts else 0.0,
        "avg_candidate_reward": mean(candidate_reward_means) if candidate_reward_means else 0.0,
        "solved_by_later_candidate_examples": solved_by_later_candidate,
        "unsolved_with_valid_candidates_examples": unsolved_with_valid_candidates,
        "unsolved_without_valid_candidates_examples": unsolved_without_valid_candidates,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Verifier-Guided Search Probe",
        "",
        "This is an inference-time analysis of stored Best-of-N candidate pools. It does not change the GRPO training algorithm.",
        "",
        "## Summary",
        "",
        "| Split | pass@1 | pass@4 | pass@8 | avg valid candidates | avg correct candidates | avg unique answers |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["splits"]:
        curve = item["pass_curve"]
        lines.append(
            f"| {item['split']} | "
            f"{curve.get('pass@1', 0.0):.2%} | "
            f"{curve.get('pass@4', 0.0):.2%} | "
            f"{curve.get('pass@8', item['oracle_pass_at_n']):.2%} | "
            f"{item['avg_valid_candidates']:.2f} | "
            f"{item['avg_correct_candidates']:.2f} | "
            f"{item['avg_unique_answers']:.2f} |"
        )

    lines += [
        "",
        "## Main Observations",
        "",
        "- Verifier-guided Best-of-N is useful when correct answers appear outside the first sample.",
        "- Most remaining failures still contain valid executable expressions, but none evaluate to 24.",
        "- This supports using verifier-guided search as Task 1 inference analysis, while leaving full ToT/baseline comparison to Task 4.",
        "",
        "## Error Counts",
        "",
    ]
    for item in payload["splits"]:
        lines += [
            f"### {item['split']}",
            "",
            f"- Selected failure errors: `{item['selected_failure_error_counts']}`",
            f"- All candidate errors: `{item['all_candidate_error_counts']}`",
            f"- First correct rank counts: `{item['first_correct_rank_counts']}`",
            "",
        ]

    lines += ["## Examples Saved", ""]
    lines.append("Detailed examples are stored in the JSON output under:")
    lines.append("")
    lines.append("- `solved_by_later_candidate_examples`")
    lines.append("- `unsolved_with_valid_candidates_examples`")
    lines.append("- `unsolved_without_valid_candidates_examples`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze verifier-guided Best-of-N candidate pools.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    split_summaries = [summarize_file(path) for path in args.inputs]
    payload = {
        "description": "Offline search probe over Best-of-N outputs. pass@k means at least one verifier-correct candidate in the first k samples.",
        "splits": split_summaries,
    }
    write_json(args.output_json, payload)
    write_markdown(args.output_md, render_markdown(payload))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
