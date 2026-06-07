from __future__ import annotations

import argparse

from src.utils.io import read_jsonl, write_jsonl
from src.verifier.reward import score_completion
from src.grpo.reward_funcs import debug_reward_breakdown
from src.utils.io import write_json


def evaluate_grpo_rows(
    rows: list[dict],
    output_path: str = "results/grpo/grpo_results.jsonl",
    metrics_path: str = "results/grpo/grpo_metrics.json",
    method: str = "grpo_basic",
    split: str = "test",
) -> dict:
    results = []
    for idx, row in enumerate(rows):
        completion = row.get("output") or row.get("completion") or row.get("prediction") or ""
        numbers = [int(x) for x in row["numbers"]]
        target = int(row.get("target", 24))
        breakdown = debug_reward_breakdown(completion, numbers, target)
        results.append(
            {
                "id": str(row.get("id") or f"{split}_{idx:05d}"),
                "method": method,
                "numbers": numbers,
                "prompt": row.get("prompt") or row.get("plain_prompt") or "",
                "output": completion,
                "answer": breakdown["answer"],
                "is_correct": bool(breakdown["is_correct"]),
                "valid_expr": bool(breakdown["valid_expr"]),
                "error_type": breakdown["error_type"],
                "split": split,
            }
        )
    total = len(results)
    correct = sum(1 for row in results if row["is_correct"])
    metrics = {"total": total, "correct": correct, "success_rate": correct / total if total else 0.0}
    write_jsonl(output_path, results)
    write_json(metrics_path, metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate completions with the 24-game verifier.")
    parser.add_argument("--input", default="results/baseline/cot.jsonl")
    parser.add_argument("--output", default="results/eval/scored.jsonl")
    args = parser.parse_args()

    rows = []
    for row in read_jsonl(args.input):
        completion = row.get("completion") or row.get("prediction") or ""
        rows.append({**row, **score_completion(completion, row["numbers"], row.get("target", 24))})
    write_jsonl(args.output, rows)
    print(f"evaluated {len(rows)} rows into {args.output}")


if __name__ == "__main__":
    main()
