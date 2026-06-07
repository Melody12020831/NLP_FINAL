from __future__ import annotations

import argparse

from src.utils.io import read_jsonl, write_json


def aggregate_file(path: str) -> dict[str, float | int]:
    rows = read_jsonl(path)
    total = len(rows)
    success = sum(1 for row in rows if row.get("success"))
    return {"total": total, "success": success, "success_rate": success / total if total else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate success rates.")
    parser.add_argument("--inputs", nargs="+", default=["results/baseline/cot.jsonl", "results/baseline/best_of_n.jsonl"])
    parser.add_argument("--output", default="results/eval/metrics.json")
    args = parser.parse_args()

    metrics = {path: aggregate_file(path) for path in args.inputs}
    write_json(args.output, metrics)
    print(f"wrote metrics to {args.output}")


if __name__ == "__main__":
    main()
