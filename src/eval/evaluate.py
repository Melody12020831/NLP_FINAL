from __future__ import annotations

import argparse

from src.utils.io import read_jsonl, write_jsonl
from src.verifier.reward import score_completion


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
