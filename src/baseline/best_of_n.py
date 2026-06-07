from __future__ import annotations

import argparse

from src.prompts.baseline_prompts import build_best_of_n_prompt
from src.utils.io import read_jsonl, write_jsonl
from src.verifier.reward import score_completion


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Best-of-N baseline inference.")
    parser.add_argument("--input", default="data/processed/test.jsonl")
    parser.add_argument("--output", default="results/baseline/best_of_n.jsonl")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--use-model", action="store_true")
    args = parser.parse_args()

    if not args.use_model:
        from src.baseline.cot_baseline import FALLBACK_COMPLETION

    generator = None
    if args.use_model:
        from src.models.qwen_infer import QwenGenerator

        generator = QwenGenerator()

    outputs = []
    for row in read_jsonl(args.input):
        messages = build_best_of_n_prompt(row["numbers"], row.get("target", 24))
        completions = generator.generate(messages, n=args.n) if generator else [FALLBACK_COMPLETION] * args.n
        scored = [score_completion(c, row["numbers"], row.get("target", 24)) | {"completion": c} for c in completions]
        best = max(scored, key=lambda x: (float(x["answer_reward"]), float(x["format_reward"])))
        outputs.append({**row, **best, "num_candidates": args.n})
    write_jsonl(args.output, outputs)
    print(f"wrote {len(outputs)} best-of-{args.n} predictions to {args.output}")


if __name__ == "__main__":
    main()
