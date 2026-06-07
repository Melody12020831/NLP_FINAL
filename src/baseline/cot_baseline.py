from __future__ import annotations

import argparse

from src.prompts.baseline_prompts import build_cot_prompt
from src.utils.io import read_jsonl, write_jsonl
from src.verifier.reward import score_completion


FALLBACK_COMPLETION = "<think>\nUse a known example pattern.\n</think>\n<answer>\n6 / (1 - 3 / 4)\n</answer>"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CoT baseline inference.")
    parser.add_argument("--input", default="data/processed/test.jsonl")
    parser.add_argument("--output", default="results/baseline/cot.jsonl")
    parser.add_argument("--use-model", action="store_true")
    args = parser.parse_args()

    generator = None
    if args.use_model:
        from src.models.qwen_infer import QwenGenerator

        generator = QwenGenerator()

    outputs = []
    for row in read_jsonl(args.input):
        messages = build_cot_prompt(row["numbers"], row.get("target", 24))
        completion = generator.generate(messages, n=1)[0] if generator else FALLBACK_COMPLETION
        scored = score_completion(completion, row["numbers"], row.get("target", 24))
        outputs.append({**row, "completion": completion, **scored})
    write_jsonl(args.output, outputs)
    print(f"wrote {len(outputs)} predictions to {args.output}")


if __name__ == "__main__":
    main()
