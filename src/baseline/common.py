from __future__ import annotations

import argparse
import sys
from typing import Any, Callable

from src.utils.io import read_jsonl, write_jsonl
from src.utils.seed import set_seed
from src.verifier.reward import score_completion

FALLBACK_COMPLETION = (
    "<think>\n"
    "Try combining numbers step by step.\n"
    "</think>\n"
    "<answer>\n"
    "6/(1-3/4)\n"
    "</answer>"
)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register CLI arguments shared by all baseline scripts."""
    parser.add_argument("--input", required=True, help="Path to input JSONL file")
    parser.add_argument("--output", required=True, help="Path to output JSONL file")
    parser.add_argument(
        "--method",
        default=None,
        help="Method name for output records (auto-detected if omitted)",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Split name for output records (auto-detected from input filename if omitted)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of input samples to process",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate per completion",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="Number of completions to generate per problem",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--use-model",
        action="store_true",
        help="Use actual model inference (otherwise uses fallback completion)",
    )
    parser.add_argument(
        "--model-path",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Model name or path for HuggingFace",
    )


def build_result_record(
    row: dict[str, Any],
    completion: str,
    scored: dict[str, Any],
    method: str,
    split: str,
    generation_config: dict[str, Any],
) -> dict[str, Any]:
    """Build a single result record in the standard result JSONL format."""
    return {
        "id": row["id"],
        "method": method,
        "numbers": row["numbers"],
        "output": completion,
        "answer": scored.get("answer", ""),
        "is_correct": scored.get("is_correct", False),
        "valid_expr": scored.get("valid_expr", False),
        "error_type": scored.get("error_type"),
        "split": split,
        "generation_config": generation_config,
    }


def _detect_split(input_path: str) -> str:
    """Guess the split name from the input filename."""
    import os

    basename = os.path.splitext(os.path.basename(input_path))[0]
    for candidate in ["test_ood", "test_hard100", "test_unsolvable", "test_id", "valid", "train", "toy", "test"]:
        if candidate in basename:
            return candidate
    return basename


def _detect_method(script_name: str) -> str:
    """Guess the method name from the calling script's filename."""
    import os

    basename = os.path.splitext(os.path.basename(script_name))[0]
    if basename.startswith("run_"):
        basename = basename[4:]
    return basename


def _load_generator(args: argparse.Namespace):
    """Load QwenGenerator if --use-model is set, otherwise return None."""
    if not args.use_model:
        return None

    from src.models.qwen_infer import QwenGenerator

    print(f"Loading model: {args.model_path}")
    generator = QwenGenerator(
        model_name_or_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print("Model loaded.")
    return generator


def run_baseline(
    args: argparse.Namespace,
    build_prompt_fn: Callable[[dict[str, Any]], list[dict[str, str]]],
) -> None:
    """Orchestrate a baseline run: load, generate, score, write.

    Args:
        args: Parsed argparse namespace (must include common args).
        build_prompt_fn: Function that takes a data row and returns
            a list of chat messages for the model.
    """
    # -- resolve method and split --
    import sys as _sys

    method = args.method or _detect_method(_sys.argv[0])
    split = args.split or _detect_split(args.input)

    # -- set seed --
    set_seed(args.seed)

    # -- generation config record --
    generation_config = {
        "model_path": args.model_path if args.use_model else "fallback",
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "n": args.n,
        "seed": args.seed,
    }

    # -- load input --
    rows = read_jsonl(args.input)
    if not rows:
        print(f"No data found in {args.input}")
        write_jsonl(args.output, [])
        return

    if args.max_samples and args.max_samples < len(rows):
        rows = rows[: args.max_samples]

    print(f"Processing {len(rows)} samples from {args.input}")
    print(f"Method: {method}  Split: {split}  N: {args.n}  Seed: {args.seed}")
    print(f"Use model: {args.use_model}")

    # -- load model --
    generator = _load_generator(args)

    # -- main loop --
    outputs: list[dict[str, Any]] = []
    n_correct = 0

    for idx, row in enumerate(rows):
        numbers = row["numbers"]
        target = row.get("target", 24)

        # build prompt
        messages = build_prompt_fn(row)

        # generate
        if generator is not None:
            completions = generator.generate(messages, n=args.n)
        else:
            completions = [FALLBACK_COMPLETION] * args.n

        # score all completions
        scored_candidates = []
        for c in completions:
            s = score_completion(c, numbers, target)
            scored_candidates.append((c, s))

        # pick best: first correct by total_reward, else highest total_reward
        best_completion, best_scored = max(
            scored_candidates,
            key=lambda cs: (
                float(cs[1].get("total_reward", 0)),
                float(cs[1].get("format_reward", 0)),
            ),
        )

        if best_scored.get("is_correct", False):
            n_correct += 1

        record = build_result_record(
            row, best_completion, best_scored, method, split, generation_config
        )
        outputs.append(record)

        if (idx + 1) % 50 == 0 or idx == 0 or idx == len(rows) - 1:
            acc = n_correct / (idx + 1) * 100
            print(f"  [{idx + 1}/{len(rows)}] accuracy={acc:.1f}%")

    # -- write output --
    write_jsonl(args.output, outputs)
    final_acc = n_correct / len(outputs) * 100 if outputs else 0.0
    print(f"Done. {n_correct}/{len(outputs)} correct ({final_acc:.1f}%)")
    print(f"Output written to {args.output}")
