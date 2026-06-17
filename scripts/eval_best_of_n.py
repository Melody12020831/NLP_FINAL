from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.grpo.reward_funcs import debug_reward_breakdown
from src.prompts.r1_prompt import build_chat_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run verifier-guided Best-of-N evaluation.")
    parser.add_argument("--model", required=True, help="Base model path or HF id.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path.")
    parser.add_argument("--input", required=True, help="JSONL evaluation file.")
    parser.add_argument("--output-dir", required=True, help="Directory for JSONL, metrics, and curve files.")
    parser.add_argument("--method", required=True, help="Method name stored in outputs.")
    parser.add_argument("--split", required=True, help="Evaluation split name.")
    parser.add_argument("--n", nargs="+", type=int, default=[1, 4, 8, 16, 32], help="N values for pass@N.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=65)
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


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def completion_from_output(tokenizer: Any, output: Any, prompt_len: int) -> str:
    return tokenizer.decode(output[prompt_len:], skip_special_tokens=True)


def score_candidates(completions: list[str], numbers: list[int], target: int) -> list[dict[str, Any]]:
    candidates = []
    for idx, completion in enumerate(completions):
        score = debug_reward_breakdown(completion, numbers, target)
        candidates.append(
            {
                "candidate_index": idx,
                "completion": completion,
                "answer": score["answer"],
                "is_correct": bool(score["is_correct"]),
                "valid_expr": bool(score["valid_expr"]),
                "error_type": score["error_type"],
                "value": score["value"],
                "total_reward": float(score["total_reward"]),
                "format_reward": float(score["format_reward"]),
                "number_usage_reward": float(score["number_usage_reward"]),
                "executable_reward": float(score["executable_reward"]),
                "exact_24_reward": float(score["exact_24_reward"]),
            }
        )
    return candidates


def select_candidate(candidates: list[dict[str, Any]], n: int) -> dict[str, Any]:
    prefix = candidates[:n]
    for candidate in prefix:
        if candidate["is_correct"]:
            return candidate
    return max(prefix, key=lambda item: (float(item["total_reward"]), float(item["format_reward"])))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    errors = Counter(row.get("error_type") for row in rows)
    return {
        "total": total,
        "pass_at_n": sum(bool(row["is_correct"]) for row in rows) / total if total else 0.0,
        "valid_expr_rate": sum(bool(row["valid_expr"]) for row in rows) / total if total else 0.0,
        "format_rate": sum(float(row.get("format_reward", 0.0)) > 0 for row in rows) / total if total else 0.0,
        "mean_reward": sum(float(row.get("total_reward", 0.0)) for row in rows) / total if total else 0.0,
        "error_counts": dict(errors),
    }


def build_pass_rows(candidate_rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    rows = []
    for row in candidate_rows:
        selected = select_candidate(row["candidates"], n)
        any_correct = any(bool(candidate["is_correct"]) for candidate in row["candidates"][:n])
        rows.append(
            {
                **{key: value for key, value in row.items() if key != "candidates"},
                "n": n,
                "is_correct": any_correct,
                "selected_index": int(selected["candidate_index"]),
                "completion": selected["completion"],
                "answer": selected["answer"],
                "valid_expr": bool(selected["valid_expr"]),
                "error_type": None if any_correct else selected["error_type"],
                "value": selected["value"],
                "total_reward": float(selected["total_reward"]),
                "format_reward": float(selected["format_reward"]),
                "candidates": row["candidates"][:n],
            }
        )
    return rows


def load_model(model_path: str, adapter_path: str | None) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        # float16 may cause NaN on V100/older GPUs; use float32
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tokenizer, model


def main() -> None:
    args = parse_args()
    n_values = sorted(set(args.n))
    max_n = max(n_values)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    input_rows = read_jsonl(args.input)
    if args.max_samples is not None:
        input_rows = input_rows[: args.max_samples]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_model(args.model, args.adapter)

    generation_config = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_return_sequences": max_n,
        "seed": args.seed,
    }
    candidate_rows = []
    for idx, row in enumerate(input_rows):
        numbers = [int(x) for x in row["numbers"]]
        target = int(row.get("target", 24))
        messages = row.get("prompt") or build_chat_prompt(numbers, target)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else None,
                top_p=args.top_p if args.temperature > 0 else None,
                num_return_sequences=max_n,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        prompt_len = inputs.input_ids.shape[-1]
        completions = [completion_from_output(tokenizer, output, prompt_len) for output in outputs]
        candidate_rows.append(
            {
                "id": str(row.get("id") or f"{args.split}_{idx:05d}"),
                "split": args.split,
                "method": args.method,
                "model": args.model,
                "adapter": args.adapter or "",
                "numbers": numbers,
                "target": target,
                "prompt": messages,
                "generation_config": generation_config,
                "candidates": score_candidates(completions, numbers, target),
            }
        )
        if (idx + 1) % 25 == 0:
            print(f"[{args.method}] {args.split} generated {idx + 1}/{len(input_rows)}")

    candidate_path = output_dir / f"{args.split}_n{max_n}_candidates.jsonl"
    write_jsonl(candidate_path, candidate_rows)

    summary: dict[str, Any] = {
        "method": args.method,
        "split": args.split,
        "input": args.input,
        "model": args.model,
        "adapter": args.adapter or "",
        "max_n": max_n,
        "n_values": n_values,
        "generation_config": generation_config,
        "candidate_output": str(candidate_path),
        "metrics": {},
    }
    for n in n_values:
        pass_rows = build_pass_rows(candidate_rows, n)
        metrics = summarize(pass_rows)
        metrics.update(
            {
                "method": args.method,
                "split": args.split,
                "n": n,
                "input": args.input,
                "output": str(output_dir / f"{args.split}_pass{n}.jsonl"),
            }
        )
        write_jsonl(output_dir / f"{args.split}_pass{n}.jsonl", pass_rows)
        write_json(output_dir / f"{args.split}_pass{n}_metrics.json", metrics)
        summary["metrics"][str(n)] = metrics

    write_json(output_dir / f"{args.split}_summary.json", summary)
    with (output_dir / f"{args.split}_curve.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "method", "n", "pass_at_n", "valid_expr_rate", "format_rate", "mean_reward"])
        writer.writeheader()
        for n in n_values:
            item = summary["metrics"][str(n)]
            writer.writerow(
                {
                    "split": args.split,
                    "method": args.method,
                    "n": n,
                    "pass_at_n": item["pass_at_n"],
                    "valid_expr_rate": item["valid_expr_rate"],
                    "format_rate": item["format_rate"],
                    "mean_reward": item["mean_reward"],
                }
            )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
