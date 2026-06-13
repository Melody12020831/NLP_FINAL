from __future__ import annotations

import argparse
import inspect
import json
import warnings
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from trl import GRPOConfig, GRPOTrainer

from src.grpo.callbacks import build_callbacks
from src.grpo.reward_funcs import debug_reward_breakdown, get_reward_funcs
from src.prompts.r1_prompt import build_chat_prompt
from src.utils.io import read_jsonl, read_yaml, write_json, write_jsonl
from src.utils.seed import set_seed

RESULTS_DIR = Path("results/grpo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen on 24 Game with TRL GRPOTrainer.")
    parser.add_argument("--config", default="configs/grpo_trl.yaml")
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--eval_file", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--run_name", default=None)
    return parser.parse_args()


def flatten_config(cfg: dict[str, Any]) -> dict[str, Any]:
    merged = dict(cfg)
    training = merged.pop("training", {}) or {}
    for key, value in training.items():
        merged.setdefault(key, value)
    if "train_dataset" in merged and "train_file" not in merged:
        merged["train_file"] = merged["train_dataset"]
    if "eval_dataset" in merged and "eval_file" not in merged:
        merged["eval_file"] = merged["eval_dataset"]
    return merged


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    resolved = dict(cfg)
    for key in ["train_file", "eval_file", "output_dir", "max_train_samples", "run_name"]:
        value = getattr(args, key)
        if value is not None:
            resolved[key] = value
    return resolved


def filter_grpo_config_kwargs(training_cfg: dict[str, Any]) -> dict[str, Any]:
    supported = set(inspect.signature(GRPOConfig).parameters)
    filtered = {}
    for key, value in training_cfg.items():
        if key in supported:
            filtered[key] = value
        else:
            warnings.warn(
                f"Ignoring unsupported GRPOConfig parameter for installed TRL version: {key}",
                stacklevel=2,
            )
    return filtered


def normalize_prompt(prompt: Any, numbers: list[int], target: int) -> Any:
    if prompt:
        return prompt
    return build_chat_prompt(numbers, target)


def normalize_dataset(dataset: Dataset, split_name: str, max_samples: int | None = None) -> Dataset:
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    def _normalize(row: dict[str, Any], idx: int) -> dict[str, Any]:
        raw_numbers = row.get("numbers") or row.get("nums") or row.get("input_numbers")
        if raw_numbers is None:
            raise ValueError(f"Sample {idx} in {split_name} has no numbers field")
        numbers = [int(x) for x in raw_numbers]
        target = int(row.get("target", 24))
        return {
            "id": str(row.get("id") or f"{split_name}_{idx:05d}"),
            "numbers": numbers,
            "target": target,
            "prompt": normalize_prompt(row.get("prompt") or row.get("plain_prompt") or row.get("input"), numbers, target),
            "branch_step": row.get("branch_step"),
            "branch_state_values": row.get("branch_state_values"),
            "branch_state_exprs": row.get("branch_state_exprs"),
            "branch_successor_count": row.get("branch_successor_count"),
        }

    return dataset.map(_normalize, with_indices=True, remove_columns=dataset.column_names)


def load_jsonl_dataset(path: str, split_name: str, max_samples: int | None = None) -> Dataset:
    dataset = load_dataset("json", data_files=path, split="train")
    return normalize_dataset(dataset, split_name, max_samples)


def build_peft_config(cfg: dict[str, Any]):
    if cfg.get("adapter_name_or_path") or cfg.get("peft_model_path"):
        return None
    if not bool(cfg.get("use_lora", False)):
        return None
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise RuntimeError(
            "use_lora=true requires PEFT. Install it with `pip install peft` or set use_lora=false."
        ) from exc

    target_modules = cfg.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]
    return LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )


def build_model(cfg: dict[str, Any]):
    adapter_path = cfg.get("adapter_name_or_path") or cfg.get("peft_model_path")
    if not adapter_path:
        return cfg["model_name_or_path"]

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Continuing from a LoRA adapter requires torch, transformers, and peft."
        ) from exc

    dtype = torch.float32
    if bool(cfg.get("bf16", False)) and torch.cuda.is_available():
        dtype = torch.bfloat16
    elif bool(cfg.get("fp16", False)) and torch.cuda.is_available():
        dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name_or_path"],
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if bool(cfg.get("gradient_checkpointing", False)) and hasattr(model, "config"):
        model.config.use_cache = False
    return PeftModel.from_pretrained(model, adapter_path, is_trainable=True)


def build_training_args(cfg: dict[str, Any]) -> GRPOConfig:
    grpo_keys = [
        "num_generations",
        "max_prompt_length",
        "max_completion_length",
        "learning_rate",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "beta",
        "temperature",
        "top_p",
        "save_steps",
        "logging_steps",
        "num_train_epochs",
        "max_steps",
        "eval_steps",
        "report_to",
        "bf16",
        "fp16",
        "gradient_checkpointing",
        "run_name",
        "seed",
    ]
    training_cfg = {key: cfg[key] for key in grpo_keys if key in cfg and cfg[key] is not None}
    training_cfg = filter_grpo_config_kwargs(training_cfg)
    return GRPOConfig(output_dir=cfg["output_dir"], **training_cfg)


def save_run_config(cfg: dict[str, Any], path: str | Path = RESULTS_DIR / "run_config.json") -> None:
    serializable = {key: value for key, value in cfg.items() if not callable(value)}
    write_json(path, serializable)


def save_training_metrics(trainer: GRPOTrainer, train_metrics: dict[str, Any] | None = None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history = trainer.state.log_history if trainer.state else []
    write_jsonl(RESULTS_DIR / "training_metrics.jsonl", history)
    payload = {"train_metrics": train_metrics or {}, "log_history": history}
    write_json(RESULTS_DIR / "training_metrics.json", payload)


def evaluate_checkpoint(
    model_name_or_path: str,
    eval_file: str,
    output_path: str | Path = RESULTS_DIR / "grpo_results.jsonl",
    metrics_path: str | Path = RESULTS_DIR / "grpo_metrics.json",
    max_eval_samples: int | None = None,
    method: str = "grpo_basic",
) -> dict[str, Any]:
    from src.models.qwen_infer import QwenGenerator

    rows = read_jsonl(eval_file)
    if max_eval_samples is not None:
        rows = rows[:max_eval_samples]
    generator = QwenGenerator(model_name_or_path=model_name_or_path)
    results = []
    for idx, row in enumerate(rows):
        numbers = [int(x) for x in row["numbers"]]
        target = int(row.get("target", 24))
        prompt = row.get("prompt") or build_chat_prompt(numbers, target)
        output = generator.generate(prompt, n=1)[0]
        breakdown = debug_reward_breakdown(output, numbers, target)
        results.append(
            {
                "id": str(row.get("id") or f"test_{idx:05d}"),
                "method": method,
                "numbers": numbers,
                "prompt": prompt,
                "output": output,
                "answer": breakdown["answer"],
                "is_correct": bool(breakdown["is_correct"]),
                "valid_expr": bool(breakdown["valid_expr"]),
                "error_type": breakdown["error_type"],
                "split": "test",
            }
        )
    total = len(results)
    correct = sum(1 for row in results if row["is_correct"])
    metrics = {"total": total, "correct": correct, "success_rate": correct / total if total else 0.0}
    write_jsonl(output_path, results)
    write_json(metrics_path, metrics)
    return metrics


def main() -> None:
    args = parse_args()
    cfg = apply_cli_overrides(flatten_config(read_yaml(args.config)), args)
    cfg.setdefault("model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
    cfg.setdefault("train_file", "data/processed/train.jsonl")
    cfg.setdefault("eval_file", "data/processed/test.jsonl")
    cfg.setdefault("output_dir", "checkpoints/grpo_24game")
    cfg.setdefault("reward_version", "basic")
    cfg.setdefault("seed", 42)
    cfg.setdefault("report_to", "none")

    set_seed(int(cfg["seed"]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg)

    train_dataset = load_jsonl_dataset(cfg["train_file"], "train", cfg.get("max_train_samples"))
    eval_dataset = load_jsonl_dataset(cfg["eval_file"], "test", cfg.get("max_eval_samples"))
    reward_funcs = get_reward_funcs(str(cfg.get("reward_version", "basic")))
    training_args = build_training_args(cfg)
    model = build_model(cfg)
    peft_config = build_peft_config(cfg)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=build_callbacks(RESULTS_DIR / "training_metrics.jsonl"),
        peft_config=peft_config,
    )

    train_result = trainer.train()
    trainer.save_model(cfg["output_dir"])
    save_training_metrics(trainer, getattr(train_result, "metrics", None))

    if bool(cfg.get("run_eval_after_train", False)):
        evaluate_checkpoint(
            model_name_or_path=cfg["output_dir"],
            eval_file=cfg["eval_file"],
            max_eval_samples=cfg.get("max_eval_samples"),
            method=f"grpo_{cfg.get('reward_version', 'basic')}",
        )


if __name__ == "__main__":
    main()
