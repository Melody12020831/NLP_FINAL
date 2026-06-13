from __future__ import annotations

import argparse
import inspect
import warnings
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.utils.io import read_yaml, write_json
from src.utils.seed import set_seed


RESULTS_DIR = Path("results/sft")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT warmup on oracle 24-game solutions with TRL SFTTrainer.")
    parser.add_argument("--config", default="configs/sft_oracle.yaml")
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
    return merged


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    resolved = dict(cfg)
    for key in ["train_file", "eval_file", "output_dir", "max_train_samples", "run_name"]:
        value = getattr(args, key)
        if value is not None:
            resolved[key] = value
    return resolved


def filter_sft_config_kwargs(training_cfg: dict[str, Any]) -> dict[str, Any]:
    supported = set(inspect.signature(SFTConfig).parameters)
    filtered = {}
    for key, value in training_cfg.items():
        if key in supported:
            filtered[key] = value
        else:
            warnings.warn(
                f"Ignoring unsupported SFTConfig parameter for installed TRL version: {key}",
                stacklevel=2,
            )
    return filtered


def build_peft_config(cfg: dict[str, Any]):
    if cfg.get("adapter_name_or_path") or cfg.get("peft_model_path"):
        return None
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise RuntimeError("SFT warmup requires PEFT. Install it with `pip install peft`.") from exc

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
        raise RuntimeError("Continuing SFT from an adapter requires torch, transformers, and peft.") from exc

    dtype = torch.float32
    if bool(cfg.get("bf16", False)):
        dtype = torch.bfloat16
    elif bool(cfg.get("fp16", False)):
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


def build_training_args(cfg: dict[str, Any]) -> SFTConfig:
    sft_keys = [
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "max_steps",
        "learning_rate",
        "warmup_steps",
        "lr_scheduler_type",
        "logging_steps",
        "save_steps",
        "save_total_limit",
        "eval_steps",
        "eval_strategy",
        "report_to",
        "bf16",
        "fp16",
        "gradient_checkpointing",
        "run_name",
        "seed",
        "max_length",
        "packing",
        "completion_only_loss",
        "assistant_only_loss",
        "dataset_text_field",
        "dataset_num_proc",
        "model_init_kwargs",
    ]
    training_cfg = {key: cfg[key] for key in sft_keys if key in cfg and cfg[key] is not None}
    if not bool(cfg.get("assistant_only_loss", False)):
        training_cfg.setdefault("dataset_text_field", "text")
    training_cfg = filter_sft_config_kwargs(training_cfg)
    return SFTConfig(output_dir=cfg["output_dir"], **training_cfg)


def load_sft_dataset(path: str, tokenizer: Any, max_samples: int | None = None, assistant_only_loss: bool = False):
    dataset = load_dataset("json", data_files=path, split="train")
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    if assistant_only_loss:
        keep_columns = ["messages"]
        remove_columns = [name for name in dataset.column_names if name not in keep_columns]
        return dataset.remove_columns(remove_columns)

    def _format(row: dict[str, Any]) -> dict[str, str]:
        messages = row.get("messages")
        if messages:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            prompt = row.get("prompt") or []
            completion = row.get("completion") or ""
            text = tokenizer.apply_chat_template(
                [*prompt, {"role": "assistant", "content": completion}],
                tokenize=False,
                add_generation_prompt=False,
            )
        return {"text": text}

    return dataset.map(_format, remove_columns=dataset.column_names)


def save_run_config(cfg: dict[str, Any], path: str | Path = RESULTS_DIR / "run_config.json") -> None:
    serializable = {key: value for key, value in cfg.items() if not callable(value)}
    write_json(path, serializable)


def main() -> None:
    args = parse_args()
    cfg = apply_cli_overrides(flatten_config(read_yaml(args.config)), args)
    cfg.setdefault("model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
    cfg.setdefault("train_file", "data/processed/train_sft_oracle_24game.jsonl")
    cfg.setdefault("output_dir", "checkpoints/sft_oracle_24game")
    cfg.setdefault("seed", 52)
    cfg.setdefault("report_to", "none")

    set_seed(int(cfg["seed"]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = load_sft_dataset(
        cfg["train_file"],
        tokenizer,
        cfg.get("max_train_samples"),
        bool(cfg.get("assistant_only_loss", False)),
    )
    eval_dataset = None
    if cfg.get("eval_file"):
        eval_dataset = load_sft_dataset(
            cfg["eval_file"],
            tokenizer,
            cfg.get("max_eval_samples"),
            bool(cfg.get("assistant_only_loss", False)),
        )

    training_args = build_training_args(cfg)
    trainer = SFTTrainer(
        model=build_model(cfg),
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=build_peft_config(cfg),
    )
    train_result = trainer.train()
    trainer.save_model(cfg["output_dir"])
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()


if __name__ == "__main__":
    main()
