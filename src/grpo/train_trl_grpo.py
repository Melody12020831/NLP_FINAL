from __future__ import annotations

import argparse
import inspect
import warnings

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from src.grpo.callbacks import build_callbacks
from src.grpo.reward_funcs import answer_reward_func, format_reward_func, tag_count_reward_func
from src.utils.io import read_yaml
from src.utils.seed import set_seed


def filter_grpo_config_kwargs(training_cfg: dict) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen on 24 game with TRL GRPOTrainer.")
    parser.add_argument("--config", default="configs/grpo_trl.yaml")
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    set_seed(int(cfg.get("seed", 42)))

    train_dataset = load_dataset("json", data_files=cfg["train_dataset"], split="train")
    eval_dataset = load_dataset("json", data_files=cfg["eval_dataset"], split="train")

    training_cfg = dict(cfg.get("training", {}))
    reward_weights = cfg.get("reward_weights")
    if reward_weights:
        training_cfg["reward_weights"] = [
            reward_weights["format"],
            reward_weights["tag_count"],
            reward_weights["answer"],
        ]
    training_cfg = filter_grpo_config_kwargs(training_cfg)
    training_args = GRPOConfig(output_dir=cfg["output_dir"], **training_cfg)

    trainer = GRPOTrainer(
        model=cfg["model_name_or_path"],
        reward_funcs=[format_reward_func, tag_count_reward_func, answer_reward_func],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=build_callbacks(),
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    main()
