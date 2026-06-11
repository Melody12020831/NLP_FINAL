#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test the TRL GRPO training chain.")
    parser.add_argument("--config", default="configs/grpo_trl.yaml")
    parser.add_argument("--max_train_samples", type=int, default=8)
    parser.add_argument("--model_name_or_path", default="sshleifer/tiny-gpt2")
    parser.add_argument("--run_training_steps", type=int, default=0)
    return parser.parse_args()


def write_report(report: dict[str, Any]) -> None:
    path = ROOT / "results" / "grpo" / "smoke_test_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {"status": "running", "checks": []}

    try:
        from trl import GRPOConfig, GRPOTrainer

        trl_version = importlib.metadata.version("trl")
        report["trl_version"] = trl_version
        report["checks"].append({"name": "import_trl", "status": "pass"})
        print(f"[PASS] Imported GRPOTrainer and GRPOConfig from TRL {trl_version}")
    except Exception as exc:
        report["checks"].append({"name": "import_trl", "status": "fail", "error": str(exc)})
        report["status"] = "fail"
        write_report(report)
        print(f"[FAIL] Could not import TRL GRPO classes: {exc}")
        return 1

    from src.grpo.reward_funcs import basic_reward_func, shaped_reward_func
    from src.grpo.train_trl_grpo import load_jsonl_dataset
    from src.utils.io import read_yaml

    cfg = read_yaml(ROOT / args.config)
    report["checks"].append({"name": "read_config", "status": "pass", "config": args.config})
    print(f"[PASS] Read config: {args.config}")

    train_file = cfg.get("train_file") or cfg.get("train_dataset") or "data/processed/train.jsonl"
    dataset = load_jsonl_dataset(str(ROOT / train_file), "smoke", args.max_train_samples)
    report["checks"].append({"name": "read_train_jsonl", "status": "pass", "rows": len(dataset)})
    print(f"[PASS] Read train jsonl with {len(dataset)} rows")

    dummy_completions = [
        "<think>3 * 8 = 24</think><answer>3 * 8</answer>",
        "<think>6/(1-3/4)=24</think><answer>6 / (1 - 3 / 4)</answer>",
    ]
    dummy_numbers = [[3, 8, 1, 1], [1, 3, 4, 6]]
    basic_rewards = basic_reward_func(dummy_completions, numbers=dummy_numbers)
    shaped_rewards = shaped_reward_func(dummy_completions, numbers=dummy_numbers)
    if len(basic_rewards) != 2 or len(shaped_rewards) != 2:
        report["checks"].append({"name": "reward_batch", "status": "fail"})
        report["status"] = "fail"
        write_report(report)
        print("[FAIL] Reward functions did not return one float per completion")
        return 1
    if basic_rewards[0] >= basic_rewards[1]:
        report["checks"].append({"name": "reward_expected_order", "status": "fail", "basic_rewards": basic_rewards})
        report["status"] = "fail"
        write_report(report)
        print(f"[FAIL] Expected valid completion reward to exceed incomplete-number reward: {basic_rewards}")
        return 1
    report["checks"].append(
        {
            "name": "reward_batch",
            "status": "pass",
            "basic_rewards": basic_rewards,
            "shaped_rewards": shaped_rewards,
        }
    )
    print(f"[PASS] Reward functions returned list[float]: basic={basic_rewards}, shaped={shaped_rewards}")

    with tempfile.TemporaryDirectory(prefix="grpo_smoke_") as tmp:
        training_args = GRPOConfig(
            output_dir=tmp,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            num_generations=2,
            max_completion_length=16,
            max_steps=max(0, int(args.run_training_steps)),
            learning_rate=1e-6,
            logging_steps=1,
            save_steps=10,
            report_to="none",
        )
        trainer = GRPOTrainer(
            model=args.model_name_or_path,
            reward_funcs=[basic_reward_func],
            args=training_args,
            train_dataset=dataset,
            eval_dataset=dataset,
        )
        report["checks"].append(
            {
                "name": "grpo_trainer_init",
                "status": "pass",
                "model_name_or_path": args.model_name_or_path,
            }
        )
        print(f"[PASS] GRPOTrainer initialized with {args.model_name_or_path}")

        if args.run_training_steps > 0:
            trainer.train()
            report["checks"].append({"name": "trainer_train_steps", "status": "pass", "steps": args.run_training_steps})
            print(f"[PASS] Ran {args.run_training_steps} training step(s)")
        else:
            print("[INFO] Skipped trainer.train(); pass --run_training_steps 1 to run one step")

    report["status"] = "pass"
    write_report(report)
    print("[PASS] Wrote results/grpo/smoke_test_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
