#!/usr/bin/env python
from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from trl import GRPOConfig, GRPOTrainer  # noqa: F401

    from src.grpo.reward_funcs import answer_reward_func, format_reward_func

    trl_version = importlib.metadata.version("trl")
    print(f"[PASS] Imported GRPOTrainer and GRPOConfig from TRL {trl_version}")
    print("[PASS] Imported project reward functions")

    invalid_completion = "<think>3 * 8 = 24</think><answer>3 * 8</answer>"
    invalid_reward = answer_reward_func([invalid_completion], numbers=[[3, 8, 1, 1]])[0]
    print(f"[INFO] Incomplete-number reward: {invalid_reward}")
    if invalid_reward != 0.0:
        print("[FAIL] Expected incomplete-number reward to be 0.0")
        return 1
    print("[PASS] Incomplete-number reward is 0.0")

    valid_completion = "<think>6/(1-3/4)=24</think><answer>6 / (1 - 3 / 4)</answer>"
    valid_reward = answer_reward_func([valid_completion], numbers=[[1, 3, 4, 6]])[0]
    print(f"[INFO] Valid 24-game reward: {valid_reward}")
    if valid_reward != 1.0:
        print("[FAIL] Expected valid 24-game reward to be 1.0")
        return 1
    print("[PASS] Valid 24-game reward is 1.0")

    format_reward = format_reward_func([valid_completion])[0]
    print(f"[INFO] R1 format reward for valid completion: {format_reward}")
    print("[PASS] Smoke test completed without constructing or training a model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
