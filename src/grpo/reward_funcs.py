from __future__ import annotations

from typing import Any

from src.verifier.parser import has_r1_format, tag_count_score
from src.verifier.reward import compute_reward, verify_24game_output


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    return [1.0 if has_r1_format(_completion_text(c)) else 0.0 for c in completions]


def tag_count_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    return [tag_count_score(_completion_text(c)) for c in completions]


def _targets_for(target: Any, count: int) -> list[int]:
    if target is None:
        return [24] * count
    if isinstance(target, list):
        return [int(value) for value in target]
    return [int(target)] * count


def _component_rewards(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any,
    component: str,
) -> list[float]:
    targets = _targets_for(target, len(numbers))
    rewards = []
    for completion, nums, tgt in zip(completions, numbers, targets):
        reward = compute_reward(nums, _completion_text(completion), int(tgt))
        rewards.append(float(reward[component]))
    return rewards


def answer_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    targets = _targets_for(target, len(numbers))
    rewards = []
    for completion, nums, tgt in zip(completions, numbers, targets):
        verification = verify_24game_output(nums, _completion_text(completion), int(tgt))
        rewards.append(1.0 if verification["is_correct"] else 0.0)
    return rewards


def extract_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "extract_reward")


def legal_char_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "legal_char_reward")


def number_usage_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "number_usage_reward")


def executable_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "executable_reward")


def exact_24_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "exact_24_reward")


def shaped_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "total_reward")
