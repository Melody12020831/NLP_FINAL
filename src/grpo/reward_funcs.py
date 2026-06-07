from __future__ import annotations

from typing import Any

from src.verifier.check_24 import check_24_solution
from src.verifier.parser import extract_answer, has_r1_format, tag_count_score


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


def answer_reward_func(completions: list[Any], numbers: list[list[int]], target: list[int] | None = None, **kwargs: Any) -> list[float]:
    targets = target or [24] * len(numbers)
    rewards = []
    for completion, nums, tgt in zip(completions, numbers, targets):
        answer = extract_answer(_completion_text(completion))
        rewards.append(1.0 if check_24_solution(answer, nums, int(tgt)) else 0.0)
    return rewards
