from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.verifier.check_24 import ExpressionError, evaluate_expression
from src.verifier.parser import extract_answer, has_r1_format, tag_count_score

LEGAL_EXPR_RE = re.compile(r"^[\d\s+\-*/().]+$")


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


def _targets(target: list[int] | int | None, n: int) -> list[int]:
    if isinstance(target, list):
        return [int(x) for x in target]
    if target is not None:
        return [int(target)] * n
    return [24] * n


def _numbers(numbers: Any, n: int) -> list[list[int]]:
    if numbers is None:
        return [[] for _ in range(n)]
    return [[int(x) for x in row] for row in numbers]


def debug_reward_breakdown(completion: Any, numbers: list[int], target: int = 24) -> dict[str, Any]:
    text = _completion_text(completion)
    answer = extract_answer(text)
    breakdown: dict[str, Any] = {
        "answer": answer,
        "format_reward": 1.0 if has_r1_format(text) else 0.0,
        "tag_count_reward": tag_count_score(text),
        "extract_reward": 1.0 if answer else 0.0,
        "legal_char_reward": 1.0 if answer and LEGAL_EXPR_RE.fullmatch(answer) else 0.0,
        "number_usage_reward": 0.0,
        "executable_reward": 0.0,
        "exact_24_reward": 0.0,
        "length_penalty": 0.0,
        "invalid_penalty": 0.0,
        "valid_expr": False,
        "is_correct": False,
        "error_type": None,
    }

    if not answer:
        breakdown["error_type"] = "empty_answer"
        breakdown["invalid_penalty"] = -0.2
        return breakdown
    if not breakdown["legal_char_reward"]:
        breakdown["error_type"] = "illegal_characters"
        breakdown["invalid_penalty"] = -0.2
        return breakdown

    try:
        value, used_numbers = evaluate_expression(answer)
        breakdown["executable_reward"] = 1.0
        breakdown["valid_expr"] = True
    except ExpressionError as exc:
        breakdown["error_type"] = type(exc).__name__
        breakdown["invalid_penalty"] = -0.2
        return breakdown

    number_ok = Counter(used_numbers) == Counter(numbers)
    breakdown["number_usage_reward"] = 1.0 if number_ok else 0.0
    exact_ok = number_ok and abs(float(value) - float(target)) <= 1e-6
    breakdown["exact_24_reward"] = 1.0 if exact_ok else 0.0
    breakdown["is_correct"] = exact_ok
    if not number_ok:
        breakdown["error_type"] = "number_usage_mismatch"
    elif not exact_ok:
        breakdown["error_type"] = "wrong_value"

    if len(answer) > 160:
        breakdown["length_penalty"] = -0.1
    return breakdown


def basic_reward_func(
    completions: list[Any],
    numbers: list[list[int]] | None = None,
    target: list[int] | int | None = None,
    **kwargs: Any,
) -> list[float]:
    nums = _numbers(numbers, len(completions))
    targets = _targets(target, len(completions))
    rewards = []
    for completion, row_numbers, row_target in zip(completions, nums, targets):
        parts = debug_reward_breakdown(completion, row_numbers, row_target)
        reward = (
            0.1 * float(parts["format_reward"])
            + 0.2 * float(parts["number_usage_reward"])
            + 0.1 * float(parts["executable_reward"])
            + 1.0 * float(parts["exact_24_reward"])
        )
        rewards.append(float(reward))
    return rewards


def shaped_reward_func(
    completions: list[Any],
    numbers: list[list[int]] | None = None,
    target: list[int] | int | None = None,
    **kwargs: Any,
) -> list[float]:
    nums = _numbers(numbers, len(completions))
    targets = _targets(target, len(completions))
    rewards = []
    for completion, row_numbers, row_target in zip(completions, nums, targets):
        parts = debug_reward_breakdown(completion, row_numbers, row_target)
        reward = (
            0.1 * float(parts["format_reward"])
            + 0.1 * float(parts["extract_reward"])
            + 0.1 * float(parts["legal_char_reward"])
            + 0.2 * float(parts["number_usage_reward"])
            + 0.1 * float(parts["executable_reward"])
            + 1.0 * float(parts["exact_24_reward"])
            + float(parts["length_penalty"])
            + float(parts["invalid_penalty"])
        )
        rewards.append(float(reward))
    return rewards


def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    return [1.0 if has_r1_format(_completion_text(c)) else 0.0 for c in completions]


def tag_count_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    return [tag_count_score(_completion_text(c)) for c in completions]


def answer_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: list[int] | int | None = None,
    **kwargs: Any,
) -> list[float]:
    nums = _numbers(numbers, len(completions))
    targets = _targets(target, len(completions))
    return [
        float(debug_reward_breakdown(completion, row_numbers, row_target)["exact_24_reward"])
        for completion, row_numbers, row_target in zip(completions, nums, targets)
    ]


def get_reward_func(name: str):
    if name == "basic":
        return basic_reward_func
    if name == "shaped":
        return shaped_reward_func
    raise ValueError(f"Unknown reward_version: {name}. Expected 'basic' or 'shaped'.")
