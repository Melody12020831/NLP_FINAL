from __future__ import annotations

from typing import Any

from src.verifier.check_24 import has_legal_characters
from src.verifier.branch_search import parse_fraction_list, search_reachability_reward
from src.verifier.parser import extract_answer_blocks, has_r1_format, tag_count_score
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


def _targets(target: Any, count: int) -> list[int]:
    if target is None:
        return [24] * count
    if isinstance(target, list):
        return [int(value) for value in target]
    return [int(target)] * count


def _numbers(numbers: Any, count: int) -> list[list[int]]:
    if numbers is None:
        return [[] for _ in range(count)]
    return [[int(x) for x in row] for row in numbers]


def _branch_states(branch_state_values: Any, count: int) -> list[list[Any]]:
    if branch_state_values is None:
        return [[] for _ in range(count)]
    states = []
    for row in branch_state_values:
        if row is None:
            states.append([])
        else:
            states.append(list(row))
    if len(states) < count:
        states.extend([[] for _ in range(count - len(states))])
    return states


def debug_reward_breakdown(completion: Any, numbers: list[int], target: int = 24) -> dict[str, Any]:
    text = _completion_text(completion)
    verification = verify_24game_output(numbers, text, target)
    weighted = compute_reward(numbers, text, target)
    valid_expr = (
        bool(verification["legal_chars"])
        and bool(verification["correct_number_usage"])
        and bool(verification["executable"])
    )
    return {
        "answer": verification["answer"] or "",
        "format_reward": 1.0 if verification["has_format"] else 0.0,
        "tag_count_reward": tag_count_score(text),
        "extract_reward": 1.0 if verification["answer"] is not None and verification["error_type"] != "multiple_answers" else 0.0,
        "legal_char_reward": 1.0 if verification["legal_chars"] else 0.0,
        "number_usage_reward": 1.0 if verification["correct_number_usage"] else 0.0,
        "executable_reward": 1.0 if verification["executable"] else 0.0,
        "exact_24_reward": 1.0 if verification["is_correct"] else 0.0,
        "length_penalty": float(weighted["length_penalty"]),
        "invalid_penalty": 0.0,
        "total_reward": float(weighted["total_reward"]),
        "valid_expr": valid_expr,
        "is_correct": bool(verification["is_correct"]),
        "error_type": verification["error_type"],
        "value": verification["value"],
    }


def basic_reward_func(
    completions: list[Any],
    numbers: list[list[int]] | None = None,
    target: Any = None,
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
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    nums = _numbers(numbers, len(completions))
    targets = _targets(target, len(completions))
    return [
        float(compute_reward(row_numbers, _completion_text(completion), int(row_target))["total_reward"])
        for completion, row_numbers, row_target in zip(completions, nums, targets)
    ]


def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    return [1.0 if has_r1_format(_completion_text(c)) else 0.0 for c in completions]


def tag_count_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    return [tag_count_score(_completion_text(c)) for c in completions]


def _component_rewards(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any,
    component: str,
) -> list[float]:
    targets = _targets(target, len(numbers))
    rewards = []
    for completion, nums, tgt in zip(completions, numbers, targets):
        reward = compute_reward(nums, _completion_text(completion), int(tgt))
        rewards.append(float(reward[component]))
    return rewards


def _raw_component_rewards(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any,
    component: str,
) -> list[float]:
    targets = _targets(target, len(numbers))
    rewards = []
    for completion, nums, tgt in zip(completions, numbers, targets):
        parts = debug_reward_breakdown(completion, nums, int(tgt))
        rewards.append(float(parts[component]))
    return rewards


def answer_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    nums = _numbers(numbers, len(completions))
    targets = _targets(target, len(completions))
    rewards = []
    for completion, row_numbers, row_target in zip(completions, nums, targets):
        verification = verify_24game_output(row_numbers, _completion_text(completion), int(row_target))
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


def weighted_format_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "format_reward")


def weighted_extract_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "extract_reward")


def weighted_legal_char_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "legal_char_reward")


def weighted_number_usage_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "number_usage_reward")


def weighted_executable_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "executable_reward")


def weighted_exact_24_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "exact_24_reward")


def length_penalty_reward_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _component_rewards(completions, numbers, target, "length_penalty")


def strict_answer_penalty_func(
    completions: list[Any],
    numbers: list[list[int]] | None = None,
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    rewards = []
    for completion in completions:
        text = _completion_text(completion)
        answer_blocks = extract_answer_blocks(text)
        if len(answer_blocks) != 1:
            rewards.append(0.0)
            continue
        answer = answer_blocks[0]
        has_bad_equals = "=" in answer
        has_bad_text = not has_legal_characters(answer)
        rewards.append(-0.2 if has_bad_equals or has_bad_text else 0.0)
    return rewards


def raw_format_metric_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _raw_component_rewards(completions, _numbers(numbers, len(completions)), target, "format_reward")


def raw_number_usage_metric_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _raw_component_rewards(completions, _numbers(numbers, len(completions)), target, "number_usage_reward")


def raw_executable_metric_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _raw_component_rewards(completions, _numbers(numbers, len(completions)), target, "executable_reward")


def raw_exact_24_metric_func(
    completions: list[Any],
    numbers: list[list[int]],
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    return _raw_component_rewards(completions, _numbers(numbers, len(completions)), target, "exact_24_reward")


def get_reward_func(name: str):
    if name == "basic":
        return basic_reward_func
    if name == "shaped":
        return shaped_reward_func
    if name == "shaped_strict":
        return shaped_strict_reward_func
    raise ValueError(f"Unknown reward_version: {name}. Expected 'basic', 'shaped', 'shaped_strict', or a component variant.")


def shaped_strict_reward_func(
    completions: list[Any],
    numbers: list[list[int]] | None = None,
    target: Any = None,
    **kwargs: Any,
) -> list[float]:
    shaped = shaped_reward_func(completions, numbers=numbers, target=target, **kwargs)
    strict = strict_answer_penalty_func(completions, numbers=numbers, target=target, **kwargs)
    return [float(a + b) for a, b in zip(shaped, strict)]


def branch_search_reward_func(
    completions: list[Any],
    branch_state_values: Any = None,
    **kwargs: Any,
) -> list[float]:
    states = _branch_states(branch_state_values, len(completions))
    rewards = []
    for completion, state in zip(completions, states):
        if not state:
            rewards.append(0.0)
            continue
        rewards.append(search_reachability_reward(_completion_text(completion), parse_fraction_list(state)))
    return rewards


def branch_step_legality_reward_func(
    completions: list[Any],
    branch_state_values: Any = None,
    **kwargs: Any,
) -> list[float]:
    states = _branch_states(branch_state_values, len(completions))
    rewards = []
    for completion, state in zip(completions, states):
        if not state:
            rewards.append(0.0)
            continue
        reward = search_reachability_reward(_completion_text(completion), parse_fraction_list(state), scale=0.05)
        rewards.append(0.05 if reward > 0.0 else 0.0)
    return rewards


def get_reward_funcs(name: str):
    if name == "component_shaped":
        return [
            weighted_format_reward_func,
            weighted_extract_reward_func,
            weighted_legal_char_reward_func,
            weighted_number_usage_reward_func,
            weighted_executable_reward_func,
            weighted_exact_24_reward_func,
            length_penalty_reward_func,
        ]
    if name == "component_strict":
        return [
            weighted_format_reward_func,
            weighted_extract_reward_func,
            weighted_legal_char_reward_func,
            weighted_number_usage_reward_func,
            weighted_executable_reward_func,
            weighted_exact_24_reward_func,
            length_penalty_reward_func,
            strict_answer_penalty_func,
        ]
    if name == "branch_search_shaped":
        return [
            weighted_format_reward_func,
            weighted_extract_reward_func,
            weighted_legal_char_reward_func,
            weighted_number_usage_reward_func,
            weighted_executable_reward_func,
            weighted_exact_24_reward_func,
            branch_step_legality_reward_func,
            branch_search_reward_func,
            length_penalty_reward_func,
            strict_answer_penalty_func,
        ]
    return [get_reward_func(name)]
