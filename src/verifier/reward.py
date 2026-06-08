from __future__ import annotations

import math
from typing import Any

from src.verifier.check_24 import (
    ExpressionError,
    evaluate_expression,
    has_correct_number_usage,
    has_legal_characters,
)
from src.verifier.parser import extract_answer_blocks, has_r1_format, tag_count_score

DEFAULT_TARGET = 24
DEFAULT_TOLERANCE = 1e-6
DEFAULT_MAX_OUTPUT_CHARS = 1200


def verify_24game_output(
    numbers: list[int],
    model_output: str,
    target: int = DEFAULT_TARGET,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Verify one 24-game model output according to the project interface."""
    text = model_output or ""
    answer_blocks = extract_answer_blocks(text)
    has_format = has_r1_format(text)

    result: dict[str, Any] = {
        "has_format": has_format,
        "answer": None,
        "legal_chars": False,
        "correct_number_usage": False,
        "executable": False,
        "value": None,
        "is_correct": False,
        "error_type": None,
    }

    if not answer_blocks:
        result["error_type"] = "missing_answer"
        return result
    if len(answer_blocks) > 1:
        result["answer"] = answer_blocks[0]
        result["error_type"] = "multiple_answers"
        return result

    answer = answer_blocks[0]
    result["answer"] = answer

    legal_chars = has_legal_characters(answer)
    result["legal_chars"] = legal_chars
    if not legal_chars:
        result["error_type"] = "illegal_chars"
        return result

    correct_number_usage = has_correct_number_usage(answer, numbers)
    result["correct_number_usage"] = correct_number_usage
    if not correct_number_usage:
        result["error_type"] = "number_mismatch"
        return result

    try:
        value, _used_numbers = evaluate_expression(answer)
    except ExpressionError as exc:
        message = str(exc).lower()
        result["error_type"] = "division_by_zero" if "division by zero" in message else "execution_error"
        return result

    float_value = float(value)
    result["executable"] = True
    result["value"] = float_value

    if math.isclose(float_value, float(target), rel_tol=0.0, abs_tol=tolerance):
        result["is_correct"] = True
        result["error_type"] = None
    else:
        result["error_type"] = "arithmetic_error"
    return result


def _length_penalty(model_output: str, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> float:
    overflow = max(0, len(model_output or "") - max_chars)
    if overflow == 0:
        return 0.0
    return -min(0.2, 0.2 * overflow / max_chars)


def compute_reward(
    numbers: list[int],
    model_output: str,
    target: int = DEFAULT_TARGET,
    tolerance: float = DEFAULT_TOLERANCE,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> dict[str, float]:
    """Return shaped reward components for one model output."""
    verification = verify_24game_output(numbers, model_output, target, tolerance)

    format_reward = 0.1 if verification["has_format"] else 0.0
    extract_reward = 0.1 if verification["answer"] is not None and verification["error_type"] != "multiple_answers" else 0.0
    legal_char_reward = 0.1 if verification["legal_chars"] else 0.0
    number_usage_reward = 0.2 if verification["correct_number_usage"] else 0.0
    executable_reward = 0.1 if verification["executable"] else 0.0
    exact_24_reward = 1.0 if verification["is_correct"] else 0.0
    length_penalty = _length_penalty(model_output, max_output_chars)

    total_reward = (
        format_reward
        + extract_reward
        + legal_char_reward
        + number_usage_reward
        + executable_reward
        + exact_24_reward
        + length_penalty
    )
    return {
        "total_reward": total_reward,
        "format_reward": format_reward,
        "extract_reward": extract_reward,
        "legal_char_reward": legal_char_reward,
        "number_usage_reward": number_usage_reward,
        "executable_reward": executable_reward,
        "exact_24_reward": exact_24_reward,
        "length_penalty": length_penalty,
    }


def score_completion(completion: str, numbers: list[int], target: int = DEFAULT_TARGET) -> dict[str, Any]:
    """Compatibility wrapper used by current baseline and evaluation scripts."""
    verification = verify_24game_output(numbers, completion, target)
    reward = compute_reward(numbers, completion, target)
    valid_expr = (
        bool(verification["legal_chars"])
        and bool(verification["correct_number_usage"])
        and bool(verification["executable"])
    )
    return {
        "answer": verification["answer"] or "",
        "success": bool(verification["is_correct"]),
        "is_correct": bool(verification["is_correct"]),
        "valid_expr": valid_expr,
        "error_type": verification["error_type"],
        "value": verification["value"],
        "answer_reward": 1.0 if verification["is_correct"] else 0.0,
        "format_reward": 1.0 if verification["has_format"] else 0.0,
        "tag_count_reward": tag_count_score(completion),
        "total_reward": reward["total_reward"],
        "reward_format": reward["format_reward"],
        "reward_extract": reward["extract_reward"],
        "reward_legal_char": reward["legal_char_reward"],
        "reward_number_usage": reward["number_usage_reward"],
        "reward_executable": reward["executable_reward"],
        "reward_exact_24": reward["exact_24_reward"],
        "reward_length_penalty": reward["length_penalty"],
    }
