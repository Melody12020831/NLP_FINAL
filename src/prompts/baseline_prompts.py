from __future__ import annotations

from src.prompts.r1_prompt import build_chat_prompt


def build_cot_prompt(numbers: list[int], target: int = 24) -> list[dict[str, str]]:
    return build_chat_prompt(numbers, target)


def build_best_of_n_prompt(numbers: list[int], target: int = 24) -> list[dict[str, str]]:
    return build_chat_prompt(numbers, target)
