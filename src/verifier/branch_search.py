from __future__ import annotations

import math
import re
from functools import lru_cache
from fractions import Fraction
from typing import Any

from src.verifier.check_24 import ExpressionError, evaluate_expression

TARGET = Fraction(24, 1)
STEP1_RE = re.compile(r"Step\s*1\s*:\s*(.+?)\s*=\s*([^\n<]+)", re.IGNORECASE)


def fraction_to_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def parse_fraction_text(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    text = str(value).strip()
    if "/" in text:
        num, denom = text.split("/", 1)
        return Fraction(int(num.strip()), int(denom.strip()))
    return Fraction(int(text), 1)


def parse_fraction_list(values: Any) -> list[Fraction]:
    return [parse_fraction_text(value) for value in values or []]


def _state_key(values: list[Fraction]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((value.numerator, value.denominator) for value in values))


def _combine_values(a: Fraction, b: Fraction) -> list[Fraction]:
    values = [a + b, a - b, b - a, a * b]
    if b != 0:
        values.append(a / b)
    if a != 0:
        values.append(b / a)
    return values


def next_states(values: list[Fraction]) -> list[list[Fraction]]:
    states = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            rest = [values[k] for k in range(len(values)) if k not in (i, j)]
            for value in _combine_values(values[i], values[j]):
                states.append(rest + [value])
    return states


@lru_cache(maxsize=20000)
def _count_successors_cached(key: tuple[tuple[int, int], ...], cap: int) -> int:
    values = [Fraction(num, denom) for num, denom in key]
    if len(values) == 1:
        return 1 if values[0] == TARGET else 0
    total = 0
    for state in next_states(values):
        total += _count_successors_cached(_state_key(state), cap)
        if total >= cap:
            return cap
    return total


def count_successor_solutions(values: list[Fraction], cap: int = 64) -> int:
    return _count_successors_cached(_state_key(values), cap)


def is_solvable_state(values: list[Fraction]) -> bool:
    return count_successor_solutions(values, cap=1) > 0


def parse_step1_result(completion: str) -> Fraction | None:
    match = STEP1_RE.search(completion or "")
    if not match:
        return None
    rhs = match.group(2).strip()
    try:
        value, _used = evaluate_expression(rhs)
        return value
    except ExpressionError:
        return None


def successor_count_after_step1(
    completion: str,
    state_values: list[Fraction],
    cap: int = 64,
) -> tuple[int, bool]:
    result = parse_step1_result(completion)
    if result is None or len(state_values) < 2:
        return 0, False
    for i in range(len(state_values)):
        for j in range(i + 1, len(state_values)):
            rest = [state_values[k] for k in range(len(state_values)) if k not in (i, j)]
            for value in _combine_values(state_values[i], state_values[j]):
                if value == result:
                    return count_successor_solutions(rest + [value], cap=cap), True
    return 0, False


def search_reachability_reward(
    completion: str,
    state_values: list[Fraction],
    cap: int = 64,
    scale: float = 0.2,
) -> float:
    count, legal_step = successor_count_after_step1(completion, state_values, cap=cap)
    if not legal_step:
        return 0.0
    return float(scale * math.log1p(count) / math.log1p(cap))
