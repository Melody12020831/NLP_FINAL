from __future__ import annotations

import ast
import math
import re
from collections import Counter
from fractions import Fraction

ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
ALLOWED_UNARY = (ast.UAdd, ast.USub)
INTEGER_RE = re.compile(r"\d+")
ALLOWED_EXPRESSION_RE = re.compile(r"^[0-9+\-*/()\s]+$")
DISALLOWED_OPERATOR_RE = re.compile(r"(\*\*|//|%)")


class ExpressionError(ValueError):
    pass


def extract_integer_tokens(expression: str) -> list[int]:
    return [int(token) for token in INTEGER_RE.findall(expression or "")]


def has_legal_characters(expression: str) -> bool:
    expression = expression or ""
    if not expression.strip():
        return False
    if not ALLOWED_EXPRESSION_RE.fullmatch(expression):
        return False
    return not DISALLOWED_OPERATOR_RE.search(expression)


def has_correct_number_usage(expression: str, numbers: list[int]) -> bool:
    return Counter(extract_integer_tokens(expression)) == Counter(numbers)


def _eval_node(node: ast.AST, used_numbers: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, used_numbers)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        used_numbers.append(int(node.value))
        return Fraction(int(node.value), 1)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ALLOWED_UNARY):
        value = _eval_node(node.operand, used_numbers)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ALLOWED_BINOPS):
        left = _eval_node(node.left, used_numbers)
        right = _eval_node(node.right, used_numbers)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise ExpressionError("division by zero")
        return left / right
    raise ExpressionError(f"unsupported expression node: {type(node).__name__}")


def evaluate_expression(expression: str) -> tuple[Fraction, list[int]]:
    if not has_legal_characters(expression):
        raise ExpressionError("illegal characters or operators")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(str(exc)) from exc
    used_numbers: list[int] = []
    value = _eval_node(tree, used_numbers)
    return value, used_numbers


def check_24_solution(
    expression: str,
    numbers: list[int],
    target: int = 24,
    tolerance: float = 1e-6,
) -> bool:
    try:
        value, used_numbers = evaluate_expression(expression)
    except ExpressionError:
        return False
    if Counter(used_numbers) != Counter(numbers):
        return False
    return math.isclose(float(value), float(target), rel_tol=0.0, abs_tol=tolerance)
