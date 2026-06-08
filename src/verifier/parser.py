from __future__ import annotations

import re

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
STRICT_R1_RE = re.compile(
    r"^\s*<think>\s*.+?\s*</think>\s*<answer>\s*.+?\s*</answer>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def extract_answer_blocks(text: str) -> list[str]:
    return [match.group(1).strip() for match in ANSWER_RE.finditer(text or "")]


def extract_answer(text: str) -> str:
    blocks = extract_answer_blocks(text)
    return blocks[0] if blocks else ""


def has_r1_format(text: str) -> bool:
    return bool(STRICT_R1_RE.match(text or "")) and len(extract_answer_blocks(text)) == 1


def has_single_answer(text: str) -> bool:
    return len(extract_answer_blocks(text)) == 1


def tag_count_score(text: str) -> float:
    text = text or ""
    lower = text.lower()
    score = 0.0
    score += 0.25 if lower.count("<think>") == 1 else 0.0
    score += 0.25 if lower.count("</think>") == 1 else 0.0
    score += 0.25 if lower.count("<answer>") == 1 else 0.0
    score += 0.25 if lower.count("</answer>") == 1 else 0.0
    return score
