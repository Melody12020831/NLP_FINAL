from __future__ import annotations

import re

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
STRICT_R1_RE = re.compile(
    r"^\s*<think>\s*.+?\s*</think>\s*<answer>\s*.+?\s*</answer>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def extract_answer(text: str) -> str:
    match = ANSWER_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


def has_r1_format(text: str) -> bool:
    return bool(STRICT_R1_RE.match(text or ""))


def tag_count_score(text: str) -> float:
    text = text or ""
    score = 0.0
    score += 0.25 if text.count("<think>") == 1 else 0.0
    score += 0.25 if text.count("</think>") == 1 else 0.0
    score += 0.25 if text.count("<answer>") == 1 else 0.0
    score += 0.25 if text.count("</answer>") == 1 else 0.0
    return score
