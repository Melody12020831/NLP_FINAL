from __future__ import annotations

from src.verifier.check_24 import check_24_solution
from src.verifier.parser import extract_answer, has_r1_format, tag_count_score


def score_completion(completion: str, numbers: list[int], target: int = 24) -> dict[str, float | bool | str]:
    answer = extract_answer(completion)
    correct = check_24_solution(answer, numbers, target)
    format_ok = has_r1_format(completion)
    return {
        "answer": answer,
        "success": correct,
        "answer_reward": 1.0 if correct else 0.0,
        "format_reward": 1.0 if format_ok else 0.0,
        "tag_count_reward": tag_count_score(completion),
    }
