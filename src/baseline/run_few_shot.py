from __future__ import annotations

import argparse

from src.baseline.common import add_common_args, run_baseline

# ---------------------------------------------------------------------------
# Verified correct 24-game examples for few-shot prompting
# Each tuple: (numbers, reasoning_summary, expression)
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    ([1, 2, 3, 4], "1+2=3, 3+3=6, 6*4=24", "(1+2+3)*4"),
    ([3, 3, 8, 8], "3 - 8/3 = 1/3, 8 / (1/3) = 24", "8/(3-8/3)"),
    ([6, 1, 3, 4], "1 - 3/4 = 1/4, 6 / (1/4) = 24", "6/(1-3/4)"),
    ([7, 7, 1, 2], "7*7=49, 49-1=48, 48/2=24", "(7*7-1)/2"),
    ([2, 3, 5, 12], "3 - 5/2 = 0.5, 12 / 0.5 = 24", "12/(3-5/2)"),
]


def _build_examples_block() -> str:
    """Build the few-shot examples block for the system prompt."""
    lines = [
        "Here are examples of correct 24-game solutions. Study them carefully.",
        "",
    ]
    for i, (numbers, reasoning, expression) in enumerate(FEW_SHOT_EXAMPLES, 1):
        nums_str = ", ".join(str(n) for n in numbers)
        lines.append(f"Example {i}: Numbers [{nums_str}]")
        lines.append("<think>")
        lines.append(reasoning)
        lines.append("</think>")
        lines.append("<answer>")
        lines.append(expression)
        lines.append("</answer>")
        lines.append("")
    return "\n".join(lines)


def build_prompt(row: dict) -> list[dict[str, str]]:
    """Build few-shot prompt: system message with examples + user message."""
    from src.prompts.r1_prompt import SYSTEM_PROMPT, build_r1_user_prompt

    system_content = SYSTEM_PROMPT + "\n\n" + _build_examples_block()
    user_content = build_r1_user_prompt(row["numbers"], row.get("target", 24))

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Few-shot CoT baseline for 24 Game — 5 verified examples in prompt."
    )
    add_common_args(parser)
    parser.set_defaults(method="few_shot", n=1)
    args = parser.parse_args()
    run_baseline(args, build_prompt)


if __name__ == "__main__":
    main()
