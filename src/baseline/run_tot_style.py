from __future__ import annotations

import argparse

from src.baseline.common import add_common_args, run_baseline

TOT_SYSTEM_PROMPT = (
    "You are a careful 24 game solver. Use each given number exactly once. "
    "Only use +, -, *, /, and parentheses in the final expression. "
    "Do not put '= 24' or any explanatory words inside the final answer.\n"
    "\n"
    "Think step by step using a tree exploration approach:\n"
    "\n"
    "Step 1: Pick two numbers from the given set. Try all four operations "
    "(+, -, *, /) on them. For each operation, compute the result and note "
    "which numbers remain. A result of 0 or negative may still be useful.\n"
    "\n"
    "Step 2: From each promising branch, you now have 3 numbers. Pick two "
    "again and repeat the process — combine them to get 2 numbers.\n"
    "\n"
    "Step 3: Finally, combine the last two numbers. If any branch reaches "
    "exactly 24, trace back to construct the final expression.\n"
    "\n"
    "Important: Explore multiple branches in your thinking. Do not commit "
    "to the first path. If one branch fails, backtrack and try another.\n"
    "\n"
    "Put your tree exploration reasoning in <think> tags and the final "
    "expression only in <answer> tags."
)


def build_prompt(row: dict) -> list[dict[str, str]]:
    """Build ToT-style prompt with tree exploration instructions."""
    from src.prompts.r1_prompt import build_r1_user_prompt

    user_content = build_r1_user_prompt(row["numbers"], row.get("target", 24))

    return [
        {"role": "system", "content": TOT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tree-of-Thought style baseline for 24 Game — prompt-based tree exploration."
    )
    add_common_args(parser)
    parser.set_defaults(method="tot_style", n=1, max_new_tokens=768)
    args = parser.parse_args()
    run_baseline(args, build_prompt)


if __name__ == "__main__":
    main()
