from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a careful 24 game solver. Use each given number exactly once. "
    "Only use +, -, *, /, and parentheses in the final expression. "
    "Do not put '= 24' or any explanatory words inside the final answer."
)

R1_FORMAT_INSTRUCTION = (
    "Return exactly this format:\n"
    "<think>\n"
    "brief reasoning\n"
    "</think>\n"
    "<answer>\n"
    "expression only; no '= 24', no text\n"
    "</answer>"
)


def build_r1_user_prompt(numbers: list[int], target: int = 24) -> str:
    nums = ", ".join(str(n) for n in numbers)
    return (
        f"Use the numbers {nums} exactly once to make {target}.\n"
        f"{R1_FORMAT_INSTRUCTION}"
    )


def build_chat_prompt(numbers: list[int], target: int = 24) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_r1_user_prompt(numbers, target)},
    ]
