from __future__ import annotations

import argparse

from src.baseline.common import add_common_args, run_baseline


def build_prompt(row: dict) -> list[dict[str, str]]:
    """Use the pre-built prompt from the data row (standard R1 zero-shot)."""
    prompt = row.get("prompt")
    if prompt is not None:
        return prompt
    # Fallback: construct prompt from numbers/target
    from src.prompts.r1_prompt import build_chat_prompt

    return build_chat_prompt(row["numbers"], row.get("target", 24))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-shot baseline for 24 Game — standard R1 prompt, no examples."
    )
    add_common_args(parser)
    parser.set_defaults(method="zero_shot", n=1)
    args = parser.parse_args()
    run_baseline(args, build_prompt)


if __name__ == "__main__":
    main()
