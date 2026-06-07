from __future__ import annotations

from typing import Protocol


class Generator(Protocol):
    def generate(self, messages: list[dict[str, str]], n: int = 1) -> list[str]:
        ...
