"""Shared constants and IO helpers for Task 5 artifact generation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["test_id", "test_hard100", "test_ood"]
NS = [1, 4, 8, 16, 32]
MAIN_RESULT_DIRS = {
    "Base Qwen": "qwen_base_bestof_curve",
    "GRPO v4": "v4_grpo_bestof_curve",
}
PROMPT_BASELINES = {
    "zero_shot": "Zero-shot",
    "few_shot": "Few-shot CoT",
    "tot_style": "ToT-style prompt",
}
FULL_CURVE_APPENDIX_DIRS = {
    "SFT warmup v4": "sft_warmup_v4_bestof_curve",
    "Targeted SFT v7": "targeted_sft_v7_bestof_curve",
    "CB-GRPO v8 (negative)": "cb_grpo_v8_bestof_curve",
    "Mixed CB v9 (negative)": "mixed_cb_v9_bestof_curve",
}
POINT_APPENDIX_DIRS = {
    "SFT warmup v4 early": "sft_warmup_v4",
    "SFT oracle multi v5": "sft_oracle_multi_v5",
    "Multi SFT warmup v6": "multi_sft_warmup_v6",
    "Curriculum v3": "curriculum_v3",
    "Hard-heavy v2": "v2_hard_heavy",
    "SFT warmup v4 N16/N32": "sft_warmup_v4_bestof_16_32",
}
ERROR_ORDER = [
    "missing_answer",
    "multiple_answers",
    "illegal_chars",
    "number_mismatch",
    "division_by_zero",
    "execution_error",
    "arithmetic_error",
    "other",
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def pct(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value) * 100:.{digits}f}%"


def normalize_error_type(value: Any) -> str:
    if value in (None, "null", "None", ""):
        return "correct"
    if value in ERROR_ORDER:
        return str(value)
    return "other"


def coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        try:
            out = float(value)
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    return None


def markdown_table(
    df: pd.DataFrame,
    path: Path,
    columns: list[str],
    formats: dict[str, str] | None = None,
) -> None:
    formats = formats or {}
    display = df.loc[:, columns].copy()
    for col, kind in formats.items():
        if col not in display:
            continue
        if kind == "pct":
            display[col] = display[col].map(pct)
        elif kind == "pct1":
            display[col] = display[col].map(lambda x: pct(x, 1))
        elif kind == "float2":
            display[col] = display[col].map(
                lambda x: "-" if pd.isna(x) else f"{float(x):.2f}"
            )
        elif kind == "float4":
            display[col] = display[col].map(
                lambda x: "-" if pd.isna(x) else f"{float(x):.4f}"
            )
        elif kind == "int":
            display[col] = display[col].map(
                lambda x: "-" if pd.isna(x) else str(int(x))
            )

    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_table(
    df: pd.DataFrame,
    stem: str,
    out_dir: Path,
    markdown_columns: list[str],
    formats: dict[str, str] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    write_json(out_dir / f"{stem}.json", df.to_dict(orient="records"))
    markdown_table(df, out_dir / f"{stem}.md", markdown_columns, formats)
