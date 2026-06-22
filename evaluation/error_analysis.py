"""Error statistics and failure diagnostics for Task 5 outputs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.common import (
    ERROR_ORDER,
    MAIN_RESULT_DIRS,
    NS,
    PROMPT_BASELINES,
    SPLITS,
    normalize_error_type,
    read_jsonl,
    write_jsonl,
)

ERROR_REASON_BY_TYPE = {
    "missing_answer": "No parseable expression was found in the required answer block.",
    "multiple_answers": "The completion contains multiple answer blocks, so the selected answer is ambiguous.",
    "illegal_chars": "The extracted answer contains characters outside the allowed arithmetic expression grammar.",
    "number_mismatch": "The expression does not use exactly the provided numbers once each.",
    "division_by_zero": "The expression attempts to divide by zero.",
    "execution_error": "The expression could not be safely parsed or executed.",
    "arithmetic_error": "The expression is valid and uses the numbers, but its value is not the target.",
    "other": "The verifier marked the answer wrong for an unclassified reason.",
}


def collect_error_stats(outputs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for model, dirname in MAIN_RESULT_DIRS.items():
        for split in SPLITS:
            for n in [1, 32]:
                path = outputs_dir / "eval" / dirname / f"{split}_pass{n}.jsonl"
                data = read_jsonl(path)
                total = len(data)
                correct = sum(1 for row in data if row.get("is_correct"))
                failures = [row for row in data if not row.get("is_correct")]
                counts = Counter(
                    normalize_error_type(row.get("error_type")) for row in failures
                )
                for error_type in ERROR_ORDER:
                    count = counts.get(error_type, 0)
                    rows.append(
                        {
                            "model": model,
                            "source_dir": dirname,
                            "split": split,
                            "n": n,
                            "error_type": error_type,
                            "count": count,
                            "failure_percent": count / len(failures) if failures else 0.0,
                            "total_percent": count / total if total else 0.0,
                            "total": total,
                            "correct": correct,
                            "failures": len(failures),
                            "source_file": str(path),
                        }
                    )
                if n == 32:
                    diagnostics.append(
                        failure_diagnostics(model, dirname, split, n, failures, path)
                    )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def explain_error(row: dict[str, Any]) -> str:
    error_type = normalize_error_type(row.get("error_type"))
    reason = ERROR_REASON_BY_TYPE.get(error_type, ERROR_REASON_BY_TYPE["other"])
    if error_type == "arithmetic_error":
        value = row.get("value")
        target = row.get("target", 24)
        if value is not None:
            return f"{reason} Computed value: {value}; target: {target}."
    return reason


def build_error_case(
    row: dict[str, Any],
    source_file: Path,
    source_group: str,
    display_method: str,
) -> dict[str, Any]:
    candidates = row.get("candidates") or []
    selected_index = row.get("selected_index")
    selected_candidate = None
    if isinstance(selected_index, int):
        for candidate in candidates:
            if candidate.get("candidate_index") == selected_index:
                selected_candidate = candidate
                break

    return {
        "source_group": source_group,
        "source_file": str(source_file),
        "id": row.get("id"),
        "split": row.get("split"),
        "method": display_method,
        "raw_method": row.get("method"),
        "model": row.get("model"),
        "adapter": row.get("adapter"),
        "n": row.get("n"),
        "numbers": row.get("numbers"),
        "target": row.get("target", 24),
        "answer": row.get("answer"),
        "completion": row.get("completion"),
        "is_correct": bool(row.get("is_correct")),
        "valid_expr": bool(row.get("valid_expr")),
        "error_type": normalize_error_type(row.get("error_type")),
        "error_reason": explain_error(row),
        "value": row.get("value"),
        "total_reward": row.get("total_reward"),
        "format_reward": row.get("format_reward"),
        "selected_index": selected_index,
        "selected_candidate": selected_candidate,
        "num_candidates": len(candidates),
    }


def export_error_cases(outputs_dir: Path) -> int:
    error_cases: list[dict[str, Any]] = []
    for model, dirname in MAIN_RESULT_DIRS.items():
        for split in SPLITS:
            for n in NS:
                path = outputs_dir / "eval" / dirname / f"{split}_pass{n}.jsonl"
                for row in read_jsonl(path):
                    if row.get("is_correct"):
                        continue
                    error_cases.append(
                        build_error_case(
                            row=row,
                            source_file=path,
                            source_group="best_of_n",
                            display_method=f"{model} Best-of-N",
                        )
                    )

    for file_stem, label in PROMPT_BASELINES.items():
        for split in SPLITS:
            path = outputs_dir / "baselines" / f"{file_stem}_{split}.jsonl"
            for row in read_jsonl(path):
                if row.get("is_correct"):
                    continue
                error_cases.append(
                    build_error_case(
                        row=row,
                        source_file=path,
                        source_group="prompt_baseline",
                        display_method=label,
                    )
                )

    write_jsonl(outputs_dir / "error_cases.jsonl", error_cases)
    return len(error_cases)


def failure_diagnostics(
    model: str,
    dirname: str,
    split: str,
    n: int,
    failures: list[dict[str, Any]],
    path: Path,
) -> dict[str, Any]:
    valid_counts = []
    correct_counts = []
    selected_values = Counter()
    two_digit = 0
    repeated = 0
    tried_division = 0
    with_valid = 0
    for row in failures:
        candidates = row.get("candidates") or []
        valid = sum(1 for cand in candidates if cand.get("valid_expr"))
        correct = sum(1 for cand in candidates if cand.get("is_correct"))
        valid_counts.append(valid)
        correct_counts.append(correct)
        if valid:
            with_valid += 1
        numbers = row.get("numbers") or []
        if any(isinstance(num, int) and num >= 10 for num in numbers):
            two_digit += 1
        if len(set(numbers)) < len(numbers):
            repeated += 1
        if any("/" in str(cand.get("answer", "")) for cand in candidates):
            tried_division += 1
        value = row.get("value")
        if isinstance(value, int | float):
            selected_values[f"{float(value):.4g}"] += 1
    top_values = ", ".join(
        f"{value}({count})" for value, count in selected_values.most_common(5)
    )
    return {
        "model": model,
        "source_dir": dirname,
        "split": split,
        "n": n,
        "failures": len(failures),
        "avg_valid_candidates": sum(valid_counts) / len(valid_counts) if valid_counts else 0.0,
        "avg_correct_candidates": sum(correct_counts) / len(correct_counts) if correct_counts else 0.0,
        "failures_with_valid_candidate": with_valid,
        "two_digit_inputs": two_digit,
        "repeated_number_inputs": repeated,
        "failures_with_division_attempt": tried_division,
        "top_selected_wrong_values": top_values,
        "source_file": str(path),
    }
