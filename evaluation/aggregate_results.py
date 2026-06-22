"""Load and aggregate Task 5 result sources."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.common import (
    FULL_CURVE_APPENDIX_DIRS,
    MAIN_RESULT_DIRS,
    NS,
    POINT_APPENDIX_DIRS,
    PROMPT_BASELINES,
    SPLITS,
    coerce_float,
    normalize_error_type,
    read_json,
    read_jsonl,
    save_table,
)


def expected_primary_files(outputs_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for dirname in MAIN_RESULT_DIRS.values():
        base = outputs_dir / "eval" / dirname
        for split in SPLITS:
            paths.extend(
                [
                    base / f"{split}_curve.csv",
                    base / f"{split}_summary.json",
                    base / f"{split}_n32_candidates.jsonl",
                ]
            )
            for n in NS:
                paths.append(base / f"{split}_pass{n}.jsonl")
                paths.append(base / f"{split}_pass{n}_metrics.json")
    for method in PROMPT_BASELINES:
        for split in SPLITS:
            paths.append(outputs_dir / "baselines" / f"{method}_{split}.jsonl")
    return paths


def audit_sources(outputs_dir: Path, out_dir: Path) -> list[str]:
    rows = []
    missing: list[str] = []
    for path in expected_primary_files(outputs_dir):
        exists = path.exists()
        if not exists:
            missing.append(str(path))
        rows.append(
            {
                "path": str(path),
                "exists": exists,
                "bytes": path.stat().st_size if exists else 0,
                "required": True,
            }
        )
    df = pd.DataFrame(rows)
    save_table(df, "source_file_audit", out_dir / "tables", list(df.columns))
    return missing


def load_bestof_metrics(
    eval_root: Path,
    label_to_dir: dict[str, str],
    role: str,
    required: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label, dirname in label_to_dir.items():
        eval_dir = eval_root / dirname
        if not eval_dir.exists():
            if required:
                raise FileNotFoundError(f"Missing required directory: {eval_dir}")
            continue
        for split in SPLITS:
            for n in NS:
                path = eval_dir / f"{split}_pass{n}_metrics.json"
                if not path.exists():
                    if required:
                        raise FileNotFoundError(f"Missing required metrics: {path}")
                    continue
                metrics = read_json(path)
                rows.append(
                    {
                        "role": role,
                        "method": "Best-of-N",
                        "model": label,
                        "source_dir": dirname,
                        "split": split,
                        "n": n,
                        "total": metrics.get("total"),
                        "pass_at_n": metrics.get("pass_at_n", 0.0),
                        "valid_expr_rate": metrics.get("valid_expr_rate", 0.0),
                        "format_rate": metrics.get("format_rate", 0.0),
                        "mean_reward": metrics.get("mean_reward", 0.0),
                        "metrics_file": str(path),
                    }
                )
    return pd.DataFrame(rows)


def load_bestof_curves(
    eval_root: Path,
    label_to_dir: dict[str, str],
    role: str,
    required: bool,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for label, dirname in label_to_dir.items():
        eval_dir = eval_root / dirname
        if not eval_dir.exists():
            if required:
                raise FileNotFoundError(f"Missing required directory: {eval_dir}")
            continue
        for split in SPLITS:
            path = eval_dir / f"{split}_curve.csv"
            if not path.exists():
                if required:
                    raise FileNotFoundError(f"Missing required curve: {path}")
                continue
            df = pd.read_csv(path)
            df["role"] = role
            df["model"] = label
            df["source_dir"] = dirname
            df["curve_file"] = str(path)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_main_results(metrics: pd.DataFrame) -> pd.DataFrame:
    main = metrics[metrics["role"] == "main"].copy()
    pivot = main.pivot_table(
        index=["method", "model", "split"],
        columns="n",
        values="pass_at_n",
        aggfunc="first",
    ).reset_index()
    pivot.columns = [
        f"pass@{int(col)}" if isinstance(col, int) else str(col)
        for col in pivot.columns
    ]
    n32 = main[main["n"] == 32][
        [
            "method",
            "model",
            "split",
            "valid_expr_rate",
            "format_rate",
            "mean_reward",
            "total",
        ]
    ].rename(
        columns={
            "valid_expr_rate": "valid_expr@32",
            "format_rate": "format@32",
            "mean_reward": "mean_reward@32",
        }
    )
    out = pivot.merge(n32, on=["method", "model", "split"], how="left")
    model_order = {"Base Qwen": 0, "GRPO v4": 1}
    split_order = {split: i for i, split in enumerate(SPLITS)}
    out["_model_order"] = out["model"].map(model_order)
    out["_split_order"] = out["split"].map(split_order)
    return out.sort_values(["_model_order", "_split_order"]).drop(
        columns=["_model_order", "_split_order"]
    )


def load_prompt_baselines(baseline_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for file_stem, label in PROMPT_BASELINES.items():
        for split in SPLITS:
            path = baseline_dir / f"{file_stem}_{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Missing required baseline: {path}")
            data = read_jsonl(path)
            total = len(data)
            correct = sum(1 for row in data if row.get("is_correct"))
            valid = sum(1 for row in data if row.get("valid_expr"))
            error_counts = Counter(
                normalize_error_type(row.get("error_type")) for row in data
            )
            failure_counts = {
                key: value for key, value in error_counts.items() if key != "correct"
            }
            top_errors = ", ".join(
                f"{key}({value})"
                for key, value in sorted(
                    failure_counts.items(), key=lambda item: (-item[1], item[0])
                )[:3]
            )
            rows.append(
                {
                    "method": label,
                    "model": "Base Qwen",
                    "split": split,
                    "n": 1,
                    "samples": total,
                    "correct": correct,
                    "accuracy": correct / total if total else 0.0,
                    "valid_expr_rate": valid / total if total else 0.0,
                    "top_errors": top_errors,
                    "source_file": str(path),
                    "error_distribution": dict(error_counts),
                }
            )
    df = pd.DataFrame(rows)
    method_order = {label: i for i, label in enumerate(PROMPT_BASELINES.values())}
    split_order = {split: i for i, split in enumerate(SPLITS)}
    df["_method_order"] = df["method"].map(method_order)
    df["_split_order"] = df["split"].map(split_order)
    return df.sort_values(["_method_order", "_split_order"]).drop(
        columns=["_method_order", "_split_order"]
    )


def load_appendix_results(eval_root: Path) -> pd.DataFrame:
    full = load_bestof_metrics(
        eval_root, FULL_CURVE_APPENDIX_DIRS, "appendix", required=False
    )
    point_frames: list[pd.DataFrame] = []
    for label, dirname in POINT_APPENDIX_DIRS.items():
        eval_dir = eval_root / dirname
        if not eval_dir.exists():
            continue
        rows: list[dict[str, Any]] = []
        for split in SPLITS:
            for n in NS:
                path = eval_dir / f"{split}_pass{n}_metrics.json"
                if not path.exists():
                    continue
                metrics = read_json(path)
                rows.append(
                    {
                        "role": "appendix",
                        "method": "Best-of-N",
                        "model": label,
                        "source_dir": dirname,
                        "split": split,
                        "n": n,
                        "total": metrics.get("total"),
                        "pass_at_n": metrics.get("pass_at_n", 0.0),
                        "valid_expr_rate": metrics.get("valid_expr_rate", 0.0),
                        "format_rate": metrics.get("format_rate", 0.0),
                        "mean_reward": metrics.get("mean_reward", 0.0),
                        "metrics_file": str(path),
                    }
                )
        if rows:
            point_frames.append(pd.DataFrame(rows))
    pieces = [df for df in [full, *point_frames] if not df.empty]
    if not pieces:
        return pd.DataFrame()
    out = pd.concat(pieces, ignore_index=True)
    return out.sort_values(["model", "split", "n"]).reset_index(drop=True)


def parse_reward_metrics(results_dir: Path) -> tuple[pd.DataFrame, str]:
    jsonl_path = results_dir / "grpo" / "training_metrics.jsonl"
    if jsonl_path.exists():
        rows = []
        for row in read_jsonl(jsonl_path):
            reward = coerce_float(row.get("reward"))
            if reward is None:
                continue
            step = coerce_float(row.get("step"))
            rows.append(
                {
                    "step": int(step) if step is not None else len(rows) + 1,
                    "epoch": coerce_float(row.get("epoch")),
                    "reward": reward,
                    "reward_std": coerce_float(row.get("reward_std")),
                    "exact_24_reward": coerce_float(
                        row.get("rewards/weighted_exact_24_reward_func/mean")
                    ),
                    "format_reward": coerce_float(
                        row.get("rewards/weighted_format_reward_func/mean")
                    ),
                    "number_usage_reward": coerce_float(
                        row.get("rewards/weighted_number_usage_reward_func/mean")
                    ),
                    "executable_reward": coerce_float(
                        row.get("rewards/weighted_executable_reward_func/mean")
                    ),
                    "kl": coerce_float(row.get("kl")),
                    "source_file": str(jsonl_path),
                }
            )
        if len(rows) >= 2:
            return pd.DataFrame(rows), str(jsonl_path)

    log_path = results_dir / "grpo" / "sft_warmup_v4_logs" / "grpo.log"
    if log_path.exists():
        rows = []
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped.startswith("{") or "'reward'" not in stripped:
                continue
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                continue
            reward = coerce_float(parsed.get("reward"))
            if reward is None:
                continue
            rows.append(
                {
                    "step": len(rows) + 1,
                    "epoch": coerce_float(parsed.get("epoch")),
                    "reward": reward,
                    "reward_std": coerce_float(parsed.get("reward_std")),
                    "exact_24_reward": coerce_float(
                        parsed.get("rewards/weighted_exact_24_reward_func/mean")
                    ),
                    "format_reward": coerce_float(
                        parsed.get("rewards/weighted_format_reward_func/mean")
                    ),
                    "number_usage_reward": coerce_float(
                        parsed.get("rewards/weighted_number_usage_reward_func/mean")
                    ),
                    "executable_reward": coerce_float(
                        parsed.get("rewards/weighted_executable_reward_func/mean")
                    ),
                    "kl": coerce_float(parsed.get("kl")),
                    "source_file": str(log_path),
                }
            )
        if len(rows) >= 2:
            return pd.DataFrame(rows), str(log_path)

    return pd.DataFrame(), "No parseable reward metrics found."
