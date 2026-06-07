#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_KEYS = [
    "loss",
    "reward",
    "rewards",
    "completion_length",
    "learning_rate",
    "epoch",
    "kl",
    "beta",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def summarize_key(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = numeric_values(rows, key)
    if not values:
        return {"present": any(key in row for row in rows), "count": 0}
    return {
        "present": True,
        "count": len(values),
        "first": values[0],
        "last": values[-1],
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "has_nan_or_inf": False,
    }


def detect_nan_or_inf(rows: list[dict[str, Any]]) -> list[str]:
    bad = []
    for row in rows:
        for key, value in row.items():
            if isinstance(value, int | float) and not math.isfinite(float(value)):
                bad.append(f"step={row.get('step')} key={key} value={value}")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze GRPO training metrics for smoke/debug runs.")
    parser.add_argument("--metrics", default="results/grpo/training_metrics.jsonl")
    parser.add_argument("--output", default="results/grpo/log_audit.json")
    parser.add_argument("--required", nargs="*", default=["loss", "learning_rate"])
    args = parser.parse_args()

    rows = read_jsonl(Path(args.metrics))
    keys = sorted({key for row in rows for key in row})
    summary = {
        "metrics_path": args.metrics,
        "num_rows": len(rows),
        "available_keys": keys,
        "key_summary": {key: summarize_key(rows, key) for key in DEFAULT_KEYS if any(key in row for row in rows)},
        "missing_required_keys": [key for key in args.required if key not in keys],
        "nan_or_inf": detect_nan_or_inf(rows),
    }
    summary["status"] = "pass" if not summary["missing_required_keys"] and not summary["nan_or_inf"] else "warn"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[INFO] rows: {summary['num_rows']}")
    print(f"[INFO] keys: {', '.join(keys) if keys else '(none)'}")
    if summary["missing_required_keys"]:
        print(f"[WARN] missing required keys: {summary['missing_required_keys']}")
    if summary["nan_or_inf"]:
        print(f"[WARN] found NaN/Inf values: {summary['nan_or_inf'][:5]}")
    print(f"[{summary['status'].upper()}] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
