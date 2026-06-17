"""Aggregate all Task 4 evaluation results into a unified markdown table."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def bestof_metrics(eval_dir: str, method: str, splits: list[str]) -> list[dict]:
    """Read Best-of-N metrics from an eval directory."""
    results = []
    for split in splits:
        for n in [1, 4, 8, 16, 32]:
            metrics_path = Path(eval_dir) / f"{split}_pass{n}_metrics.json"
            if not metrics_path.exists():
                print(f"  WARNING: {metrics_path} not found")
                continue
            m = read_json(metrics_path)
            results.append({
                "method": method,
                "model": method,
                "split": split,
                "n": n,
                "pass_at_n": m.get("pass_at_n", 0),
                "valid_expr_rate": m.get("valid_expr_rate", 0),
                "format_rate": m.get("format_rate", 0),
                "mean_reward": m.get("mean_reward", 0),
                "success_rate": m.get("success_rate", 0),
            })
    return results


def baseline_metrics(baseline_dir: str, method: str, splits: list[str]) -> list[dict]:
    """Read prompt baseline metrics from JSONL output files."""
    results = []
    for split in splits:
        path = Path(baseline_dir) / f"{method}_{split}.jsonl"
        if not path.exists():
            print(f"  WARNING: {path} not found")
            continue
        rows = read_jsonl(path)
        total = len(rows)
        correct = sum(1 for r in rows if r.get("is_correct"))
        valid_expr = sum(1 for r in rows if r.get("valid_expr"))
        error_counts = Counter(r.get("error_type") for r in rows)
        results.append({
            "method": method,
            "model": "base Qwen",
            "split": split,
            "n": 1,
            "pass_at_n": correct / total if total else 0,
            "valid_expr_rate": valid_expr / total if total else 0,
            "format_rate": sum(1 for r in rows if r.get("error_type") != "missing_answer") / total if total else 0,
            "total": total,
            "correct": correct,
            "error_distribution": dict(error_counts),
        })
    return results


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def print_markdown_table(results: list[dict]) -> None:
    """Print best-of-N results as a markdown table."""
    print("\n### Best-of-N Results\n")
    header = "| method | split | pass@1 | pass@4 | pass@8 | pass@16 | pass@32 | valid_expr@32 |"
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)

    # Group by method+split
    by_key = {}
    for r in results:
        key = (r["method"], r["split"])
        if key not in by_key:
            by_key[key] = {}
        by_key[key][r["n"]] = r

    for (method, split), n_data in sorted(by_key.items()):
        cols = [method, split]
        for n in [1, 4, 8, 16, 32]:
            if n in n_data:
                cols.append(fmt_pct(n_data[n]["pass_at_n"]))
            else:
                cols.append("N/A")
        # valid_expr from N=32
        if 32 in n_data:
            cols.append(fmt_pct(n_data[32]["valid_expr_rate"]))
        else:
            cols.append("N/A")
        print("| " + " | ".join(cols) + " |")


def print_baseline_table(results: list[dict]) -> None:
    """Print prompt baseline results."""
    print("\n### Prompt Baseline Results (N=1)\n")
    header = "| method | split | samples | accuracy | valid_expr | top_errors |"
    sep = "| --- | --- | ---: | ---: | ---: | --- |"
    print(header)
    print(sep)

    for r in sorted(results, key=lambda x: (x["method"], x["split"])):
        errors = r.get("error_distribution", {})
        top_errors = ", ".join(f"{k}({v})" for k, v in sorted(errors.items(), key=lambda x: -x[1])[:3])
        print(f"| {r['method']} | {r['split']} | {r['total']} | {fmt_pct(r['pass_at_n'])} | {fmt_pct(r['valid_expr_rate'])} | {top_errors} |")


def main() -> None:
    if len(sys.argv) > 1:
        base_dir = Path(sys.argv[1])
    else:
        base_dir = Path("outputs")

    base_bestof_dir = base_dir / "eval" / "qwen_base_bestof_curve"
    v4_bestof_dir = base_dir / "eval" / "v4_grpo_bestof_curve"
    baselines_dir = base_dir / "baselines"
    splits = ["test_id", "test_hard100", "test_ood"]

    all_results = []

    # Best-of-N results
    if base_bestof_dir.exists():
        print(f"Reading base Qwen Best-of-N from {base_bestof_dir}")
        all_results.extend(bestof_metrics(str(base_bestof_dir), "qwen_base_bestof", splits))
    else:
        print(f"WARNING: {base_bestof_dir} not found")

    if v4_bestof_dir.exists():
        print(f"Reading GRPO v4 Best-of-N from {v4_bestof_dir}")
        all_results.extend(bestof_metrics(str(v4_bestof_dir), "v4_grpo_bestof", splits))
    else:
        print(f"WARNING: {v4_bestof_dir} not found")

    if all_results:
        print_markdown_table(all_results)

    # Prompt baseline results
    baseline_all = []
    if baselines_dir.exists():
        print(f"\nReading prompt baselines from {baselines_dir}")
        for method in ["zero_shot", "few_shot", "tot_style"]:
            baseline_all.extend(baseline_metrics(str(baselines_dir), method, splits))
    else:
        print(f"WARNING: {baselines_dir} not found")

    if baseline_all:
        print_baseline_table(baseline_all)

    print("\nDone.")


if __name__ == "__main__":
    main()
