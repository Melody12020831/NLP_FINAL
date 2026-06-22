"""Generate Task 5 tables and figures from stored evaluation outputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd

from evaluation.aggregate_results import (
    audit_sources,
    build_main_results,
    load_appendix_results,
    load_bestof_curves,
    load_bestof_metrics,
    load_prompt_baselines,
    parse_reward_metrics,
)
from evaluation.common import (
    FULL_CURVE_APPENDIX_DIRS,
    MAIN_RESULT_DIRS,
    NS,
    ROOT,
    SPLITS,
    ERROR_ORDER,
    save_table,
    write_json,
)
from evaluation.error_analysis import collect_error_stats, export_error_cases


def setup_matplotlib(out_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(out_dir / ".cache"))


def plot_pass_at_n(curves: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    colors = {"Base Qwen": "#2f6f9f", "GRPO v4": "#2a9d63"}
    for ax, split in zip(axes, SPLITS, strict=True):
        split_df = curves[(curves["role"] == "main") & (curves["split"] == split)]
        for model in MAIN_RESULT_DIRS:
            model_df = split_df[split_df["model"] == model].sort_values("n")
            ax.plot(
                model_df["n"],
                model_df["pass_at_n"],
                marker="o",
                linewidth=2,
                color=colors[model],
                label=model,
            )
        ax.set_title(split)
        ax.set_xticks(NS)
        ax.set_xlabel("N")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("pass@N")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axes[-1].legend(frameon=False, loc="lower right")
    fig.suptitle("Verifier-guided Best-of-N performance", y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "pass_at_n_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_bar(
    prompt_df: pd.DataFrame,
    main_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    rows: list[dict[str, Any]] = []
    for _, row in prompt_df.iterrows():
        rows.append(
            {"split": row["split"], "method": row["method"], "accuracy": row["accuracy"]}
        )
    for _, row in main_df.iterrows():
        for n in [1, 32]:
            rows.append(
                {
                    "split": row["split"],
                    "method": f"{row['model']} N={n}",
                    "accuracy": row[f"pass@{n}"],
                }
            )
    df = pd.DataFrame(rows)
    methods = [
        "Zero-shot",
        "Few-shot CoT",
        "ToT-style prompt",
        "Base Qwen N=1",
        "Base Qwen N=32",
        "GRPO v4 N=1",
        "GRPO v4 N=32",
    ]
    colors = [
        "#7c8798",
        "#8e6c8a",
        "#c97833",
        "#8fb7d5",
        "#2f6f9f",
        "#90c987",
        "#2a9d63",
    ]
    x = np.arange(len(SPLITS))
    width = 0.105
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for idx, (method, color) in enumerate(zip(methods, colors, strict=True)):
        values = [
            float(df[(df["split"] == split) & (df["method"] == method)]["accuracy"].iloc[0])
            for split in SPLITS
        ]
        ax.bar(x + (idx - 3) * width, values, width=width, label=method, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS)
    ax.set_ylabel("Accuracy / pass rate")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylim(0, max(0.40, df["accuracy"].max() * 1.25))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title("Prompt baselines vs verifier-guided Best-of-N")
    fig.tight_layout()
    fig.savefig(fig_dir / "accuracy_bar.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(error_df: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    agg = (
        error_df.groupby(["model", "n", "error_type"], as_index=False)["count"]
        .sum()
        .query("count > 0")
    )
    bars = [
        ("Base Qwen", 1),
        ("Base Qwen", 32),
        ("GRPO v4", 1),
        ("GRPO v4", 32),
    ]
    colors = {
        "missing_answer": "#b8b8b8",
        "multiple_answers": "#8e6c8a",
        "illegal_chars": "#d07a39",
        "number_mismatch": "#b6a136",
        "division_by_zero": "#cc5c5c",
        "execution_error": "#6a93b8",
        "arithmetic_error": "#2f6f9f",
        "other": "#4d4d4d",
    }
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x_labels = [f"{model}\nN={n}" for model, n in bars]
    bottoms = [0.0] * len(bars)
    for error_type in ERROR_ORDER:
        values = []
        for model, n in bars:
            total = agg[(agg["model"] == model) & (agg["n"] == n)]["count"].sum()
            count = agg[
                (agg["model"] == model)
                & (agg["n"] == n)
                & (agg["error_type"] == error_type)
            ]["count"].sum()
            values.append(count / total if total else 0.0)
        if not any(values):
            continue
        ax.bar(
            x_labels,
            values,
            bottom=bottoms,
            label=error_type,
            color=colors[error_type],
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values, strict=True)]
    ax.set_ylabel("Share of failures")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1)
    ax.set_title("Selected-answer error type distribution")
    ax.legend(ncol=2, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "error_type_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_reward_curve(reward_df: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(
        reward_df["step"],
        reward_df["reward"],
        color="#2f6f9f",
        linewidth=2,
        label="total reward",
    )
    if reward_df["exact_24_reward"].notna().any():
        ax.plot(
            reward_df["step"],
            reward_df["exact_24_reward"],
            color="#c97833",
            linewidth=1.7,
            label="exact-24 component",
        )
    if reward_df["number_usage_reward"].notna().any():
        ax.plot(
            reward_df["step"],
            reward_df["number_usage_reward"],
            color="#2a9d63",
            linewidth=1.4,
            alpha=0.8,
            label="number-use component",
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Reward")
    ax.set_title("GRPO training reward metrics")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "reward_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_figures(
    curves: pd.DataFrame,
    prompt_df: pd.DataFrame,
    main_df: pd.DataFrame,
    error_df: pd.DataFrame,
    reward_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib(out_dir)
    plot_pass_at_n(curves, fig_dir)
    plot_accuracy_bar(prompt_df, main_df, fig_dir)
    plot_error_distribution(error_df, fig_dir)
    if not reward_df.empty:
        plot_reward_curve(reward_df, fig_dir)


def write_artifact_tables(
    tables_dir: Path,
    main_results: pd.DataFrame,
    main_metrics: pd.DataFrame,
    prompt_df: pd.DataFrame,
    error_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    appendix_df: pd.DataFrame,
    all_curves: pd.DataFrame,
    reward_df: pd.DataFrame,
) -> None:
    save_table(
        main_results,
        "main_results",
        tables_dir,
        [
            "method",
            "model",
            "split",
            "total",
            "pass@1",
            "pass@4",
            "pass@8",
            "pass@16",
            "pass@32",
            "valid_expr@32",
            "format@32",
            "mean_reward@32",
        ],
        {
            "total": "int",
            "pass@1": "pct",
            "pass@4": "pct",
            "pass@8": "pct",
            "pass@16": "pct",
            "pass@32": "pct",
            "valid_expr@32": "pct1",
            "format@32": "pct1",
            "mean_reward@32": "float2",
        },
    )
    save_table(
        main_metrics.sort_values(["model", "split", "n"]),
        "main_results_long",
        tables_dir,
        [
            "method",
            "model",
            "split",
            "n",
            "total",
            "pass_at_n",
            "valid_expr_rate",
            "format_rate",
            "mean_reward",
        ],
        {
            "pass_at_n": "pct",
            "valid_expr_rate": "pct1",
            "format_rate": "pct1",
            "mean_reward": "float2",
        },
    )
    save_table(
        prompt_df,
        "prompt_baselines",
        tables_dir,
        [
            "method",
            "model",
            "split",
            "samples",
            "correct",
            "accuracy",
            "valid_expr_rate",
            "top_errors",
        ],
        {
            "accuracy": "pct",
            "valid_expr_rate": "pct1",
            "samples": "int",
            "correct": "int",
        },
    )
    save_table(
        error_df,
        "error_type_stats",
        tables_dir,
        [
            "model",
            "split",
            "n",
            "error_type",
            "count",
            "failure_percent",
            "total_percent",
            "total",
            "correct",
            "failures",
        ],
        {
            "failure_percent": "pct",
            "total_percent": "pct",
            "count": "int",
            "total": "int",
            "correct": "int",
            "failures": "int",
        },
    )
    if not diagnostics_df.empty:
        save_table(
            diagnostics_df,
            "failure_diagnostics",
            tables_dir,
            [
                "model",
                "split",
                "n",
                "failures",
                "avg_valid_candidates",
                "avg_correct_candidates",
                "failures_with_valid_candidate",
                "two_digit_inputs",
                "repeated_number_inputs",
                "failures_with_division_attempt",
                "top_selected_wrong_values",
            ],
            {
                "avg_valid_candidates": "float2",
                "avg_correct_candidates": "float2",
                "failures": "int",
            },
        )
    if not appendix_df.empty:
        save_table(
            appendix_df,
            "ablation_appendix",
            tables_dir,
            [
                "model",
                "source_dir",
                "split",
                "n",
                "total",
                "pass_at_n",
                "valid_expr_rate",
                "format_rate",
                "mean_reward",
            ],
            {
                "pass_at_n": "pct",
                "valid_expr_rate": "pct1",
                "format_rate": "pct1",
                "mean_reward": "float2",
            },
        )
    if not all_curves.empty:
        save_table(
            all_curves,
            "bestof_curves_long",
            tables_dir,
            [
                "role",
                "model",
                "source_dir",
                "split",
                "n",
                "pass_at_n",
                "valid_expr_rate",
                "format_rate",
                "mean_reward",
            ],
            {
                "pass_at_n": "pct",
                "valid_expr_rate": "pct1",
                "format_rate": "pct1",
                "mean_reward": "float2",
            },
        )
    if not reward_df.empty:
        save_table(
            reward_df,
            "training_reward_curve",
            tables_dir,
            [
                "step",
                "epoch",
                "reward",
                "reward_std",
                "exact_24_reward",
                "number_usage_reward",
                "kl",
                "source_file",
            ],
            {
                "reward": "float4",
                "reward_std": "float4",
                "exact_24_reward": "float4",
                "number_usage_reward": "float4",
                "kl": "float4",
            },
        )


def generate_task5_artifacts(
    outputs_dir: Path,
    results_dir: Path,
    out_dir: Path,
    skip_plots: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tables_dir = out_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    missing = audit_sources(outputs_dir, out_dir)
    if missing:
        raise FileNotFoundError(
            "Missing required Task 5 source files:\n" + "\n".join(missing)
        )

    eval_root = outputs_dir / "eval"
    main_metrics = load_bestof_metrics(eval_root, MAIN_RESULT_DIRS, "main", required=True)
    main_curves = load_bestof_curves(eval_root, MAIN_RESULT_DIRS, "main", required=True)
    main_results = build_main_results(main_metrics)
    prompt_df = load_prompt_baselines(outputs_dir / "baselines")
    error_df, diagnostics_df = collect_error_stats(outputs_dir)
    error_case_count = export_error_cases(outputs_dir)
    appendix_df = load_appendix_results(eval_root)
    all_curves = pd.concat(
        [
            main_curves,
            load_bestof_curves(
                eval_root, FULL_CURVE_APPENDIX_DIRS, "appendix", required=False
            ),
        ],
        ignore_index=True,
    )
    reward_df, reward_source = parse_reward_metrics(results_dir)

    write_artifact_tables(
        tables_dir=tables_dir,
        main_results=main_results,
        main_metrics=main_metrics,
        prompt_df=prompt_df,
        error_df=error_df,
        diagnostics_df=diagnostics_df,
        appendix_df=appendix_df,
        all_curves=all_curves,
        reward_df=reward_df,
    )

    if reward_df.empty:
        note = (
            "# Reward Curve\n\n"
            "No `reward_curve.png` was generated because no parseable reward metrics "
            f"were found. Parser status: {reward_source}\n"
        )
        (out_dir / "reward_curve_note.md").write_text(note, encoding="utf-8")

    if not skip_plots:
        make_figures(all_curves, prompt_df, main_results, error_df, reward_df, out_dir)

    manifest = {
        "output_dir": str(out_dir),
        "primary_sources": {
            "base_qwen_bestof": str(outputs_dir / "eval" / MAIN_RESULT_DIRS["Base Qwen"]),
            "grpo_v4_bestof": str(outputs_dir / "eval" / MAIN_RESULT_DIRS["GRPO v4"]),
            "prompt_baselines": str(outputs_dir / "baselines"),
        },
        "reward_curve": {
            "generated": bool(not reward_df.empty and not skip_plots),
            "source": reward_source,
            "num_rows": int(len(reward_df)),
            "figure": str(out_dir / "figures" / "reward_curve.png")
            if not reward_df.empty and not skip_plots
            else None,
        },
        "error_cases": {
            "path": str(outputs_dir / "error_cases.jsonl"),
            "num_rows": error_case_count,
        },
        "figures": [
            str(out_dir / "figures" / "pass_at_n_curve.png"),
            str(out_dir / "figures" / "accuracy_bar.png"),
            str(out_dir / "figures" / "error_type_distribution.png"),
        ]
        + (
            [str(out_dir / "figures" / "reward_curve.png")]
            if not reward_df.empty and not skip_plots
            else []
        ),
        "tables": sorted(str(path) for path in tables_dir.glob("*")),
    }
    write_json(out_dir / "manifest.json", manifest)
    return main_results, prompt_df, error_df, reward_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "task5"))
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    main_results, prompt_df, error_df, reward_df = generate_task5_artifacts(
        outputs_dir=Path(args.outputs_dir),
        results_dir=Path(args.results_dir),
        out_dir=out_dir,
        skip_plots=args.skip_plots,
    )
    print(f"Wrote Task 5 artifacts to {out_dir}")
    print(
        f"Main rows: {len(main_results)}; "
        f"prompt rows: {len(prompt_df)}; error rows: {len(error_df)}"
    )
    if reward_df.empty:
        print("Reward curve skipped: No parseable reward metrics found.")
    else:
        source = reward_df["source_file"].iloc[0]
        print(f"Reward curve source: {source} ({len(reward_df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
