from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot success-rate bars.")
    parser.add_argument("--metrics", default="results/eval/metrics.json")
    parser.add_argument("--output", default="results/figures/success_rate.png")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", "results/.matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "results/.cache")

    import matplotlib.pyplot as plt

    with Path(args.metrics).open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    labels = [Path(k).stem for k in metrics]
    values = [v["success_rate"] for v in metrics.values()]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=["#2f6f9f", "#c77d2b", "#3a8f6b"][: len(labels)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success rate")
    ax.set_title("24 Game Evaluation")
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    print(f"wrote figure to {args.output}")


if __name__ == "__main__":
    main()
