"""Create descriptive figures from a completed unified campaign."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def interval_plot(frame, labels, output, title):
    fig, ax = plt.subplots(figsize=(8, max(3, .42 * len(frame) + 1.4)))
    y = list(range(len(frame)))
    ax.errorbar(frame["mean"], y,
                xerr=[frame["mean"] - frame["lower_95"],
                      frame["upper_95"] - frame["mean"]],
                fmt="o", capsize=3)
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired additional goals (nominal 95% interval)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main(results, figures=None):
    protocol = json.loads((results / "protocol.json").read_text())
    if protocol["smoke"]:
        raise ValueError("Smoke results are not scientific evidence")
    summary = pd.read_csv(results / "summary.csv")
    performance = pd.read_csv(results / "performance.csv")
    figures = figures or (Path(__file__).resolve().parent / "reproduced_figures")
    if figures.resolve().is_relative_to(results.resolve()):
        raise ValueError("Place generated figures outside the archived results")
    figures.mkdir(parents=True, exist_ok=True)
    primary = summary[summary.family == "primary"].sort_values("side")
    interval_plot(primary, [f"{s}×{s}" for s in primary.side], figures / "primary.png",
                  "Matched calibration versus target-only RL")
    for side in sorted(summary.side.unique()):
        frame = summary[(summary.side == side) & (summary.family == "regimes")
                        & (summary.comparison == "calibrated-direct")]
        interval_plot(frame, frame.regime, figures / f"stress_{side}.png",
                      f"{side}×{side}: structural conditions")
        frame = summary[(summary.side == side) & (summary.family == "horizons")
                        & (summary.comparison == "calibrated-direct")].sort_values("horizon")
        interval_plot(frame, frame.horizon.astype(int).astype(str),
                      figures / f"horizons_{side}.png", f"{side}×{side}: target horizon")
        frame = summary[(summary.side == side) & (summary.family == "acquisition")]
        fig, ax = plt.subplots(figsize=(8, 5))
        for (budget, comparison), group in frame.groupby(["source_budget", "comparison"]):
            group = group.sort_values("deployments")
            ax.plot(group.deployments, group["mean"], marker="o",
                    label=f"{int(budget)} / {comparison.removeprefix('transfer-')}")
        ax.axhline(0, color="gray", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Deployments")
        ax.set_ylabel("Additional target goals per deployment")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / f"acquisition_{side}.png", dpi=160)
        plt.close(fig)
    print(f"Figures: {figures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.results, args.output)
