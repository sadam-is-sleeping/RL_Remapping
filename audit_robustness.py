"""Exploratory robustness checks on the completed unified dataset.

No new model selection or training is performed by this script. The sign and
signed-rank tests address different nulls than the primary mean-based t test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def holm_adjust(probabilities):
    probabilities = np.asarray(probabilities)
    order = np.argsort(probabilities)
    adjusted = np.empty_like(probabilities)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        probabilities[order] * np.arange(len(order), 0, -1)
    ))
    return adjusted


def primary_robustness(evaluation, protocol):
    rows = []
    for side in (4, 8, 16):
        records = evaluation[
            (evaluation.side == side) & evaluation.regime.isin(protocol["standard"])
        ]
        paired = records.pivot(index=["seed", "regime"], columns="arm",
                               values="goals_at_horizon")
        differences = (paired.calibrated - paired.direct).groupby("seed").mean().to_numpy()
        if len(differences) != len(protocol["banks"][str(side)]["evaluation"]):
            raise ValueError("Incomplete layout pairs")

        # Removing one layout at a time tests sensitivity to individual layouts.
        leave_one_out = (differences.sum() - differences) / (len(differences) - 1)
        rows.append({
            "side": side,
            "mean": differences.mean(),
            "median": np.median(differences),
            "trimmed_mean_10pct": stats.trim_mean(differences, .1),
            "p10": np.quantile(differences, .1),
            "p90": np.quantile(differences, .9),
            "min": differences.min(),
            "max": differences.max(),
            "loo_min": leave_one_out.min(),
            "loo_max": leave_one_out.max(),
            "sign_p": stats.binomtest(int((differences > 0).sum()),
                                     int((differences != 0).sum())).pvalue,
            "wilcoxon_p": stats.wilcoxon(differences).pvalue,
        })
    results = pd.DataFrame(rows)
    for column in ("sign_p", "wilcoxon_p"):
        results[column + "_holm"] = holm_adjust(results[column])
    return results


def check_invariants(acquisition, timing):
    """One-deployment reuse must equal a restart; timing cannot alter goals."""
    single = acquisition[acquisition.deployments == 1].pivot(
        index=["side", "seed", "source_budget", "deployment"], columns="arm",
        values="goals",
    )
    if not ((single.continual == single.restart_even).all()
            and (single.restart_first == single.restart_even).all()):
        raise ValueError("One-deployment acquisition strategies disagree")
    if not (timing.groupby(["side", "seed", "arm"]).goals.nunique() == 1).all():
        raise ValueError("Timing repetitions changed deterministic outcomes")
    if (timing[["cpu_ns", "wall_ns"]] < 0).any().any():
        raise ValueError("Negative timing")
    print(f"{len(single)} one-deployment groups and {len(timing)} timing rows validated.")


def main(results, output=None):
    protocol = json.loads((results / "protocol.json").read_text())
    if protocol["smoke"]:
        raise ValueError("Expected complete scientific campaign")
    evaluation = pd.read_csv(results / "evaluate.csv")
    acquisition = pd.read_csv(results / "amortize.csv")
    timing = pd.read_csv(results / "timing.csv")
    check_invariants(acquisition, timing)
    robustness = primary_robustness(evaluation, protocol)
    print(robustness.to_string(index=False))
    if output is not None:
        if output.resolve().is_relative_to(results.resolve()):
            raise ValueError("Write derived results outside the immutable archive")
        output.parent.mkdir(parents=True, exist_ok=True)
        robustness.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.results, args.output)
