"""Independently audit the CSV statistics and optionally replay one layout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def paired_values(record, protocol, evaluation, sensitivity, acquisition):
    """One paired difference per layout; deployment rows are not independent."""
    side = int(record["side"])
    family = record["family"]
    proposed, comparator = record["comparison"].split("-")
    banks = protocol["banks"][str(side)]
    if family == "acquisition":
        budget, count = int(record["source_budget"]), int(record["deployments"])
        return np.array([
            (acquisition.loc[(side, entry["seed"], budget, count), proposed]
             - acquisition.loc[(side, entry["seed"], budget, count), comparator]) / count
            for entry in banks["amortization"]
        ])
    regimes = (protocol["standard"] if record["regime"] == "standard"
               else [record["regime"]])
    column = (f"goals_{int(record['horizon'])}" if family == "horizons"
              else "goals_at_horizon")
    proposed_table = sensitivity if family == "sensitivity" else evaluation
    return np.array([
        np.mean([
            proposed_table.loc[(side, entry["seed"], regime, proposed), column]
            - evaluation.loc[(side, entry["seed"], regime, comparator), column]
            for regime in regimes
        ])
        for entry in banks["evaluation"]
    ])


def paired_statistics(values):
    """Calculate nominal t and percentile bootstrap intervals and exact sign test."""
    count = len(values)
    mean = values.mean()
    standard_error = values.std(ddof=1) / np.sqrt(count)
    half_width = stats.t.ppf(.975, count - 1) * standard_error
    probability = (2 * stats.t.sf(abs(mean / standard_error), count - 1)
                   if standard_error else float(mean == 0))
    wins = int((values > 0).sum())
    losses = int((values < 0).sum())
    indices = np.random.default_rng(72831).integers(count, size=(10000, count))
    low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return {
        "n": count, "mean": mean, "lower_95": mean - half_width,
        "upper_95": mean + half_width, "p": probability,
        "wins": wins, "losses": losses, "ties": count - wins - losses,
        "bootstrap_low": low, "bootstrap_high": high,
        "sign_p": stats.binomtest(wins, wins + losses).pvalue if wins + losses else 1.,
    }


def verify_contrast_keys(summary, protocol, selected):
    """Reject missing, duplicate or unexpected comparisons before inference."""
    fields = ("side", "family", "comparison", "regime", "horizon",
              "source_budget", "deployments")
    expected = set()

    def add(side, family, comparison, regime="", horizon=0, budget=0, deployments=0):
        expected.add((side, family, comparison, regime, horizon, budget, deployments))

    for side_text, settings in protocol["settings"].items():
        side = int(side_text)
        horizon = settings["horizon"]
        source = settings["source"]
        add(side, "primary", "calibrated-direct", "standard", horizon)
        for comparator in ("q_learning", "dyna", "adapted", "identical",
                           "matched_work", "same_pilot", "frozen", "raw"):
            add(side, "mechanism", f"calibrated-{comparator}", "standard", horizon)
        for method in ("calibrated", "adapted"):
            for regime in protocol["regimes"]:
                add(side, "regimes", f"{method}-direct", regime, horizon)
            for point in (horizon // 4, horizon // 2, horizon, 2 * horizon, 4 * horizon):
                add(side, "horizons", f"{method}-direct", "standard", point)

        config = selected[side_text]["calibrated"]["config"]
        perturbations = {
            f"pilot_{pilot}": source for pilot in protocol["pilot_base"]
            if pilot * side * side // 16 != config["pilot"]
        }
        perturbations.update({
            f"mass_{mass}": source for mass in protocol["masses"]
            if mass != config["mass"]
        })
        perturbations.update({
            "source_1_4": source // 4,
            "source_4_1": 4 * source,
            "source_16_1": 16 * source,
        })
        for name, budget in perturbations.items():
            for comparator in ("calibrated", "direct"):
                add(side, "sensitivity", f"{name}-{comparator}", "standard", horizon, budget)
        for multiplier in protocol["source_multipliers"]:
            for count in protocol["deployment_counts"]:
                for comparator in ("restart_even", "restart_first", "continual"):
                    add(side, "acquisition", f"transfer-{comparator}",
                        budget=source * multiplier, deployments=count)

    observed = summary[list(fields)].fillna({
        "regime": "", "horizon": 0, "source_budget": 0, "deployments": 0,
    })
    keys = set(observed.itertuples(index=False, name=None))
    if len(observed) != len(expected) or keys != expected:
        raise ValueError("Missing, duplicated or unexpected statistical contrasts")


def verify_statistics(directory):
    """Read only: neither this audit nor its replay modifies the archived results."""
    protocol = json.loads((directory / "protocol.json").read_text())
    if protocol["smoke"]:
        raise ValueError("Expected the completed full campaign, not a smoke run")
    summary = pd.read_csv(directory / "summary.csv")
    selected = json.loads((directory / "adapted.json").read_text())
    verify_contrast_keys(summary, protocol, selected)
    index = ["side", "seed", "regime", "arm"]
    evaluation = pd.read_csv(directory / "evaluate.csv").set_index(index, verify_integrity=True)
    sensitivity = pd.read_csv(directory / "sensitivity.csv").set_index(index, verify_integrity=True)
    allocation = pd.read_csv(directory / "amortize.csv")
    acquisition = allocation.groupby(
        ["side", "seed", "source_budget", "deployments", "arm"]
    ).goals.sum().unstack()
    computed = pd.DataFrame([
        paired_statistics(paired_values(record, protocol, evaluation, sensitivity, acquisition))
        for record in summary.to_dict("records")
    ])
    computed["holm_p"] = 0.0
    for indices in summary.groupby("family").groups.values():
        order = computed.loc[indices, "p"].sort_values().index
        probabilities = computed.loc[order, "p"].to_numpy()
        adjusted = np.minimum(1.0, np.maximum.accumulate(
            probabilities * np.arange(len(order), 0, -1)
        ))
        computed.loc[order, "holm_p"] = adjusted
    expected = summary[computed.columns]
    np.testing.assert_allclose(computed, expected, rtol=1e-10, atol=1e-12)
    print(f"{len(summary)} independent contrasts verified; maximum absolute error "
          f"{(computed - expected).abs().to_numpy().max():.3g}")

    performance = pd.read_csv(directory / "performance.csv")
    group_columns = ["side", "regime", "arm"]
    grouped = evaluation.reset_index().groupby(group_columns)
    independently_computed = grouped.agg(
        mean_goals=("goals_at_horizon", "mean"),
        zero_goal_fraction=("goals_at_horizon", lambda values: (values == 0).mean()),
        mean_planning_calls_at_horizon=("planning_calls_at_horizon", "mean"),
        exact_dominant_mapping_fraction=("exact_dominant_mapping", "mean"),
    ).sort_index()
    archived = performance.set_index(group_columns, verify_integrity=True).sort_index()
    if not archived.index.equals(independently_computed.index):
        raise ValueError("Performance summary keys differ")
    np.testing.assert_allclose(
        independently_computed, archived[independently_computed.columns],
        rtol=1e-10, atol=1e-12, equal_nan=True,
    )
    print(f"{len(archived)} independent performance summaries verified")


def replay_layout(directory, side):
    """Execute the first full archived evaluation case, ignoring elapsed times."""
    from run import checked_shard, read_json, standard_rows
    from provenance import result_protocol

    protocol = result_protocol(directory)
    selection = read_json(directory / "adapted.json")
    entry = protocol["banks"][str(side)]["evaluation"][0]
    expected = checked_shard(directory, "evaluate", side, entry, protocol, selection)
    observed = standard_rows("evaluate", side, entry, protocol, selection)

    def scientific_fields(row):
        return {key: value for key, value in row.items()
                if key not in ("wall_ns", "cpu_ns")}

    if list(map(scientific_fields, expected)) != list(map(scientific_fields, observed)):
        raise ValueError("Evaluation replay differs from the archive")
    print(f"{len(observed)} evaluation rows replayed exactly (excluding timings); "
          f"size {side}, seed {entry['seed']}")


def replay_primary_budget(directory, side):
    """Replay both primary learners at T on the first layout and regime."""
    from provenance import result_protocol
    from run import (
        read_json, checked_shard, outcome_slots, physical_kernel, collect,
        rng, target_case, run_agent, evaluation_config,
    )

    protocol = result_protocol(directory)
    selection = read_json(directory / "adapted.json")
    entry = protocol["banks"][str(side)]["evaluation"][0]
    records = checked_shard(directory, "evaluate", side, entry, protocol, selection)
    settings = protocol["settings"][str(side)]
    horizon = settings["horizon"]
    slots = outcome_slots(side)
    source_log = collect(
        physical_kernel(entry["layout"], .8, slots), slots,
        rng(entry["seed"], 10).random((settings["source"], 2)),
        settings["episode_limit"],
    )
    regime = protocol["standard"][0]
    stream = 100 + list(protocol["regimes"]).index(regime)
    probabilities, tape, _ = target_case(
        entry, slots, regime, protocol, horizon, stream
    )
    for arm in ("calibrated", "direct"):
        config = evaluation_config(selection, side, arm)
        result, goals, _ = run_agent(
            probabilities, slots, tape, source_log, settings, config, arm
        )
        record = next(row for row in records
                      if row["arm"] == arm and row["regime"] == regime)
        for point in (horizon // 4, horizon // 2, horizon):
            if int(goals[point]) != record[f"goals_{point}"]:
                raise ValueError(f"Primary replay checkpoint differs: {arm}, {point}")
        if result["planning_calls"] != record["planning_calls_at_horizon"]:
            raise ValueError(f"Primary replay planning work differs: {arm}")
        print(f"{side}×{side}, {regime}, {arm}: three checkpoints and planning work matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--replay-side", type=int, choices=(4, 8, 16))
    parser.add_argument("--replay-primary-side", type=int, choices=(4, 8, 16))
    args = parser.parse_args()
    verify_statistics(args.results)
    if args.replay_side is not None:
        replay_layout(args.results, args.replay_side)
    if args.replay_primary_side is not None:
        replay_primary_budget(args.results, args.replay_primary_side)
