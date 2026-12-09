"""Run one frozen, resumable campaign for all navigation sizes."""
import os

# Prevent oversubscription when running many independent layout workers.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import stats

from src.environment import outcome_slots, physical_kernel, apply_channel, collect
from src.calibration import fit_prior
from src.agents import rollout, td_rollout, trace_to_log

ROOT = Path(__file__).resolve().parent
MODEL_ARMS = ("calibrated", "direct")
TD_ARMS = ("q_learning", "dyna")
EVAL_ARMS = (*MODEL_ARMS, *TD_ARMS, "adapted", "identical", "matched_work",
             "same_pilot", "frozen", "raw", "informed")
LONG_ARMS = ("calibrated", "direct", "adapted", "identical", "same_pilot")
ACQUISITION_ARMS = ("transfer", "restart_even", "restart_first", "continual")


# ---------------------------------------------------------------------------
# Protocol, deterministic random streams and serialization
# ---------------------------------------------------------------------------


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng(seed, stream, deployment=0):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, deployment]))


def bound_protocol(smoke=False):
    """Bind immutable scientific settings to the exact executable source."""
    protocol = read_json(ROOT / "protocol.json")
    protocol["smoke"] = smoke
    if smoke:
        protocol["model_grid"] = protocol["model_grid"][:2]
        protocol["td_grid"] = protocol["td_grid"][:2]
        protocol["pilot_base"] = [8, 16]
        protocol["masses"] = [1, 10]
        protocol["deployment_counts"] = [1, 2]
        for side, banks in protocol["banks"].items():
            for name in banks:
                banks[name] = banks[name][:2]
            scale = int(side) ** 2 // 16
            protocol["settings"][side].update(
                horizon=100 * scale, pilot=8 * scale, source=32 * scale, sweeps=3
            )
    for side, banks in protocol["banks"].items():
        records = banks["development"] + banks["evaluation"]
        if len({r["layout"] for r in records}) != len(records):
            raise ValueError("Duplicate layout in development/evaluation")
        if banks["amortization"] != banks["evaluation"][:len(banks["amortization"])]:
            raise ValueError("Unexpected amortization bank")
        if banks["timing"] != banks["evaluation"][:len(banks["timing"])]:
            raise ValueError("Unexpected timing bank")
    paths = [ROOT / "run.py", *sorted((ROOT / "src").glob("*.py"))]
    protocol["code_sha256"] = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}
    return protocol


# ---------------------------------------------------------------------------
# Simulator and agent dispatch
# ---------------------------------------------------------------------------


def target_case(entry, slots, regime, protocol, length, stream, deployment=0):
    """Simulator truth is generated here, never passed to calibration."""
    noise, success = protocol["regimes"][regime]
    random_generator = rng(entry["seed"], stream, deployment)
    permutation = random_generator.permutation(4)
    if np.array_equal(permutation, np.arange(4)):
        permutation = np.roll(permutation, 1)
    if regime == "identity":
        permutation = np.arange(4)
    if regime == "many_to_one":
        permutation[1] = permutation[0]
    channel = (1 - noise) * np.eye(4)[permutation] + noise / 4
    if regime == "structured":
        channel = .75 * np.eye(4)[permutation] + .25 * np.eye(4)[np.roll(permutation, 1)]
    probabilities = apply_channel(physical_kernel(entry["layout"], success, slots), channel)
    tape = random_generator.random((length, 17))
    return probabilities, tape, channel


def model_config(protocol, side, values, pilot=None, mass=None):
    settings = protocol["settings"][str(side)]
    return {
        "exploration": values[0], "bonus": values[1],
        "interval": values[2] * (side * side // 16),
        "pilot": settings["pilot"] if pilot is None else pilot,
        "mass": settings["mass"] if mass is None else mass,
    }


def td_config(values):
    return dict(exploration=values[0], learning_rate=values[1], initial_q=values[2])


def run_agent(probabilities, slots, tape, source_log, settings, config, arm,
              fixed_calls=0):
    """Return cumulative rewards, trace, and measured work.

    Timing excludes simulator construction and source collection. The informed
    arm is explicitly privileged; no other arm reads probabilities except
    through the simulation of observations.
    """
    started_wall = time.perf_counter_ns()
    started_cpu = time.process_time_ns()
    fitted_channel = None
    pilot_length = 0
    prior_counts = np.zeros_like(probabilities)
    pilot_log = np.empty((0, 3), dtype=np.int64)

    if arm in TD_ARMS:
        cumulative_goals, dyna_updates, trace = td_rollout(
            probabilities, slots, tape, config["exploration"],
            config["learning_rate"], config["initial_q"], settings["discount"],
            settings["episode_limit"], arm == "dyna",
        )
        planning_calls = 0
    else:
        if arm in ("calibrated", "adapted", "same_pilot", "frozen", "raw"):
            pilot_length = config["pilot"]
            pilot_log = collect(probabilities, slots, tape[:pilot_length], settings["episode_limit"])
            if arm != "same_pilot":
                prior_counts, fitted_channel = fit_prior(source_log, pilot_log, slots, config["mass"],
                                          align=arm != "raw")
            if arm == "frozen":
                fixed_calls = 1
        if arm == "informed":
            prior_counts = probabilities * 1e12
            fixed_calls = 1
        bonus = 0.0 if arm == "informed" else config["bonus"]
        cumulative_goals, planning_calls, trace = rollout(
            probabilities, slots, tape, pilot_log, prior_counts, config["exploration"],
            bonus, config["interval"], settings["discount"], settings["sweeps"],
            settings["episode_limit"], fixed_calls,
        )
        dyna_updates = 0

    result = {
        "goals": int(cumulative_goals[-1]), "target_steps": len(tape), "pilot_steps": pilot_length,
        "planning_calls": int(planning_calls), "bellman_sweeps": int(planning_calls * settings["sweeps"]),
        "bellman_row_updates": int(planning_calls * settings["sweeps"] * len(slots) * 4),
        "dyna_updates": int(dyna_updates),
        "cpu_ns": time.process_time_ns() - started_cpu,
        "wall_ns": time.perf_counter_ns() - started_wall,
        "configuration": config,
    }
    if fitted_channel is not None:
        result["fitted_dominant_actions"] = fitted_channel.argmax(axis=1).tolist()
    return result, cumulative_goals, trace


# ---------------------------------------------------------------------------
# Development and held-out experiments
# ---------------------------------------------------------------------------


def candidates(stage, protocol, side, selection):
    """All configurations are declared before held-out evaluation."""
    if stage == "develop":
        for arm in (*MODEL_ARMS, *TD_ARMS):
            grid = protocol["model_grid"] if arm in MODEL_ARMS else protocol["td_grid"]
            for index, values in enumerate(grid):
                yield arm, index, (model_config(protocol, side, values)
                                   if arm in MODEL_ARMS else td_config(values))
    elif stage == "adapt":
        fixed = selection[str(side)]["calibrated"]["config"]
        for index, (pilot, mass) in enumerate(
            (p, m) for p in protocol["pilot_base"] for m in protocol["masses"]
        ):
            yield "adapted", index, {**fixed, "pilot": pilot * side * side // 16, "mass": mass}


def evaluation_config(selection, side, arm):
    method = arm if arm in (*MODEL_ARMS, *TD_ARMS, "adapted") else "calibrated"
    return selection[str(side)][method]["config"]


def sensitivity_candidates(protocol, side, selection):
    """One-factor perturbations of the frozen matched calibrated configuration."""
    fixed = evaluation_config(selection, side, "calibrated")
    scale = side * side // 16
    base_source = protocol["settings"][str(side)]["source"]
    for pilot in protocol["pilot_base"]:
        if pilot * scale != fixed["pilot"]:
            yield f"pilot_{pilot}", {**fixed, "pilot": pilot * scale}, base_source
    for mass in protocol["masses"]:
        if mass != fixed["mass"]:
            yield f"mass_{mass}", {**fixed, "mass": mass}, base_source
    for numerator, denominator in ((1, 4), (4, 1), (16, 1)):
        budget = base_source * numerator // denominator
        yield f"source_{numerator}_{denominator}", fixed, budget


def sensitivity_rows(side, entry, protocol, selection):
    """Evaluate fixed one-factor perturbations without selecting on held-out data."""
    settings = protocol["settings"][str(side)]
    horizon = settings["horizon"]
    slots = outcome_slots(side)
    candidates_list = list(sensitivity_candidates(protocol, side, selection))
    maximum_source_budget = max(budget for _, _, budget in candidates_list)
    source_log = collect(
        physical_kernel(entry["layout"], .8, slots), slots,
        rng(entry["seed"], 10).random((maximum_source_budget, 2)), settings["episode_limit"]
    )
    rows = []
    for regime in protocol["standard"]:
        probabilities, tape, channel = target_case(
            entry, slots, regime, protocol, horizon, 100 + list(protocol["regimes"]).index(regime)
        )
        for name, config, budget in candidates_list:
            result, cumulative_goals, _ = run_agent(
                probabilities, slots, tape, source_log[:budget], settings, config, "calibrated"
            )
            result["goals_at_horizon"] = int(cumulative_goals[horizon])
            for point in checkpoints(horizon):
                if point <= horizon:
                    result[f"goals_{point}"] = int(cumulative_goals[point])
            result["exact_dominant_mapping"] = int(
                result["fitted_dominant_actions"] == channel.argmax(axis=1).tolist()
            )
            rows.append({"side": side, "seed": entry["seed"], "regime": regime,
                         "arm": name, "source_budget": budget, **result})
    return rows


def checkpoints(horizon):
    return (horizon // 4, horizon // 2, horizon, 2 * horizon, 4 * horizon)


def standard_rows(stage, side, entry, protocol, selection):
    settings = protocol["settings"][str(side)]
    horizon = settings["horizon"]
    slots = outcome_slots(side)
    source_log = collect(
        physical_kernel(entry["layout"], .8, slots), slots,
        rng(entry["seed"], 10).random((settings["source"], 2)), settings["episode_limit"]
    )
    regimes = protocol["standard"] if stage in ("develop", "adapt") else protocol["regimes"]
    rows = []
    for regime in regimes:
        maximum_horizon = 4 * horizon if stage == "evaluate" and regime in protocol["standard"] else horizon
        probabilities, tape, channel = target_case(
            entry, slots, regime, protocol, maximum_horizon, 100 + list(protocol["regimes"]).index(regime)
        )
        if stage in ("develop", "adapt"):
            configurations = candidates(stage, protocol, side, selection)
        else:
            configurations = ((arm, -1, evaluation_config(selection, side, arm)) for arm in EVAL_ARMS)
        calibrated_calls = 0
        for arm, config_index, config in configurations:
            run_length = maximum_horizon if stage == "evaluate" and arm in LONG_ARMS else horizon
            # Match planning work at the primary horizon, not the long horizon.
            fixed_calls = calibrated_calls if arm == "matched_work" else 0
            result, cumulative_goals, _ = run_agent(
                probabilities, slots, tape[:run_length], source_log, settings, config, arm, fixed_calls
            )
            if arm == "calibrated" and stage == "evaluate":
                elapsed = horizon - config["pilot"]
                calibrated_calls = (elapsed + config["interval"] - 1) // config["interval"]
            result["goals_at_horizon"] = int(cumulative_goals[horizon])
            result["planning_calls_at_horizon"] = (
                (horizon - result["pilot_steps"] + config["interval"] - 1) // config["interval"]
                if run_length > horizon else result["planning_calls"]
            )
            for point in checkpoints(horizon):
                if point <= run_length:
                    result[f"goals_{point}"] = int(cumulative_goals[point])
            if "fitted_dominant_actions" in result:
                result["exact_dominant_mapping"] = int(
                    result["fitted_dominant_actions"] == channel.argmax(axis=1).tolist()
                )
            rows.append({"side": side, "seed": entry["seed"], "regime": regime,
                         "arm": arm, "config_index": config_index, **result})
    return rows


# ---------------------------------------------------------------------------
# Repeated-deployment and timing experiments
# ---------------------------------------------------------------------------


def acquisition_rows(side, entry, protocol, selection):
    """Equal-total target allocations; source acquisition paid exactly once.

    The continual comparator buys no dedicated source log. It reuses at most
    the source-budget prefix of its previous target trace, then calibrates anew
    using its current target budget. Its first deployment is direct learning.
    """
    settings = protocol["settings"][str(side)]
    horizon = settings["horizon"]
    slots = outcome_slots(side)
    max_source = settings["source"] * max(protocol["source_multipliers"])
    source_log = collect(
        physical_kernel(entry["layout"], .8, slots), slots,
        rng(entry["seed"], 10).random((max_source, 2)), settings["episode_limit"]
    )
    cal_config = evaluation_config(selection, side, "calibrated")
    direct_config = evaluation_config(selection, side, "direct")
    max_deployments = max(protocol["deployment_counts"])
    deployment_cases = []
    for deployment in range(max_deployments):
        regime = protocol["standard"][int(rng(entry["seed"], 210, deployment).integers(
            len(protocol["standard"])))]
        probabilities, tape, _ = target_case(
            entry, slots, regime, protocol, horizon + max_source, 220, deployment
        )
        _, direct_goals, _ = run_agent(
            probabilities, slots, tape, source_log, settings, direct_config, "direct"
        )
        deployment_cases.append((probabilities, tape, direct_goals))

    rows = []
    for multiplier in protocol["source_multipliers"]:
        source_budget = settings["source"] * multiplier
        transfer_goals = []
        for probabilities, tape, _ in deployment_cases:
            result, _, _ = run_agent(
                probabilities, slots, tape[:horizon], source_log[:source_budget],
                settings, cal_config, "calibrated"
            )
            transfer_goals.append(result["goals"])

        for deployment_count in protocol["deployment_counts"]:
            previous_log = None
            for deployment in range(deployment_count):
                probabilities, tape, direct_goals = deployment_cases[deployment]
                even_extra = source_budget // deployment_count + int(deployment < source_budget % deployment_count)
                even_steps = horizon + even_extra
                first_steps = horizon + (source_budget if deployment == 0 else 0)
                agent_config = direct_config if previous_log is None else cal_config
                arm = "direct" if previous_log is None else "calibrated"
                result, _, trace = run_agent(
                    probabilities, slots, tape[:even_steps],
                    source_log[:0] if previous_log is None else previous_log,
                    settings, agent_config, arm
                )
                previous_log = trace_to_log(trace[:source_budget], slots)

                # Target goals only; dedicated source collection is charged in
                # the total budget and is not counted as a target success.
                for name, steps, goal_count in (
                    ("transfer", horizon, transfer_goals[deployment]),
                    ("restart_even", even_steps, direct_goals[even_steps]),
                    ("restart_first", first_steps, direct_goals[first_steps]),
                    ("continual", even_steps, result["goals"]),
                ):
                    rows.append({
                        "side": side, "seed": entry["seed"], "source_budget": source_budget,
                        "deployments": deployment_count, "deployment": deployment, "arm": name,
                        "target_steps": steps, "goals": int(goal_count),
                        "dedicated_source_steps": source_budget if name == "transfer" and deployment == 0 else 0,
                    })
    return rows


def timing_rows(side, entry, protocol, selection):
    """Sequential, warmed, alternating execution order; descriptive timings."""
    settings = protocol["settings"][str(side)]
    slots = outcome_slots(side)
    source_log = collect(
        physical_kernel(entry["layout"], .8, slots), slots,
        rng(entry["seed"], 10).random((settings["source"], 2)), settings["episode_limit"]
    )
    probabilities, tape, _ = target_case(
        entry, slots, "noise", protocol, settings["horizon"], 101
    )
    rows = []
    for repeat in range(4):
        for arm in (MODEL_ARMS if repeat % 2 == 0 else MODEL_ARMS[::-1]):
            config = evaluation_config(selection, side, arm)
            result, _, _ = run_agent(probabilities, slots, tape, source_log, settings, config, arm)
            rows.append({"side": side, "seed": entry["seed"], "arm": arm,
                         "repeat": repeat, **result})
    return rows


# ---------------------------------------------------------------------------
# Result keys, semantic validation and shard execution
# ---------------------------------------------------------------------------


def bank_for(stage):
    return {"develop": "development", "adapt": "development", "evaluate": "evaluation",
            "sensitivity": "evaluation", "amortize": "amortization", "timing": "timing"}[stage]


def key_for(stage, row):
    if stage in ("develop", "adapt"):
        return row["regime"], row["arm"], row["config_index"]
    if stage in ("evaluate", "sensitivity"):
        return row["regime"], row["arm"]
    if stage == "timing":
        return row["repeat"], row["arm"]
    return row["source_budget"], row["deployments"], row["deployment"], row["arm"]


def validate_rows(stage, side, entry, protocol, selection, rows):
    """Validate semantic completeness in addition to the shard checksum."""
    settings = protocol["settings"][str(side)]
    horizon = settings["horizon"]
    if stage in ("develop", "adapt"):
        configurations = {(arm, index): cfg for arm, index, cfg in
                          candidates(stage, protocol, side, selection)}
        expected = {(regime, arm, index) for regime in protocol["standard"]
                    for arm, index in configurations}
    elif stage == "sensitivity":
        sensitivity = {name: (cfg, budget) for name, cfg, budget in
                       sensitivity_candidates(protocol, side, selection)}
        expected = {(regime, name) for regime in protocol["standard"] for name in sensitivity}
    elif stage == "evaluate":
        expected = {(regime, arm) for regime in protocol["regimes"] for arm in EVAL_ARMS}
    elif stage == "timing":
        expected = {(repeat, arm) for repeat in range(4) for arm in MODEL_ARMS}
    else:
        expected = {(settings["source"] * multiplier, count, deployment, arm)
                    for multiplier in protocol["source_multipliers"]
                    for count in protocol["deployment_counts"] for deployment in range(count)
                    for arm in ACQUISITION_ARMS}

    keys = [key_for(stage, row) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing or duplicated result rows")
    if stage == "amortize":
        # Fixed transfer and restart trajectories are reused across allocations.
        prefixes = {}
        for row in rows:
            if row["arm"] == "continual":
                continue
            budget = row["source_budget"] if row["arm"] == "transfer" else 0
            key = (budget, row["deployment"], row["target_steps"])
            previous = prefixes.setdefault(key, row["goals"])
            if previous != row["goals"]:
                raise ValueError("Inconsistent reused rollout prefix")
        groups = {}
        for (budget, deployment, steps), goals in prefixes.items():
            groups.setdefault((budget, deployment), []).append((steps, goals))
        for values in groups.values():
            ordered = sorted(values)
            for (t1, g1), (t2, g2) in zip(ordered, ordered[1:]):
                if not 0 <= g2 - g1 <= t2 - t1:
                    raise ValueError("Infeasible acquisition prefix")
    for row in rows:
        if row["side"] != side or row["seed"] != entry["seed"]:
            raise ValueError("Incorrect layout identity")
        if type(row["goals"]) is not int or not 0 <= row["goals"] <= row["target_steps"]:
            raise ValueError("Invalid goal count")
        if stage == "amortize":
            budget, count, index, arm = key_for(stage, row)
            extra = budget // count + int(index < budget % count)
            steps = horizon if arm == "transfer" else (
                horizon + (budget if index == 0 else 0) if arm == "restart_first"
                else horizon + extra
            )
            if row["target_steps"] != steps or row["dedicated_source_steps"] != (
                budget if arm == "transfer" and index == 0 else 0
            ):
                raise ValueError("Invalid acquisition allocation")
            continue
        arm = row["arm"]
        if stage == "sensitivity":
            config, budget = sensitivity[arm]
            if row["source_budget"] != budget:
                raise ValueError("Incorrect source budget")
        else:
            config = (configurations[arm, row["config_index"]] if stage in ("develop", "adapt")
                      else evaluation_config(selection, side, arm))
        if row["configuration"] != config:
            raise ValueError("Configuration differs from frozen selection")
        length = (4 * horizon if stage == "evaluate" and row["regime"] in protocol["standard"]
                  and arm in LONG_ARMS else horizon)
        if row["target_steps"] != length:
            raise ValueError("Incorrect horizon")
        pilot = config["pilot"] if stage == "sensitivity" or arm in ("calibrated", "adapted", "same_pilot", "frozen", "raw") else 0
        if row["pilot_steps"] != pilot:
            raise ValueError("Incorrect pilot charge")
        if arm in TD_ARMS:
            calls = 0
        elif arm in ("informed", "frozen"):
            calls = 1
        elif arm == "matched_work":
            calls = next(r["configuration"] for r in rows if r["regime"] == row["regime"]
                         and r["arm"] == "calibrated")
            calls = (horizon - calls["pilot"] + calls["interval"] - 1) // calls["interval"]
        else:
            calls = (length - pilot + config["interval"] - 1) // config["interval"]
        if (row["planning_calls"], row["bellman_sweeps"], row["bellman_row_updates"]) != (
            calls, calls * settings["sweeps"], calls * settings["sweeps"] * side * side * 4
        ):
            raise ValueError("Invalid planning work")
        if not 0 <= row["dyna_updates"] <= (5 * length if arm == "dyna" else 0):
            raise ValueError("Invalid Dyna updates")
        if stage == "evaluate":
            expected_base_calls = ((horizon - pilot + config["interval"] - 1) // config["interval"]
                                   if length > horizon else calls)
            if row["planning_calls_at_horizon"] != expected_base_calls:
                raise ValueError("Invalid base-horizon planning work")
        if stage != "timing":
            last_step, last_goals = 0, 0
            for point in checkpoints(horizon):
                if point > length:
                    continue
                value = row[f"goals_{point}"]
                if type(value) is not int or not 0 <= value - last_goals <= point - last_step:
                    raise ValueError("Infeasible checkpoint")
                last_step, last_goals = point, value
            if row["goals_at_horizon"] != row[f"goals_{horizon}"] or row["goals"] != last_goals:
                raise ValueError("Inconsistent goal checkpoints")


def shard_path(output, stage, side, entry):
    return output / "shards" / stage / str(side) / f"{entry['seed']}.json"


def binding(stage, side, entry, protocol, selection):
    return digest([stage, side, entry, protocol, selection])


def checked_shard(output, stage, side, entry, protocol, selection):
    path = shard_path(output, stage, side, entry)
    payload = read_json(path)
    if payload["binding"] != binding(stage, side, entry, protocol, selection):
        raise ValueError(f"Wrong shard binding: {path}")
    if payload["sha256"] != digest(payload["rows"]):
        raise ValueError(f"Wrong row checksum: {path}")
    validate_rows(stage, side, entry, protocol, selection, payload["rows"])
    return payload["rows"]


def worker(job):
    output, stage, side, entry, protocol, selection = job
    if stage == "amortize":
        rows = acquisition_rows(side, entry, protocol, selection)
    elif stage == "sensitivity":
        rows = sensitivity_rows(side, entry, protocol, selection)
    elif stage == "timing":
        rows = timing_rows(side, entry, protocol, selection)
    else:
        rows = standard_rows(stage, side, entry, protocol, selection)
    validate_rows(stage, side, entry, protocol, selection, rows)
    write_json(shard_path(output, stage, side, entry), {
        "binding": binding(stage, side, entry, protocol, selection),
        "sha256": digest(rows), "rows": rows,
    })
    return side, entry["seed"], len(rows)


def warm_worker():
    slots = outcome_slots(4)
    probabilities = physical_kernel("S" + "F" * 14 + "G", .8, slots)
    tape = np.random.default_rng(1).random((8, 17))
    pilot = collect(probabilities, slots, tape[:2], 100)
    prior, _ = fit_prior(pilot, pilot, slots, 10)
    rollout(probabilities, slots, tape, pilot, prior, .05, .02, 2, .97, 2, 100)
    td_rollout(probabilities, slots, tape, .05, .1, 0., .97, 100, True)


def entries(stage, protocol):
    for side, banks in protocol["banks"].items():
        for entry in banks[bank_for(stage)]:
            yield int(side), entry


def write_csv(path, rows):
    field_names = sorted(set().union(*(record.keys() for record in rows)))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                             for field, value in row.items()})
    temporary.replace(path)


def load_stage(output, stage, protocol, selection):
    return [row for side, entry in entries(stage, protocol)
            for row in checked_shard(output, stage, side, entry, protocol, selection)]


def run_stage(output, stage, protocol, selection, workers):
    missing_jobs = []
    for side, entry in entries(stage, protocol):
        if shard_path(output, stage, side, entry).exists():
            checked_shard(output, stage, side, entry, protocol, selection)
        else:
            missing_jobs.append((output, stage, side, entry, protocol, selection))
    print(f"{stage}: {len(missing_jobs)} missing layout shards", flush=True)
    if missing_jobs:
        if workers == 1 or stage == "timing":
            warm_worker()
            for completed_count, job in enumerate(missing_jobs, 1):
                print(stage, completed_count, len(missing_jobs), worker(job), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=warm_worker) as executor:
                futures = [executor.submit(worker, job) for job in missing_jobs]
                for completed_count, future in enumerate(as_completed(futures), 1):
                    print(stage, completed_count, len(missing_jobs), future.result(), flush=True)
    rows = load_stage(output, stage, protocol, selection)
    write_csv(output / f"{stage}.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Development selection and paired statistical analysis
# ---------------------------------------------------------------------------


def select(rows, protocol, stage, previous):
    """Selection occurs only on complete, validated development shards."""
    selected = json.loads(json.dumps(previous))
    for side in protocol["banks"]:
        selected.setdefault(side, {})
        methods = (*MODEL_ARMS, *TD_ARMS) if stage == "develop" else ("adapted",)
        for method in methods:
            configurations = [(i, configuration) for arm, i, configuration in candidates(
                stage, protocol, int(side), previous) if arm == method]
            candidate_scores = []
            for grid_index, configuration in configurations:
                goal_counts = [record["goals_at_horizon"] for record in rows if record["side"] == int(side)
                          and record["arm"] == method and record["config_index"] == grid_index]
                expected = len(protocol["banks"][side]["development"]) * len(protocol["standard"])
                if len(goal_counts) != expected:
                    raise ValueError("Cannot select from an incomplete grid")
                # Negating the index makes the first grid entry win exact ties.
                candidate_scores.append((float(np.mean(goal_counts)), -grid_index, configuration))
            development_mean, negative_grid_index, configuration = max(
                candidate_scores, key=lambda record: (record[0], record[1])
            )
            selected[side][method] = {
                "index": -negative_grid_index,
                "config": configuration,
                "development_mean": development_mean,
            }
    return selected


def contrast(values, **labels):
    values = np.asarray(values, dtype=float)
    layout_count = len(values)
    mean = float(values.mean())
    standard_error = float(stats.sem(values))
    half_width = float(stats.t.ppf(.975, layout_count - 1) * standard_error)
    p_value = (
        float(stats.ttest_1samp(values, 0).pvalue)
        if standard_error > 0 else (1.0 if mean == 0 else 0.0)
    )
    # Bootstrap entire layout blocks, not individual regimes or deployments.
    generator = np.random.default_rng(72831)
    bootstrap = values[generator.integers(layout_count, size=(10000, layout_count))].mean(axis=1)
    low, high = np.quantile(bootstrap, [.025, .975])
    wins, losses = int((values > 0).sum()), int((values < 0).sum())
    sign_p_value = float(stats.binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.0
    return {**labels, "n": layout_count, "mean": mean, "lower_95": mean-half_width, "upper_95": mean+half_width,
            "bootstrap_low": float(low), "bootstrap_high": float(high), "p": p_value,
            "sign_p": sign_p_value, "wins": wins, "losses": losses, "ties": layout_count-wins-losses}


def holm(rows):
    for family in sorted({record["family"] for record in rows}):
        family_rows = sorted((record for record in rows if record["family"] == family), key=lambda record: record["p"])
        previous_adjusted_p = 0.0
        for index, row in enumerate(family_rows):
            # Step-down correction must be monotone in sorted raw p-values.
            previous_adjusted_p = min(
                1.0, max(previous_adjusted_p, row["p"] * (len(family_rows) - index))
            )
            row["holm_p"] = previous_adjusted_p


def summarize(output, protocol, selection):
    """Aggregate within layout before inference; never count deployments as independent."""
    evaluation = load_stage(output, "evaluate", protocol, selection)
    acquisition = load_stage(output, "amortize", protocol, selection)
    sensitivity = load_stage(output, "sensitivity", protocol, selection)
    acquisition_lookup = {}
    for row in acquisition:
        key = (row["side"], row["seed"], row["source_budget"], row["deployments"])
        acquisition_lookup.setdefault(key, []).append(row)
    summaries = []
    performance = []
    for side_text, banks in protocol["banks"].items():
        side = int(side_text)
        horizon = protocol["settings"][side_text]["horizon"]
        seeds = [r["seed"] for r in banks["evaluation"]]
        lookup = {(r["seed"], r["regime"], r["arm"]): r for r in evaluation if r["side"] == side}
        for regime in protocol["regimes"]:
            for arm in EVAL_ARMS:
                records = [lookup[seed, regime, arm] for seed in seeds]
                performance.append({
                    "side": side, "regime": regime, "arm": arm,
                    "mean_goals": float(np.mean([row["goals_at_horizon"] for row in records])),
                    "zero_goal_fraction": float(np.mean([row["goals_at_horizon"] == 0 for row in records])),
                    "mean_planning_calls_at_horizon": float(np.mean([row["planning_calls_at_horizon"] for row in records])),
                    "exact_dominant_mapping_fraction": (
                        float(np.mean([row["exact_dominant_mapping"] for row in records]))
                        if "exact_dominant_mapping" in records[0] else ""
                    ),
                })
        for comparator in EVAL_ARMS:
            if comparator in ("calibrated", "informed"):
                continue
            differences = [np.mean([
                lookup[seed, regime, "calibrated"]["goals_at_horizon"] -
                lookup[seed, regime, comparator]["goals_at_horizon"]
                for regime in protocol["standard"]]) for seed in seeds]
            summaries.append(contrast(differences, side=side, comparison=f"calibrated-{comparator}",
                                      family="primary" if comparator == "direct" else "mechanism",
                                      regime="standard", horizon=horizon))
        for method in ("calibrated", "adapted"):
            for regime in protocol["regimes"]:
                differences = [lookup[s, regime, method]["goals_at_horizon"] -
                               lookup[s, regime, "direct"]["goals_at_horizon"] for s in seeds]
                summaries.append(contrast(differences, side=side, comparison=f"{method}-direct",
                                          family="regimes", regime=regime, horizon=horizon))
        for method in ("calibrated", "adapted"):
            for point in checkpoints(horizon):
                differences = [np.mean([
                    lookup[s, g, method][f"goals_{point}"] - lookup[s, g, "direct"][f"goals_{point}"]
                    for g in protocol["standard"]]) for s in seeds]
                summaries.append(contrast(differences, side=side, comparison=f"{method}-direct",
                                          family="horizons", regime="standard", horizon=point))
        # Held-out one-factor sweeps remain exploratory; they cannot change selection.
        sensitivity_lookup = {(row["seed"], row["regime"], row["arm"]): row
                              for row in sensitivity if row["side"] == side}
        for name, _, budget in sensitivity_candidates(protocol, side, selection):
            for comparator in ("calibrated", "direct"):
                values = [np.mean([
                    sensitivity_lookup[seed, regime, name]["goals_at_horizon"] -
                    lookup[seed, regime, comparator]["goals_at_horizon"]
                    for regime in protocol["standard"]]) for seed in seeds]
                summaries.append(contrast(values, side=side, comparison=f"{name}-{comparator}",
                                          family="sensitivity", regime="standard", horizon=horizon,
                                          source_budget=budget))
        for multiplier in protocol["source_multipliers"]:
            budget = protocol["settings"][side_text]["source"] * multiplier
            for count in protocol["deployment_counts"]:
                for comparator in ACQUISITION_ARMS[1:]:
                    values = []
                    for entry in banks["amortization"]:
                        group = acquisition_lookup[side, entry["seed"], budget, count]
                        arms = {arm: [r for r in group if r["arm"] == arm]
                                for arm in ACQUISITION_ARMS}
                        totals = [sum(r["target_steps"] + r["dedicated_source_steps"] for r in a)
                                  for a in arms.values()]
                        if any(total != count*horizon + budget for total in totals):
                            raise ValueError("Unequal acquisition budgets")
                        values.append((sum(r["goals"] for r in arms["transfer"]) -
                                       sum(r["goals"] for r in arms[comparator])) / count)
                    summaries.append(contrast(values, side=side, comparison=f"transfer-{comparator}",
                                              family="acquisition", source_budget=budget, deployments=count))
    holm(summaries)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "performance.csv", performance)
    print(f"Summarized {len(summaries)} contrasts", flush=True)


# ---------------------------------------------------------------------------
# Command-line entry point and output archive
# ---------------------------------------------------------------------------


def pack(output):
    files = sorted(p for p in output.rglob("*") if p.is_file() and
                   p.name != "MANIFEST.sha256" and p.suffix != ".tmp")
    manifest = output / "MANIFEST.sha256"
    manifest.write_text("".join(f"{file_hash(p)}  {p.relative_to(output).as_posix()}\n" for p in files))
    archive = output.parent / f"{output.name}_return.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in [*files, manifest]:
            handle.write(path, path.relative_to(output).as_posix())
    print(f"Return archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "develop", "adapt", "evaluate", "sensitivity", "amortize",
                                          "timing", "summarize", "pack"))
    parser.add_argument("--output", type=Path, default=Path("unified_results"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output.resolve()
    if output == ROOT or output in ROOT.parents or any(
        output.is_relative_to(ROOT / name) for name in ("src", "tests", "data")
    ):
        parser.error("Use a dedicated results directory")
    output.mkdir(parents=True, exist_ok=True)
    protocol = bound_protocol(args.smoke)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError("Protocol or code changed; use a new output directory")
    else:
        if any(output.iterdir()):
            raise ValueError("Refusing to initialize a nonempty unbound results directory")
        write_json(protocol_path, protocol)
        from importlib.metadata import version
        write_json(output / "environment.json", {
            "python": sys.version, "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "numba", "gymnasium")},
            "initial_workers": args.workers,
        })
    if args.stage == "pack":
        pack(output)
        return

    if args.stage in ("all", "develop"):
        rows = run_stage(output, "develop", protocol, {}, args.workers)
        selection = select(rows, protocol, "develop", {})
        write_json(output / "selected.json", selection)
        if args.stage == "develop":
            return
    else:
        selection = select(load_stage(output, "develop", protocol, {}), protocol, "develop", {})
        if selection != read_json(output / "selected.json"):
            raise ValueError("Development selection mismatch")

    if args.stage in ("all", "adapt"):
        rows = run_stage(output, "adapt", protocol, selection, args.workers)
        adapted = select(rows, protocol, "adapt", selection)
        write_json(output / "adapted.json", adapted)
        if args.stage == "adapt":
            return
    else:
        adapted = select(load_stage(output, "adapt", protocol, selection), protocol, "adapt", selection)
        if adapted != read_json(output / "adapted.json"):
            raise ValueError("Adaptation selection mismatch")

    for stage in ("evaluate", "sensitivity", "amortize", "timing"):
        if args.stage in ("all", stage):
            run_stage(output, stage, protocol, adapted, args.workers)
    if args.stage in ("all", "summarize"):
        summarize(output, protocol, adapted)
    if args.stage == "all":
        pack(output)


if __name__ == "__main__":
    main()
