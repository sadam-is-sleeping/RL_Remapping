# Reading the unified implementation

1. `src/environment.py`: build the sparse local outcome index and simulator kernel, apply an execution channel, sample outcomes and collect uniform commands. An observation is (state, command, local slot). Global outcome IDs use offsets N and 2N for failure/goal termination. The sampler returns a supported slot in the rounding fallback.
2. `src/calibration.py`: construct counts from observations, normalize empirical source rows, score a finite candidate family, and return the aligned prior. The calibration function receives source and pilot observations, geometry and mass only.
3. `src/planning.py`: compute empirical probabilities and optimistic rewards; perform synchronous Bellman sweeps. Q-values represent the discounted model surrogate, not the exact finite-horizon optimum.
4. `src/agents.py`: the model-based rollout reconstructs the pilot exactly once, updates counts and periodically replans. Fixed planning calls support frozen and work-matched controls. TD rollout implements real Q updates and optional Dyna updates in the same outcome representation. `trace_to_log` enables non-privileged reuse of a previous target trace.
5. `run.py`: `target_case` is the simulator boundary. `run_agent` chooses among the agents. `standard_rows` handles development/evaluation; `sensitivity_rows` handles fixed one-factor tests; `acquisition_rows` handles equal-total allocations; `timing_rows` runs sequential timing. `validate_rows`, `checked_shard`, `select` and `summarize` enforce the frozen protocol. All arm labels and settings are explicit.

## Random tapes and observation boundaries

Columns 0 and 1 supply uniform action and outcome draws. Column 2 selects epsilon exploration. Columns 3–6 perturb greedy ties. Columns 7–16 supply two draws per Dyna attempt. All compared agents in a case share the same tape by interaction index, not by visited state-action pair. Source collection uses an independent two-column tape. Seeds and maps are frozen in `protocol.json`. For a fixed case, changing a periodic learner's horizon does not change its earlier tape or action decisions; the acquisition experiment relies on this prefix property.

Simulation functions necessarily receive the true outcome probabilities to generate observations. Calibration and the model planner do not receive them. Only the explicitly privileged `informed` arm uses the true kernel as a planning model.

## Results

`develop.csv` and `adapt.csv` store development scores. `selected.json` and `adapted.json` store the selected grid indices and parameters. `evaluate.csv` stores per-regime per-arm checkpoint counts; `goals_at_horizon` always refers to T even if `goals` is the 4T endpoint. `planning_calls_at_horizon` is the corresponding base-budget count. `sensitivity.csv` stores perturbation arms and source budgets; the unperturbed baseline is in evaluation. `amortize.csv` contains source budget, number/index of deployments, strategy, target steps, dedicated source steps and goals. `timing.csv` contains nanosecond timings. `summary.csv` contains layout-level contrasts and multiplicity corrections; `performance.csv` contains descriptive means and zero-goal/mapping fractions. JSON shards are authoritative, with row hashes and binding to protocol, selection, size, layout and stage.

## Reading the release audits

`provenance.py` validates the formatting and local-name refactor by recovering
the executed source bytes and comparing syntax trees. `audit_statistics.py`
independently checks the required comparison keys, paired statistics and
descriptive summaries. `audit_robustness.py` tests the one-deployment
allocation identity, deterministic timing-repeat goals, and influence of
individual evaluation layouts on the principal paired mean. These scripts
do not select or change any learner configuration.

Timing values are nondeterministic. Reproduction compares scientific fields, not elapsed times. The full unified data are preserved in `data/results/`; no historical experimental data are present. `audit_statistics.py` independently reconstructs the layout differences and their statistics from CSV tables. Use its optional `--replay-side` argument to verify a complete archived evaluation layout.
