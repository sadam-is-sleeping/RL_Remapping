# Experimental evidence

`results/` is the unchanged contents of the full unified campaign returned after local execution on Windows. `results/MANIFEST.sha256` binds every supplied file; the release manifest also covers these files. Do not write regenerated results or figures to this directory. `results/protocol.json` contains the exact executable source hashes, layout banks, settings, grids and regime definitions. `environment.json` records the execution environment and initial worker count; it does not record the history of all subsequent resumes.

| File | Rows / description |
|---|---|
| `results/develop.csv` | 86,400 candidate observations; layout, regime, arm, grid index and configuration |
| `results/adapt.csv` | 8,640 transfer-only candidate observations |
| `results/evaluate.csv` | 38,016 observations; 128 layouts × 9 regimes × 11 arms per size |
| `results/sensitivity.csv` | 13,824 one-factor perturbation observations |
| `results/amortize.csv` | 48,384 acquisition allocation records; reused prefixes are not independent |
| `results/timing.csv` | 96 sequential timing records; CPU clock resolution limits short runs |
| `results/summary.csv` | 291 paired contrasts, including mean, nominal 95% t and bootstrap intervals, sign/t tests and Holm p by family |
| `results/performance.csv` | 297 size/regime/arm descriptive summaries |
| `results/selected.json`, `results/adapted.json` | development-only frozen selections |
| `results/shards/` | authoritative per-layout JSON rows, bindings and SHA-256 row hashes |

`goals_at_horizon` is always the primary budget T. `goals` is the final count for the recorded run, potentially 4T. `goals_<step>` are cumulative counts. `planning_calls_at_horizon` refers to T; `planning_calls`, `bellman_sweeps`, `bellman_row_updates` are total recorded work. `pilot_steps` is charged within `target_steps`. `exact_dominant_mapping` is whole-vector equality, not per-action accuracy. `cpu_ns` and `wall_ns` are descriptive elapsed time in nanoseconds. `dyna_updates` counts successful sampled model updates, not attempts. `source_budget` is the number of source observations available in sensitivity and acquisition arms. `deployments` is K; `deployment` is its zero-based index. `dedicated_source_steps` is charged once in the transfer arm only. Inference uses layout blocks, not result rows. `derived/primary_robustness.csv` is a deterministic post hoc analysis of the same archived observations, not a new training campaign. `source_provenance.json` holds reversible source edits so the original executed hashes can be independently reconstructed. See [the report](../REPORT.md) for protocol and conclusions.
