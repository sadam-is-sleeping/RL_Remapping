# Budget-Constrained Goal-Reaching under Unknown Action Remapping

**Model-based reinforcement learning with calibrated source experience**

**Status: experimental protocol; results pending.** No scientific result is asserted in this version. The full campaign will supply all reported numerical results; engineering smoke runs are excluded.

## 1. Problem and objective

A navigation agent must reach a goal on a shared physical layout after an unknown change in the action-execution interface. It may have a previously available source observation log. The objective is to maximize the expected cumulative number of completed target goals within a finite interaction budget, including calibration. For each size, B_C + B_A = T. The single-use available-source experiment excludes the prior acquisition cost explicitly; the separate acquisition experiment charges it exactly once.

The simulator uses stochastic FrozenLake maps (hole-free paths ensured by Gymnasium's random-map generator, p = 0.85). Each layout has a designated start and goal. The observed state is the tile, the four commands are left/down/right/up, the reward is one for a goal and zero otherwise. A hole, goal or age limit resets the agent. Hidden channel, age and remaining budget are not represented in the learner's tile-only discounted planning model. The simulator, not the learner, holds the true map transition probabilities. Layout and action geometry are shared source-to-target.

## 2. Solution

One local-successor representation is used at every size: at most five geometric successors per tile, each with continuation, failure-terminal and goal-terminal outcome types. A source log provides empirical outcome probabilities. A fixed pilot of uniform commands is observed once and charged to the target horizon. The likelihood score compares pilot observations with predictions under the 120 candidate channels (24 permutations × five uniform-noise levels). It uses smoothing over the global 3N outcome alphabet; unsupported rows are represented as self-loops for fitting. A fitted channel is the highest-scoring candidate, not a certificate of model adequacy.

For rows with all source actions observed, the aligned empirical probabilities are multiplied by prior mass w and combined with target outcome counts. The source prior is fixed; target counts are updated each step. Synchronous discounted Bellman planning uses an empirical reward plus an inverse-square-root count bonus. The agent chooses epsilon-greedy actions. Episode-age limits reset the simulation but are not an explicit part of the discounted model; planning is a practical surrogate for the finite-horizon cumulative-goal objective.

Calibration is statistical estimation. Online RL consists of learning from observed transitions, updating the empirical model and replanning. A frozen-plan control isolates the value of subsequent learning. Other controls include no prior after the same pilot, raw identity-aligned source reuse, identical parameters, and exactly matched Bellman planning calls. Q-learning and Dyna use the same geometry and observation model; Dyna attempts five sampled model updates per real step, skipping unobserved rows. TD agents have constant learning rates and epsilon; the finite tuning grids do not represent globally optimal alternatives.

## 3. Frozen experimental design

| Size | States | Target horizon | Pilot | Source steps | Episode limit | Discount | Sweeps |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4×4 | 16 | 4,000 | 256 | 512 | 100 | 0.97 | 60 |
| 8×8 | 64 | 16,000 | 1,024 | 2,048 | 400 | sqrt(0.97) | 120 |
| 16×16 | 256 | 64,000 | 4,096 | 8,192 | 1,600 | fourth root of 0.97 | 240 |

Each size uses 32 development layouts and 128 disjoint evaluation layouts, frozen in `protocol.json`. The matched model learners each receive 100 configurations (five epsilon values, five bonuses and four planning intervals); the fixed pilot and prior mass are shared. Each TD learner receives 50 configurations (five epsilon values, five learning rates and two initial Q values). Replanning intervals scale by map area relative to 4×4. Selection maximizes development mean cumulative goals across the three standard conditions: permutation, noisy permutation and moderate physical dynamics drift. Ties use the first grid index.

A secondary transfer-only search varies five pilot sizes and six prior masses, holding selected planning parameters fixed. This is additional tuning and is not the primary equal-search comparison. All selections are frozen before held-out evaluation. Six stress conditions supplement the three standard conditions: identity, off-grid noise, heavy noise, hard drift, non-bijective many-to-one mapping, and structured two-action confusion. The latter two are outside the calibration family. The diagnostic is exact equality of the entire vector of dominant actions, not per-action accuracy or exact channel probability recovery.

Long-horizon model-based learning is measured at T/4, T/2, T, 2T and 4T on the standard regimes; the first three checkpoints are also stored for base-horizon arms. These policies are selected at T rather than independently tuned for each horizon. Held-out one-factor sensitivity varies pilot, mass and source sample size while keeping the matched calibrated configuration fixed. No held-out outcome changes configuration selection.

A fully informed stationary policy is obtained from the true kernel by the same finite-sweep discounted planner, with zero bonus and selected calibrated exploration. It is a privileged reference trajectory, **not** an exact finite-horizon optimum or upper bound. Planning-work matching matches Bellman calls and sweeps at T, not total computation. Dedicated timing runs use four evaluation layouts per size, one standard noisy condition, four repetitions, warmed kernels and sequential alternating order. Timings exclude simulator construction and source collection and remain descriptive.

## 4. Acquisition-inclusive repeated deployments

For each size, the first 32 evaluation layouts are predesignated for this analysis. Source budgets are the base source budget and four times that budget. Test K in {1, 2, 4, 8, 16, 32}. A fixed source log is reused across independent target shifts on the same layout. Each strategy receives exactly B_S + K*T interactions, and only target goals are counted.

- Transfer: dedicated source acquisition B_S, then K deployments each with T target steps.
- Restart-even: no dedicated source collection; distribute B_S extra target steps as evenly as possible across restarted learners.
- Restart-first: allocate B_S extra target steps to the first deployment and restart each later learner.
- Continual: no dedicated source acquisition, same even allocation. First deployment is immediate target-only RL. Each later deployment uses the prefix of the previous deployment's own observations, capped at B_S, and calibrates again within its target budget using the matched calibrated parameters. It has no privileged mapping. This is one recency-based reuse baseline, not a universally optimized lifelong learner. Prior target observations are policy-dependent and need not cover all actions.

Restart and dedicated transfer trajectories are reused at exact recorded prefixes. Continual trajectories depend on the allocated horizon and are executed separately for each K. Deployment-level rows are not independent observations. Inference uses the layout mean per deployment.

## 5. Statistical analysis and reporting plan

The primary contrast is the matched calibrated agent minus separately tuned target-only model-based RL at T, averaged across the three standard conditions within each layout. Each size has 128 independent layout blocks. Holm correction is applied across the three primary sizes. Secondary mechanism, regime, horizon, sensitivity and acquisition families are corrected separately; report nominal 95% paired t intervals, percentile bootstrap intervals, sign tests, wins/ties/losses and family-adjusted p-values. Report mean and distribution, zero-goal fraction, mapping accuracy and planning work, not only favorable configurations. Acquisition inference uses 32 layout blocks per size.

## 6. Results and discussion

Pending the complete run. Report positive, negative and inconclusive results. The study does not assume transfer improves every layout, scales monotonically, improves computation time, or makes source acquisition worthwhile. Any observed benefit is conditional on this simulator, finite grid, budget and baseline family. No conclusion about asymptotic superiority or unrestricted real-world deployment is warranted.
