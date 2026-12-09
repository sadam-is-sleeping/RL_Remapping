# Budget-Constrained Goal-Reaching under Unknown Action Remapping

**Model-based reinforcement learning with calibrated source experience**

**Completed empirical study.** All numerical results in this report derive exclusively from the frozen unified campaign in `data/results/`. Reduced smoke tests and previous campaigns are excluded.

## 1. Problem and objective

A navigation agent must reach a goal on a shared physical layout after an unknown change in the action-execution interface. It may have a previously available source observation log. The objective is to maximize the expected cumulative number of completed target goals within a finite interaction budget, including calibration. For each size, $B_C+B_A=T$. The control objective is to maximize $J_T(\pi)=\mathbb{E}_\pi[\sum_{t=0}^{T-1} r_t]$. The single-use available-source experiment excludes the prior acquisition cost explicitly; the separate acquisition experiment charges it exactly once.

The simulator uses stochastic FrozenLake maps (hole-free paths ensured by Gymnasium's random-map generator, p = 0.85). Each layout has a designated start and goal. The observed state is the tile, the four commands are left/down/right/up, the reward is one for a goal and zero otherwise. A hole, goal or age limit resets the agent. Hidden channel, age and remaining budget are not represented in the learner's tile-only discounted planning model. The simulator, not the learner, holds the true map transition probabilities. Layout and action geometry are shared source-to-target.

## 2. Solution

One local-successor representation is used at every size: at most five geometric successors per tile, each with continuation, failure-terminal and goal-terminal outcome types. A source log provides empirical outcome probabilities. A fixed pilot of uniform commands is observed once and charged to the target horizon. The likelihood score compares pilot observations with predictions under the 120 candidate channels (24 permutations × five uniform-noise levels). It uses smoothing over the global 3N outcome alphabet; unsupported rows are represented as self-loops for fitting. A fitted channel is the highest-scoring candidate, not a certificate of model adequacy.

For rows with all source actions observed, the aligned empirical probabilities are multiplied by prior mass w and combined with target outcome counts. The source prior is fixed; target counts are updated each step. Synchronous discounted Bellman planning uses an empirical reward plus an inverse-square-root count bonus. The agent chooses epsilon-greedy actions. Episode-age limits reset the simulation but are not an explicit part of the discounted model; planning is a practical surrogate for the finite-horizon cumulative-goal objective.

The observation model is $P_C(o\mid s,a)=\sum_u C_{au}P_S(o\mid s,u)$, where $C$ is a row-stochastic execution channel and $o$ includes terminal type. The finite-family fit maximizes
$$
\hat C=\arg\max_{C\in\mathcal C}\sum_{i=1}^{B_C}
\log\left(0.995\sum_u C_{a_i u}\hat P_S(o_i\mid s_i,u)+\frac{0.005}{3N}\right).
$$
For source-supported states, initialize $n(s,a,o)=w\sum_u\hat C_{au}\hat P_S(o\mid s,u)$; otherwise initialize zero. Each observed target transition increments its corresponding count, including the pilot exactly once. With $n(s,a)=\sum_o n(s,a,o)$ and normalized empirical $\hat P$, the planner uses
$$
Q_{j+1}(s,a)=\sum_o\hat P(o\mid s,a)\left[r(o)+\gamma\mathbf{1}_{o\text{ nonterminal}}V_j(s'(o))\right]+\frac{\beta}{\sqrt{n(s,a)+1}},\quad V_{j+1}(s)=\max_a Q_{j+1}(s,a).
$$
Unobserved rows use self-loop dynamics. The TD baseline updates $Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\mathbf{1}_{o\text{ nonterminal}}\max_b Q(s',b)-Q(s,a)]$; Dyna additionally samples from the observed empirical rows. Time-limit resets are not encoded as distinct terminal observations in either discounted surrogate.

Calibration is statistical estimation. Online RL consists of learning from observed transitions, updating the empirical model and replanning. A frozen-plan control isolates the value of subsequent learning. Other controls include no prior after the same pilot, raw identity-aligned source reuse, identical parameters, and exactly matched Bellman planning calls. Q-learning and Dyna use the same geometry and observation model; Dyna attempts five sampled model updates per real step, skipping unobserved rows. TD agents have constant learning rates and epsilon; the finite tuning grids do not represent globally optimal alternatives.

## 3. Frozen experimental design

| Size | States | Target horizon | Pilot | Source steps | Episode limit | Discount | Sweeps |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4×4 | 16 | 4,000 | 256 | 512 | 100 | 0.97 | 60 |
| 8×8 | 64 | 16,000 | 1,024 | 2,048 | 400 | sqrt(0.97) | 120 |
| 16×16 | 256 | 64,000 | 4,096 | 8,192 | 1,600 | fourth root of 0.97 | 240 |

Each size uses 32 development layouts and 128 disjoint evaluation layouts, frozen in `protocol.json`. The matched model learners each receive 100 configurations (five epsilon values, five bonuses and four planning intervals); the calibrated grid fixes the pilot and prior mass; the direct learner has no pilot and ignores the mass. Each TD learner receives 50 configurations (five epsilon values, five learning rates and two initial Q values). Replanning intervals scale by map area relative to 4×4. Selection maximizes development mean cumulative goals across the three standard conditions: permutation, noisy permutation and moderate physical dynamics drift. Ties use the first grid index.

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

## 6. Experimental results

The full campaign was executed on Windows 11, Python 3.12.16, 24 logical CPU cores (32 initial workers), NumPy 2.3.5, SciPy 1.17.0, Numba 0.65.1 and Gymnasium 1.4.0. The six stages contain 86,400 development, 8,640 adaptation, 38,016 evaluation, 13,824 sensitivity, 48,384 acquisition and 96 timing records. These are 195,360 records, not independent training samples. All 1,080 returned manifest entries, six reconstructed CSVs and development selections were verified against the executed source hashes. The submitted source has since received a reversible, local-name and formatting-only refactor: `provenance.py` reconstructs the exact executed bytes and checks syntax-tree equivalence after reversing local names. The archived protocol and data remain unchanged. The 291 contrasts and 297 performance summaries were regenerated, and all contrasts independently recomputed from the tables.

### 6.1 Primary matched-grid result


| Size | Calibrated | Direct | Difference | Nominal 95% CI | Holm p | W/T/L | Relative gain |
|---|---|---|---|---|---|---|---|
| 4×4 | 240.92 | 219.33 | 21.59 | [14.24, 28.95] | 1.44e-07 | 94/1/33 | 9.84% |
| 8×8 | 347.65 | 336.40 | 11.25 | [2.11, 20.39] | 0.0326 | 74/0/54 | 3.34% |
| 16×16 | 398.78 | 388.15 | 10.63 | [1.55, 19.71] | 0.0326 | 78/1/49 | 2.74% |

![Primary paired differences](figures/primary.png)

All three predesignated primary comparisons are positive after Holm adjustment across sizes. The matched calibrated learner has prior experience available; its acquisition cost is not charged here. The effect is smaller in relative terms at larger sizes, but this is not an isolated causal comparison of state count: horizon, discount, planning and episode limit change jointly. Negative transfer is material: the worst layout-averaged differences are −69.00, −133.33 and −112.00 goals, respectively. The population claim is about mean performance over the specified layout/shift generator, not guaranteed per-layout gains.

#### Exploratory distribution and influence check

The predesignated paired mean test remains the primary analysis. To challenge the
possibility that a few favorable layouts drive the result, the following
post hoc checks use exactly the same 128 layout blocks per size.

| Size | Median gain | 10% trimmed mean | Range of leave-one-out means | Holm sign p | Holm signed-rank p |
|---|---:|---:|---:|---:|---:|
| 4×4 | 16.17 | 20.49 | [20.48, 22.30] | 1.71e-7 | 1.66e-7 |
| 8×8 | 9.17 | 9.29 | [9.98, 12.39] | 0.0927 | 0.0391 |
| 16×16 | 11.67 | 11.29 | [9.53, 11.60] | 0.0253 | 0.0391 |

The mean remains positive after dropping any single layout; the trimmed means
also remain positive. The two-sided sign test, corrected across the three sizes,
does not establish a majority-win effect at 8×8. The signed-rank test is an
exploratory location/symmetry test rather than a test of the mean. Its three
adjusted probabilities are below 0.05, but neither test replaces the primary
analysis. Each exploratory test family is corrected separately. The 10th
percentile gains are −28.30, −49.33 and −57.07 goals: negative transfer is a
practical risk even where the population mean improves. The analysis is
reproducible with `audit_robustness.py` and recorded in
`data/derived/primary_robustness.csv`.

### 6.2 Development-selected configurations


| Size | Arm | ε | Bonus | Interval | Pilot | Mass | α | Q0 | Dev mean |
|---|---|---|---|---|---|---|---|---|---|
| 4 | calibrated | 0 | 0.02 | 50 | 256 | 10 | — | — | 239.85 |
| 4 | direct | 0.01 | 0.04 | 10 | — | — | — | — | 230.82 |
| 4 | adapted | 0 | 0.02 | 50 | 64 | 100 | — | — | 255.00 |
| 4 | q_learning | 0.05 | — | — | — | — | 0.2 | 0.0 | 148.12 |
| 4 | dyna | 0.05 | — | — | — | — | 0.03 | 0.0 | 200.67 |
| 8 | calibrated | 0.01 | 0.01 | 200 | 1024 | 10 | — | — | 358.20 |
| 8 | direct | 0.01 | 0.005 | 100 | — | — | — | — | 352.25 |
| 8 | adapted | 0.01 | 0.01 | 200 | 128 | 100 | — | — | 380.73 |
| 8 | q_learning | 0.01 | — | — | — | — | 0.3 | 1.0 | 101.78 |
| 8 | dyna | 0 | — | — | — | — | 0.2 | 1.0 | 209.44 |
| 16 | calibrated | 0.01 | 0.005 | 160 | 4096 | 10 | — | — | 353.62 |
| 16 | direct | 0.03 | 0.005 | 160 | — | — | — | — | 362.76 |
| 16 | adapted | 0.01 | 0.005 | 160 | 512 | 100 | — | — | 413.48 |
| 16 | q_learning | 0 | — | — | — | — | 0.3 | 1.0 | 21.43 |
| 16 | dyna | 0 | — | — | — | — | 0.3 | 1.0 | 111.84 |

Direct learning ignores the pilot and mass fields retained in its configuration schema. The additional transfer-only search selects mass 100 (the upper boundary) at every size and shorter pilots. It achieves mean goals 251.39, 374.44 and 444.97, with gains against direct of 32.06, 38.04 and 56.82. All three adapted-direct contrasts at T survive the horizon-family correction. This is not an equal-search comparison: it receives 30 extra configurations. No evaluation-based selection is used.

### 6.3 Mechanism and baselines

Each cell is calibrated minus comparator (goals), followed by the family-adjusted probability. Positive differences favor calibrated RL.


| Comparator | 4×4 | 8×8 | 16×16 |
|---|---|---|---|
| q_learning | +91.47 (p=3.28e-45) | +241.42 (p=5.99e-82) | +372.17 (p=1.72e-64) |
| dyna | +37.26 (p=2.73e-21) | +141.46 (p=5.7e-54) | +270.94 (p=7.37e-72) |
| frozen | +77.49 (p=1.69e-28) | +296.93 (p=1.6e-68) | +398.73 (p=4.56e-58) |
| same_pilot | +18.53 (p=1.92e-06) | +16.61 (p=6.42e-06) | +13.81 (p=0.00977) |
| raw | +96.78 (p=5.8e-33) | +79.37 (p=4.49e-23) | +40.76 (p=1.51e-10) |
| identical | +20.53 (p=7.24e-06) | +7.17 (p=0.362) | -0.08 (p=0.988) |
| matched_work | +25.54 (p=5.61e-07) | +10.69 (p=0.0612) | -5.16 (p=0.531) |
| adapted | -10.47 (p=0.00575) | -26.79 (p=2.27e-07) | -46.19 (p=8.59e-13) |

Continuing online model updates and replanning substantially outperform freezing the calibrated plan. The same-pilot zero-prior control supports a contribution of source information at all sizes; alignment also outperforms unaligned reuse. However, the identical-parameter and work-matched advantages are established only at 4×4 after multiplicity correction. The 16×16 matched-work point estimate is negative, with an interval including zero. The primary tuned result at that size cannot be attributed uniquely to calibration. The TD baselines are finite-grid tabular learners; Dyna attempts five random state-action updates and skips unvisited rows, not five guaranteed updates from a visited-row replay buffer. These results do not establish superiority over all TD or exploration methods.

### 6.4 Structural stress and calibration failure

Paired matched-calibrated minus direct goal counts (an asterisk denotes Holm-adjusted p < 0.05 within the regime family).


| Condition | 4×4 | 8×8 | 16×16 |
|---|---|---|---|
| permutation | +33.34* | +2.85 | +29.41 |
| noise | +21.17* | +16.62 | +0.28 |
| drift | +10.26* | +14.27* | +2.20 |
| identity | +28.42 | +23.95 | +34.04 |
| offgrid | +33.42* | +3.34 | -4.11 |
| heavy_noise | +30.80* | +19.23* | +2.29 |
| hard_drift | -0.05 | +6.85* | +0.46 |
| many_to_one | +8.34 | +13.23 | +3.61 |
| structured | +28.64* | +17.40* | +1.58 |

![4×4 stress](figures/stress_4.png)
![8×8 stress](figures/stress_8.png)
![16×16 stress](figures/stress_16.png)

No individual 16×16 matched regime contrast survives correction over the 54 regime comparisons, even though the predesignated average does. Under hard drift, adapted transfer loses 10.65 goals at 4×4 and 7.98 at 8×8, both supported after correction. Larger mass and shorter pilot change together; the loss is not uniquely attributable to either one. The many-to-one channel cannot be exactly represented by the bijective candidate family. The 8×8 adapted pipeline nevertheless gains 32.29 goals (Holm p=0.0286) under that mismatch; exact dominant-action correspondence is therefore not necessary for beneficial reuse.

At 16×16 moderate drift, the matched agent recovers the complete dominant-action vector on all 128 layouts but fails to reach any goal on 59/128 (46.09%); direct fails on 68/128 (53.13%), and the informed reference on 1/128 (0.78%). Under hard drift, the matched learner recovers 123/128 dominant-action vectors but fails to reach a goal on 85/128. Exact identification is insufficient for control. Sparse coverage, reward discovery, long paths and model error are plausible mechanisms, not individually established causes. The informed stationary policy is not a finite-horizon upper bound.

### 6.5 Horizon and sensitivity


| Size | T/4 | T/2 | T | 2T | 4T |
|---|---|---|---|---|---|
| 4 | +4.02* | +11.95* | +21.59* | +28.78* | +28.08 |
| 8 | -7.90* | -0.25 | +11.25 | +28.96* | +54.68* |
| 16 | -13.15* | -7.78* | +10.63 | +45.47* | +106.90* |

Asterisks here refer to the separate 30-comparison horizon family, not the primary family. The two larger maps initially show calibration opportunity cost; cumulative advantages at 4T are supported at 8×8 and 16×16. The 4×4 effect is inconclusive at 4T after correction. These policies are tuned at T, not individually tuned for each budget.

![4×4 horizon](figures/horizons_4.png)
![8×8 horizon](figures/horizons_8.png)
![16×16 horizon](figures/horizons_16.png)

The exploratory one-factor pilot sweep supports shorter pilots at every size (32, 64, 128 base steps scaled by area), while the longest pilot (512 base steps) produces an adjusted significant loss of 23.47 goals at 16×16. Increasing available source observations to 16× the base budget improves the mean advantage to +40.98, +48.83, +14.07; only the first two survive sensitivity-family correction. These are conditional on already available observations, not acquisition-inclusive comparisons. Full sensitivity intervals and adjusted probabilities are in `data/results/summary.csv`.

### 6.6 Computation and planning work


| Size | Cal calls | Direct calls | Matched-work calls | Cal median wall ms | Direct median wall ms |
|---|---|---|---|---|---|
| 4 | 75 | 400 | 75 | 5.780 | 22.239 |
| 8 | 75 | 160 | 75 | 44.828 | 77.352 |
| 16 | 375 | 400 | 375 | 1338.712 | 1399.534 |

The dedicated sequential timing stage records four layouts × four repeats × two methods per size. Median wall time is lower for the selected calibrated learners on this machine. Calibration is included; simulator construction and source collection are excluded. Nine of the 96 CPU-time records are zero despite the nanosecond API (Windows clock resolution); CPU times are not reliable for short-run comparison. Equal planning calls and sweeps do not equal total compute. No total compute-constrained superiority is claimed.

### 6.7 Acquisition-inclusive repeated deployment

First tested K with positive mean and Holm-adjusted p < 0.05 across all 108 acquisition contrasts. “—” means no supported positive gain among K ≤ 32.


| Size | Source budget | Restart-even | Restart-first | Continual |
|---|---|---|---|---|
| 4 | 512 | 8 | 8 | 8 |
| 4 | 2048 | 8 | 8 | 16 |
| 8 | 2048 | 32 | 32 | — |
| 8 | 8192 | 32 | 32 | 32 |
| 16 | 8192 | — | — | — |
| 16 | 32768 | — | — | — |

![4×4 acquisition](figures/acquisition_4.png)
![8×8 acquisition](figures/acquisition_8.png)
![16×16 acquisition](figures/acquisition_16.png)

At K=32, additional goals per deployment relative to the continual baseline are +15.74 and +24.72 at 4×4 (source 512/2,048); +6.72 and +11.30 at 8×8 (source 2,048/8,192); −9.16 and −22.37 at 16×16 (source 8,192/32,768). Both 4×4 differences and the higher-source 8×8 difference survive the family correction. At 16×16 the higher-source difference favors continual reuse (adjusted p=0.00384). No supported positive acquisition advantage is found at 16×16 against any comparator. Dedicated collection therefore has a conditional, not universal, rationale. The thresholds are first supported *tested* deployment counts, not estimated universal break-even values; the continual baseline uses a particular previous-log prefix and calibration strategy and is not optimized for every K or source size. All methods restart at each new deployment; only the designated reuse methods retain observations. Dependence across K and deployments is handled by layout-level averaging, not treating all deployment rows as independent.

## 7. Discussion and conclusion

The evidence answers the stated problem under the specified simulated distribution: source-conditioned model-based reinforcement learning improves expected goal completions against independently tuned immediate model learning for 16, 64 and 256 states. It combines observation-only statistical channel fitting with actual online reinforcement learning. Its advantage can be explained partially by the aligned prior and continued learning, but the matched-work and identical-parameter comparisons do not establish the same benefit at every size. More accurate calibration does not guarantee successful control, nor does collecting additional source data guarantee acquisition-inclusive value. Positive, negative and inconclusive comparisons are all retained in the archived tables.

Limitations: the physical layout is shared between source and target; the geometric successor structure is known; maps are sampled without duplicate layouts from one generator; one target shift/tape per layout and regime is used in the main evaluation; all hyperparameter grids are finite; planning and TD use a tile-only discounted surrogate; the informed reference is approximate and privileged; computation budgets are not matched end-to-end; the acquisition scenarios use independent shifts on the same map, and the continual comparator is one specific reuse rule. The nominal intervals are not simultaneous familywise intervals; adjusted p-values address the named comparison families. This is a conditional empirical coursework study, not a proof of universal transfer or a claim of state-of-the-art performance.

Potential improvements include adaptive pilot stopping, better reward discovery and exploration on large maps, robust source-prior weighting under dynamics drift, and a stronger multi-deployment memory strategy. The full archived campaign, readable source and reversible source provenance are included for independent reproduction. Statistical regeneration and bounded replay have been checked; the entire external training campaign has not been locally rerun. The complete 4×4 and 8×8 first evaluation layouts replayed exactly on the readable source, excluding timings. At 16×16, both primary agents replayed the first standard condition through T with matching checkpoints and planning work; a full-layout local replay exceeded the execution limit. GitHub publication and personal code verification remain required by the coursework guide.

## References

- [Gymnasium FrozenLake environment documentation](https://gymnasium.farama.org/environments/toy_text/frozen_lake/): simulator and action/reward semantics.
- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, second edition (2018), chapters 4, 6 and 8: dynamic programming, temporal-difference control and Dyna.
- The source code and frozen experimental protocol distributed with this project define the specific calibration, planning and evaluation procedures.
