# Budget-Constrained Goal-Reaching under Unknown Action Remapping

Model-based reinforcement learning with calibrated source experience, using a single sparse navigation implementation for 4×4, 8×8 and 16×16 maps.

This is the completed unified coursework project. All results derive from the frozen campaign in `protocol.json`; the complete returned dataset is archived in `data/results/`. The matched calibrated agent improves mean target goals by 9.84%, 3.34% and 2.74% over separately tuned direct learning on 4×4, 8×8 and 16×16 maps (all three primary Holm-adjusted p < 0.05). See [REPORT.md](REPORT.md) for qualifications, negative outcomes and all experimental settings.

## Installation and checks

Python 3.12 or 3.13 is recommended. The runner uses CPU-based Numba kernels.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -v
python run.py all --smoke --workers 2 --output smoke_results
```

Linux / WSL:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -v
python run.py all --smoke --workers 2 --output smoke_results
```

## Verify the included results

```bash
python verify.py --results data/results
python audit_statistics.py --results data/results
python audit_statistics.py --results data/results --replay-side 4
python audit_statistics.py --results data/results --replay-primary-side 16
python audit_robustness.py --results data/results
```

The first command validates manifests, source provenance, frozen protocol, all result shards and the six reconstructed data tables. The statistics audit independently verifies the complete contrast family, recomputes every contrast and descriptive performance summary, and optionally executes an entire evaluation layout or the two primary learners at T. The robustness audit checks acquisition and timing invariants and recomputes exploratory distribution statistics. No command rewrites the archived results.

### Source provenance

The campaign was executed before this final readability refactor. The current
code differs in comments, formatting and local variable names only. Run
`python provenance.py` to reverse the changes in memory, recover the exact six
executed source hashes, and compare Python syntax trees after reversing the
renames. `data/source_provenance.json` stores reversible edits, not a second
runnable implementation. The archived protocol retains its original hashes;
a fresh run uses the current hashes and a separate output directory. Do not
resume a pre-refactor output folder with the readable runner.

## Full campaign

```bash
python run.py all --workers 12 --output unified_results
```

The full protocol contains 480 distinct development/evaluation layouts, 195,360 result rows, and 291 paired contrasts. Some acquisition rows are reused trajectory prefixes, not independent simulations. Long-horizon evaluation extends to 256,000 target steps on 16×16 maps. The workload is much larger than the smoke test. Start with 8–12 workers; each worker uses one numerical-library thread, and the acquisition stage may use several hundred MiB per worker for shared tapes and traces. Reduce workers if memory pressure or thermal throttling becomes significant.

The stages can be run separately in the following order:

```bash
python run.py develop --workers 12 --output unified_results
python run.py adapt --workers 12 --output unified_results
python run.py evaluate --workers 12 --output unified_results
python run.py sensitivity --workers 12 --output unified_results
python run.py amortize --workers 12 --output unified_results
python run.py timing --workers 1 --output unified_results
python run.py summarize --output unified_results
python run.py pack --output unified_results
```

The timing stage runs sequentially regardless of the worker option. Close other intensive applications for this stage if possible. It uses alternating order and warmed kernels; it is still a descriptive measurement, not a hardware-independent compute budget.

To resume, repeat the exact same command with the same output directory and smoke setting. Worker counts may change. Completed layout shards are checksummed and validated; a corrupted shard is rejected rather than silently ignored. To regenerate a rejected shard, preserve a copy for diagnosis and remove that shard before resuming. Do not edit `protocol.json` or executable source during a campaign. If the code changes, use a new output directory.

When complete, the runner creates **`unified_results_return.zip`** next to the results folder. Use a separate results directory for reproduction; never overwrite `data/results/`. A partial run may be packed but is not a completed scientific dataset. Do not mix engineering smoke results with the full campaign.

Optional result checks and figures:

```bash
python verify.py --results unified_results
python plot_results.py --results unified_results --output reproduced_figures
```

## Repository guide

- [REPORT.md](REPORT.md): problem, algorithm, frozen protocol, complete results and limitations.
- [CODE_GUIDE.md](CODE_GUIDE.md): implementation walkthrough.
- [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md): original coursework criteria.
- [protocol.json](protocol.json): exact map banks and configuration grids.
- `src/`: the sole simulator, calibration, planning and learner implementation.
- `run.py`: development, evaluation, sensitivity, amortization, timing and statistics.
- `tests/`: mathematical and budget regression tests.
- `verify.py`: source integrity and optional result semantic verification.
- `plot_results.py`: figures generated from complete results, outside the archived dataset.
- `audit_statistics.py`: independent CSV-based statistics and optional evaluation replay.
- [data/README.md](data/README.md): result schemas and provenance.
- `figures/`: generated scientific figures.

No legacy implementation or previous benchmark results are included. The full dataset is byte-identical to the returned campaign; the executed source bytes are recoverable through reversible provenance. Personal code verification and GitHub publication are required by the coursework guide and are not claimed to have been completed.
