# Budget-Constrained Goal-Reaching under Unknown Action Remapping

Model-based reinforcement learning with calibrated source experience, using a single sparse navigation implementation for 4×4, 8×8 and 16×16 maps.

This is the **unified experimental release**, not a completed results release. The scientific report will be finalized using only the results of the frozen campaign in `protocol.json`. Reduced smoke tests must never be used as scientific evidence.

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

When complete, the runner creates **`unified_results_return.zip`** next to the results folder. Return this archive for statistical review and final report integration. If an incomplete run must be shared, use `python run.py pack --output unified_results`; label the archive as partial. Do not return `.venv`, caches, or the separate smoke results as scientific evidence.

Optional result checks and figures:

```bash
python verify.py --results unified_results
python plot_results.py --results unified_results
```

## Repository guide

- [REPORT.md](REPORT.md): problem, algorithm and frozen scientific protocol; results pending.
- [CODE_GUIDE.md](CODE_GUIDE.md): implementation walkthrough.
- [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md): original coursework criteria.
- [protocol.json](protocol.json): exact map banks and configuration grids.
- `src/`: the sole simulator, calibration, planning and learner implementation.
- `run.py`: development, evaluation, sensitivity, amortization, timing and statistics.
- `tests/`: mathematical and budget regression tests.
- `verify.py`: source integrity and optional result semantic verification.
- `plot_results.py`: figures generated only from newly completed results.

No legacy implementation or previous benchmark results are included. The package is a runnable experiment, not yet a final coursework submission. Review and publish the completed project only after the full campaign and personal source-code verification.
