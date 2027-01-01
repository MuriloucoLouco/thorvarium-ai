# Scripts Directory

Command-line utilities for benchmarking, numerical verification, dataset generation, and training telemetry analysis.

## Active Scripts

- `bench.js` — Unified benchmark and diagnostic CLI supporting five modes: `--mode ab | ladder | puzzles | arsenal | autopsy`. See [docs/evaluation.md](../docs/evaluation.md).
- `verify_parity.py` — Checks numerical agreement (`< 1e-4` max absolute error) between PyTorch models and their C++17 native runtime equivalents. Run via `npm run verify:parity`.
- `bench_engine.js` — Raw simulation throughput micro-benchmark (JavaScript vs C++17). Run via `npm run bench:engine`.
- `collect_v8_expert.js` — Generates binary expert transition datasets on CPU for supervised warm-start training.
- `analyze_v8_run.py` — Reads training telemetry (`metrics.csv` and validation probe files) and reports loss/calibration diagnostics.

## `scripts/experiments/`

Preserves historical one-off benchmark, tuning, and diagnostic scripts from earlier iterations without deleting them. They are not required for standard workflows.
