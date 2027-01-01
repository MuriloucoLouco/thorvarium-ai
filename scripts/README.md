# Scripts Directory

Active CLI tools:

- `bench.js` — Unified benchmark and diagnostic suite (`--mode ab | ladder | puzzles | arsenal | autopsy`).
- `verify_parity.py` — PyTorch vs C++17 AVX2 numerical parity verifier (`< 1e-4`) for `ThorNet` v7 and v8 checkpoints.
- `collect_v8_expert.js` — Collects search-backed transition datasets on CPU for behavioral cloning warm-start.
- `analyze_v8_run.py` — Post-hoc analysis of GPU training telemetry (`metrics.csv`, `eval_probe_samples.npz`).
- `bench_engine.js` — Raw simulation throughput micro-benchmark (JS vs C++17).

Historical one-off evaluation and diagnostic scripts are preserved intact under `scripts/experiments/`.

For evaluation methodology and benchmark results, see [docs/04_TRAINING_AND_EVALUATION.md](../docs/04_TRAINING_AND_EVALUATION.md).
