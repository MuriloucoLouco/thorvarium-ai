# GPU Training Pack (`gpu_pack/`)

Unified CUDA simulation and PyTorch training stack for `ThorNet` (v7 and v8):

- `thorvarium_cuda.cu` — Batched CUDA 24-subframe physics simulator and fused `12×24` observation extractor.
- `cuda_env.py` — PyTorch C++/CUDA extension wrapper (`CudaThorvariumEnv`).
- `cfr.py` — Batched GPU Counterfactual Regret Minimization+ (`batched_cfr_plus`).
- `thornet.py` — Unified `ThorNet` model (`version=7` scalar `tanh` and `version=8` HL-Gauss 51 bins; `fast` ~225k and `large` ~1.22M presets; `.json`+`.bin` exporter).
- `train_thornet.py` — Unified GPU BC + self-play CFR+ trainer with telemetry (`metrics.csv`, `eval_probe_samples.npz`, 4 snapshots) and `--smoke-cpu` self-test.
- `modal_train.py` — Modal L40S remote runner for `train_thornet.py`.

All historical training scripts, model definitions (`AlphaStar v1–v5`, `AlphaZero v6`, standalone `v7`/`v8` scripts), and preflight checks are preserved under `gpu_pack/legacy/`.

For full mathematical details of the architectures and training loop, see [docs/03_NEURAL_ARCHITECTURES.md](../docs/03_NEURAL_ARCHITECTURES.md) and [docs/04_TRAINING_AND_EVALUATION.md](../docs/04_TRAINING_AND_EVALUATION.md).
