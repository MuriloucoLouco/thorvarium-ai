# GPU Training Pack (`gpu_pack/`)

Batched CUDA simulation and PyTorch training workspace for GPU-accelerated self-play and supervised training.

## Structure

### Reusable simulation & solver layer
- `thorvarium_cuda.cu` — CUDA implementation of the 24-subframe game physics and batched state observation extraction.
- `cuda_env.py` — PyTorch C++/CUDA extension wrapper exposing parallel GPU environments.
- `cfr.py` — Batched GPU Regret Matching+ (CFR+) solver for normal-form payoff matrices.

### Current training stack
- `thornet.py` — PyTorch implementation and `.json`+`.bin` exporter for the current neural architecture (`--version 7|8`, `--preset fast|large`).
- `train_thornet.py` — Unified GPU trainer supporting behavioral cloning warm-start, self-play, telemetry logging, periodic snapshots, and a CPU smoke test (`--smoke-cpu`).
- `modal_train.py` — Remote GPU runner wrapper for Modal.

### `gpu_pack/legacy/`
Preserves earlier model definitions, training scripts, and preflight checks intact for reproducibility.

## Common Commands

```bash
# Quick CPU sanity check (no GPU required)
npm run train:thornet -- --smoke-cpu

# Verify PyTorch vs C++17 numerical parity
npm run verify:parity
```

For details on the current training algorithm and findings, see [docs/research/training_pipeline.md](../docs/research/training_pipeline.md).
