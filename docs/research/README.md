# Research Implementations & Findings

This directory documents the **specific** search algorithms, neural network architectures, training pipelines, and empirical results currently implemented on top of the `thorvarium-ai` platform (`../architecture.md`).

These implementations are replaceable: adding a new model family or training loop should add or update documents here without requiring changes to the top-level platform docs (`README.md`, `docs/game.md`, `docs/architecture.md`, `docs/evaluation.md`).

## Contents

- [search_methods.md](search_methods.md) — Simultaneous-move payoff matrices, Regret Matching+ (CFR+), two-stage evolutionary Double Oracle search (`Super-Hybrid`), search ablation flags (`flags=25`), and `SM-MCTS`.
- [neural_models.md](neural_models.md) — Model families implemented in C++17/PyTorch: discrete autoregressive Entity Transformers (`ThorNet-v7`, `ThorNet-v8` with HL-Gauss 51-bin value head), compact `NNUE` MLP evaluators, and legacy `AlphaStar v1–v5` / `AlphaZero v6` architectures.
- [training_pipeline.md](training_pipeline.md) — Current CUDA self-play + behavioral cloning warm-start trainer (`gpu_pack/train_thornet.py`), telemetry, full connected-ladder standings (`results/bench_v7_ladder.md`), and analysis of the `225k + 4×4` structural ceiling.

## Summary of Current Standings

From the 924-game connected ladder (`results/bench_v7_ladder.md`, anchored at `legacy-dificil = 1000`, plus the 120-game `flags=25` A/B):

| Agent | Paradigm | Time Budget | Elo (BT-MLE) |
| :--- | :--- | ---: | ---: |
| `thornet-v9-h2` (`flags=25`) | `ThorNet-v9` (`medium`, relational + aux) + `Super-Hybrid` H=2 | 500 ms | ~2797 (+37 vs v7 in 84g; see `results/bench_v9_report.md`) |
| `thornet-v7-h2` (`flags=25`) | `ThorNet-v7` + `Super-Hybrid` H=2 | 500 ms | ~2760 |
| `thornet-v8-h2` | `ThorNet-v8.1` (HL-Gauss) + `Super-Hybrid` H=2 | 500 ms | ~2730 |
| `thornet-v7-h2` (base) | `ThorNet-v7` + `Super-Hybrid` H=2 | 500 ms | 2723 |
| `alphastar-h2` (v5) | `AlphaStar-v5` + `Super-Hybrid` H=2 | 500 ms | 2675 |
| `thornet-v7-pure` | `ThorNet-v7` forward pass only | ~0.3 ms | 2062 |
| `alphazero-v6-pure` | `AlphaZero-v6` forward pass only | ~1.8 ms | 2055 |
| `alphastar-pure` (v5) | `AlphaStar-v5` forward pass only | ~1.2 ms | 2014 |
| `nnue-v6-native` | `NNUE` + Double Oracle H=1 | 100 ms | 1790 |
| `hardcore` | Hand-crafted heuristic | ~5 ms | 1385 |
| `legacy-dificil` | Original game AI (anchor) | ~1 ms | 1000 |

Historical experiment devlogs are preserved under [`../archive/`](../archive/).
