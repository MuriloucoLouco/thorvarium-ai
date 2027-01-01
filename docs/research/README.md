# Research Implementations & Findings

This directory documents the **specific** search algorithms, neural network architectures, training pipelines, and empirical results currently implemented on top of the `thorvarium-ai` platform (`../architecture.md`).

These implementations are replaceable: adding a new model family or training loop should add or update documents here without requiring changes to the top-level platform docs (`README.md`, `docs/game.md`, `docs/architecture.md`, `docs/evaluation.md`).

## Contents

- [search_methods.md](search_methods.md) — Simultaneous-move payoff matrices, Regret Matching+ (CFR+), two-stage evolutionary Double Oracle search (`Super-Hybrid`), search ablation flags (`flags=25`), and `SM-MCTS`.
- [neural_models.md](neural_models.md) — Model families implemented in C++17/PyTorch: discrete autoregressive Entity Transformers (`ThorNet-v7`, `ThorNet-v8` with HL-Gauss 51-bin value head), compact `NNUE` MLP evaluators, and legacy `AlphaStar v1–v5` / `AlphaZero v6` architectures.
- [training_pipeline.md](training_pipeline.md) — Current CUDA self-play + behavioral cloning warm-start trainer (`gpu_pack/train_thornet.py`), telemetry, full connected-ladder standings (`results/bench_v7_ladder.md`), and analysis of the `225k + 4×4` structural ceiling.

## Summary of Current Standings

From the 696-game connected ladder (`results/bench_v9_ladder.md`, anchored at `legacy-dificil = 1000`, all `h2` agents using `flags=25`):

| Agent | Paradigm | Time Budget | Elo (BT-MLE) | Glicko-2 (±2RD) |
| :--- | :--- | ---: | ---: | ---: |
| `v8-500ms` | `ThorNet-v8.1` (HL-Gauss, 225k) + `Super-Hybrid` H=2 | 500 ms | **3001** | 3026 ± 106 |
| `v7-500ms` | `ThorNet-v7` (220k) + `Super-Hybrid` H=2 | 500 ms | **2995** | 3015 ± 94 |
| `v9-500ms` | `ThorNet-v9` (`medium`, 684k, relational + aux) + `Super-Hybrid` H=2 | 500 ms | **2977** | 2983 ± 94 |
| `v5-500ms` | `AlphaStar-v5` + `Super-Hybrid` H=2 | 500 ms | **2958** | 2943 ± 146 |
| **`v9-100ms`** | **`ThorNet-v9` (`medium`) + `Super-Hybrid` H=2** | **100 ms** | **2878** | **2894 ± 110** |
| `v7-100ms` | `ThorNet-v7` + `Super-Hybrid` H=2 | 100 ms | **2844** | 2844 ± 96 |
| `v8-100ms` | `ThorNet-v8.1` + `Super-Hybrid` H=2 | 100 ms | **2839** | 2829 ± 110 |
| `v5-100ms` | `AlphaStar-v5` + `Super-Hybrid` H=2 | 100 ms | **2816** | 2802 ± 204 |
| `v7-pure` | `ThorNet-v7` forward pass only | ~0.3 ms | **2211** | 2247 ± 90 |
| `v8-pure` | `ThorNet-v8.1` forward pass only | ~0.3 ms | **2179** | 2164 ± 116 |
| `v5-pure` | `AlphaStar-v5` forward pass only | ~1.2 ms | **2132** | 2150 ± 114 |
| `v9-pure` | `ThorNet-v9` (`medium`) forward pass only | ~1.0 ms | **2120** | 2076 ± 104 |
| `nnue-v7-100ms` | `NNUE` + Double Oracle H=1 | 100 ms | **1949** | 1962 ± 150 |
| `v6-pure` | `AlphaZero-v6` forward pass only | ~1.8 ms | **1925** | 1799 ± 210 |
| `hardcore` | Hand-crafted heuristic | ~5 ms | **1591** | 1567 ± 184 |
| `legacy-dificil` | Original game AI (anchor) | ~1 ms | **1000** | 807 ± 296 |

For the full turn-by-turn strategic autopsy of `ThorNet-v9` (winning strategies, failure patterns, and arsenal matrix), see [`../../results/bench_v9_strategy_analysis.md`](../../results/bench_v9_strategy_analysis.md).

For deep-search time-scaling (`500 ms` / `2s` / `5s`, 174 mirrored games comparing `v7`, `v8`, and `v9`), see [`../../results/bench_v9_time_scaling.md`](../../results/bench_v9_time_scaling.md) — where `v8-5s` reaches **3046 Elo** (`+92 Elo` over `v8-500ms`, `#1 overall`) due to HL-Gauss value calibration (`MSE = 0.0208`), while `v7-5s` degrades (`2907 Elo`) from scalar `tanh` over-searching.

Historical experiment devlogs are preserved under [`../archive/`](../archive/).
