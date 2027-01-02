# Research Implementations & Audited Findings

This directory documents the search algorithms, neural architectures, and training pipelines built on top of `thorvarium-ai` (`../architecture.md`).

## Audited Benchmark Standings (Post-Audit Protocol)

A 32,000-game independent audit identified three distortions in earlier ladders (`results/bench_v7_ladder.md`, `results/bench_v9_ladder.md`, `results/bench_v9_time_scaling.md`):
1. **Tail-anchor drift:** Anchoring at `legacy-dificil` (`hardcore` won `29-1-0`) injected `±200 Elo` of scale noise across runs.
2. **Search-vs-own-pure leakage:** Linking `vX-100ms` to `vX-pure` gave `99–100%` winrates because the search seeded opponent candidate `0` from its own deterministic network.
3. **Underpowered samples:** `6–8` games per cell in the `500 ms / 2s / 5s` study were far below the ~350–970 games required to resolve 30–50 Elo differences.

Under the audited protocol (420–240 mirrored games per matchup, paired bootstrap 95% CIs, zero self-leakage):

| Comparison | Budget | Games | Winrate | Direct Elo | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `v7-h2` vs `v8-h2` (pre-patch) | 100 ms | 420 | 51.4% | +10 | `[-17, +41]` (tie) |
| `v7-h2` vs `v9-h2` (pre-patch) | 100 ms | 420 | 45.7% | -30 | `[-60, +2]` (tie) |
| `v8-h2` vs `v9-h2` (pre-patch) | 100 ms | 420 | 49.9% | -1 | `[-30, +28]` (tie) |
| **Patched search (`nnue_v10` + DO fix + victory=2000) vs `v7-h2`** | **100 ms** | **240** | **63.1%** | **+93** | **`[+54, +132]`** |
| **Patched search vs `v8-h2`** | **100 ms** | **240** | **61.3%** | **+80** | **`[+41, +119]`** |
| **Patched search vs `v9-h2`** | **100 ms** | **240** | **62.5%** | **+89** | **`[+51, +127]`** |
| **Patched search vs `v7-h2`** | **500 ms** | **240** | **67.1%** | **+124** | **`[+80, +168]`** |

All three search fixes (`models/nnue_v10.json` 108-feature evaluator, initial `opp_pool` trimmed to `9` with Double Oracle expanding to `14`, terminal victory scale `2000`, and calibrated `est_fwd_ms`) are now active by default in the repository.

## Contents

- [search_methods.md](search_methods.md) — Simultaneous payoff matrices, CFR+, audited `Super-Hybrid` Double Oracle fixes, `nnue_v10` (108 features + Nash exposure), and `SM-MCTS`.
- [neural_models.md](neural_models.md) — `ThorNet-v7`, `v8`, `v9`, and **`ThorNet-v10`** (12×28 inputs with side/ship-3/edge-dist, key-padding mask, 12-channel Nash+pincer edge attention, 8-intention strategic plan head, exact HL-Gauss bin centers), plus `NNUE` and legacy families.
- [training_pipeline.md](training_pipeline.md) — GPU CUDA self-play, `v10` 4-mirror augmentation, decaying `0.70→0.90` outcome target blend, `grad_steps=8`, and SIB evaluation.

Historical devlogs are preserved under [`../archive/`](../archive/).
