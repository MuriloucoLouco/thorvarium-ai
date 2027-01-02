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
| **`ThorNet-v10` (`fast`, 227k) pure vs `v8-pure`** | **pure** | **80** | **61.9%** | **+84** | **`[+17, +163]`** |
| `ThorNet-v10` pure vs `v7-pure` / `v9-pure` | pure | 80 each | 53.1% / 50.6% | +22 / +4 | `[-48, +93]` / `[-70, +75]` |
| `ThorNet-v10` H=2 vs `v8-h2` / `v9-h2` / `v7-h2` | 100 ms | 80 each | 56.9% / 53.1% / 50.6% | +48 / +22 / +4 | `results/bench_v10_report.md` |
| **`ThorStrat` (recurrent full-episode PPO) pure vs `v10-pure`** | **pure** | **80** | **83.8%** | **+285** | **`[+191, +407]`** |
| **`ThorStrat` pure vs `v5-pure` / `v7-pure` / `v9-pure`** | **pure** | **80 each** | **78.1% / 68.8% / 81.3%** | **+221 / +137 / +255** | **`results/bench_thorstrat_report.md`** |
| **`ThorStrat` aligned DO vs `v7-h2` / `v10-do` / `v9-h2`** | **100 ms** | **80 each** | **79.4% / 78.8% / 71.9%** | **+234 / +228 / +163** | **`[+168, +319]` / `[+147, +328]` / `[+98, +248]`** |
| **`ThorStrat` aligned DO vs `v7-h2`** | **500 ms** | **36** | **61.1%** | **+79** | **`[+10, +154]`** |

All three search fixes (`models/nnue_v10.json` 108-feature evaluator, initial `opp_pool` trimmed to `9` with Double Oracle expanding to `14`, terminal victory scale `2000`, and calibrated `est_fwd_ms`) are now active by default in the repository. **`ThorStrat`** (recurrent `GRUCell` + 4-turn future auxiliary heads + full-episode PPO with zero 1-turn `8×8` matrix + piKL-Hedge aligned search) broke the H=1 plateau across every tier: **`77.8%` overall on SIB** (`thorstrat-do`, `cobertura: 97.5%`, `emp_trava: 97.5%`, `cerco: 95.0%`) and **`71.3%` overall with zero search** (`thorstrat-pure`, `cerco: 100.0%`, `fuga_do_canto: 77.5%`). Full details in `results/bench_thorstrat_report.md` and `results/strategic_architecture_study.md`.

### Audited Absolute Elo Ladder (`2,124` mirrored games — `results/bench_v10_ladder.md`)

Computed with the post-audit protocol (`v7-100ms = 2000` mid-ladder anchor, zero search-vs-own-pure leakage, `12 px` C0 jitter, per-turn randomized C2 black-hole destinations, Laplace prior `0.25`, 500× full-graph paired bootstrap 95% CIs, `χ² = 76.33` on `df = 29` across `47` edges):

| # | Agent | Elo (`v7-100ms=2000`) | 95% Bootstrap CI | SD | Legacy-Ref (`legacy=1000`*) | ms/turn |
| :-: | :--- | ---: | :---: | ---: | ---: | ---: |
| 1 | `v7-500ms` | **2229** | `[2134, 2345]` | ±53 | 2286 | 446.7 ms |
| 2 | `v8-500ms` | **2217** | `[2116, 2331]` | ±55 | 2274 | 448.5 ms |
| 3 | `v10-500ms` | **2195** | `[2111, 2308]` | ±50 | 2252 | 457.7 ms |
| 4 | `v9-500ms` | **2153** | `[2064, 2257]` | ±49 | 2210 | 477.0 ms |
| 5 | `v9-100ms` | **2045** | `[1986, 2109]` | ±30 | 2102 | 107.4 ms |
| 6 | `v10-100ms` | **2011** | `[1962, 2065]` | ±26 | 2068 | 103.2 ms |
| 7 | `v8-100ms` | **2000** | `[1949, 2052]` | ±26 | 2057 | 102.4 ms |
| 8 | `v7-100ms` | **2000** | `[2000, 2000]` | ±0 | 2057 | 102.0 ms |
| 9 | `v5-100ms` | **1931** | `[1867, 1993]` | ±33 | 1988 | 97.7 ms |
| 10 | `v5-pure` | **1866** | `[1794, 1937]` | ±36 | 1923 | 1.3 ms |
| 11 | `v7-pure` | **1838** | `[1777, 1891]` | ±28 | 1895 | 0.6 ms |
| 12 | `v10-pure` | **1794** | `[1738, 1846]` | ±28 | 1851 | 0.7 ms |
| 13 | `nnue-v10-100ms` | **1772** | `[1704, 1830]` | ±32 | 1829 | 54.6 ms |
| 14 | `v6-pure` | **1741** | `[1671, 1801]` | ±34 | 1798 | 3.5 ms |
| 15 | `v9-pure` | **1740** | `[1679, 1798]` | ±30 | 1797 | 1.5 ms |
| 16 | `v8-pure` | **1724** | `[1661, 1780]` | ±31 | 1781 | 0.5 ms |
| 17 | `nnue-v7-100ms` | **1650** | `[1561, 1729]` | ±40 | 1707 | 51.6 ms |
| 18 | `hardcore` | **1344** | `[1224, 1439]` | ±56 | 1401 | 9.4 ms |
| 19 | `legacy-dificil` | **943** | `[704, 1103]` | ±105 | 1000 | 0.2 ms |

> \*Shifting to `legacy-dificil = 1000` adds `+57` globally and inherits `±105` SD of tail-anchor uncertainty. All `500 ms` and `100 ms` ThorNet search agents now run on the audited `nnue_v10` + Double Oracle (`9 → 14`) + `victory = 2000` engine; full edge diagnostics are in `results/bench_v10_ladder.md`.

## Contents

- [search_methods.md](search_methods.md) — Simultaneous payoff matrices, CFR+, audited `Super-Hybrid` Double Oracle fixes, `nnue_v10` (108 features + Nash exposure), and `SM-MCTS`.
- [neural_models.md](neural_models.md) — `ThorNet-v7`, `v8`, `v9`, and **`ThorNet-v10`** (12×28 inputs with side/ship-3/edge-dist, key-padding mask, 12-channel Nash+pincer edge attention, 8-intention strategic plan head, exact HL-Gauss bin centers), plus `NNUE` and legacy families.
- [training_pipeline.md](training_pipeline.md) — GPU CUDA self-play, `v10` 4-mirror augmentation, decaying `0.70→0.90` outcome target blend, `grad_steps=8`, and SIB evaluation.

Historical devlogs are preserved under [`../archive/`](../archive/).
