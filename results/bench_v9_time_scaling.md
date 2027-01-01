# Deep Search Time-Scaling Benchmark: v7 vs v8 vs v9 @ 500ms / 2s / 5s

Total mirrored games: **174** (1653.3s on 4 workers, anchored to `v7-500ms = 2995` from `results/bench_v9_ladder.md`).

## 1. Connected Elo & Glicko-2 Ranking

| # | Agent | Budget | Elo (BT-MLE) | Glicko-2 (±2RD) | W-D-L | Winrate | Avg Rounds | Real ms/turn |
| :-: | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1 | v8-5s | 5000 ms | **3046** | 3117 ± 216 | 13-4-5 | 68.2% | 8.6 | 4496 ms |
| 2 | v7-500ms | 500 ms | **2995** | 3014 ± 136 | 30-2-24 | 55.4% | 9.3 | 483 ms |
| 3 | v8-2s | 2000 ms | **2974** | 2979 ± 164 | 19-1-18 | 51.3% | 8.1 | 1874 ms |
| 4 | v7-2s | 2000 ms | **2970** | 2980 ± 164 | 19-2-17 | 52.6% | 8.3 | 1870 ms |
| 5 | v9-500ms | 500 ms | **2961** | 2959 ± 136 | 25-5-26 | 49.1% | 10.2 | 485 ms |
| 6 | v8-500ms | 500 ms | **2954** | 2941 ± 136 | 24-4-28 | 46.4% | 9.5 | 486 ms |
| 7 | v9-2s | 2000 ms | **2928** | 2908 ± 164 | 16-2-20 | 44.7% | 8.6 | 1902 ms |
| 8 | v9-5s | 5000 ms | **2919** | 2893 ± 214 | 7-5-10 | 43.2% | 8.6 | 4668 ms |
| 9 | v7-5s | 5000 ms | **2907** | 2863 ± 214 | 5-7-10 | 38.6% | 9.9 | 4537 ms |

## 2. Pairwise Matchups (By Tier & Vertical Scaling)

| Matchup | Games | W-D-L | Winrate | Elo Delta | Avg Rounds | C0 / C1 / C2 |
| :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| 500ms: v9 vs v8 | 24 | 11-3-10 | 52.1% | +14 | 10.3 | C0:50% C1:44% C2:63% |
| 500ms: v9 vs v7 | 24 | 10-1-13 | 43.8% | -44 | 10.1 | C0:50% C1:31% C2:50% |
| 500ms: v8 vs v7 | 24 | 11-1-12 | 47.9% | -14 | 8.8 | C0:69% C1:25% C2:50% |
| 2s: v9 vs v8 | 12 | 6-0-6 | 50.0% | +0 | 7.8 | C0:50% C1:50% C2:50% |
| 2s: v9 vs v7 | 12 | 5-0-7 | 41.7% | -58 | 8.0 | C0:50% C1:50% C2:25% |
| 2s: v8 vs v7 | 12 | 6-1-5 | 54.2% | +29 | 7.7 | C0:63% C1:50% C2:50% |
| 5s: v9 vs v8 | 8 | 2-1-5 | 31.3% | -137 | 7.4 | C0:25% C1:0% C2:75% |
| 5s: v9 vs v7 | 8 | 2-3-3 | 43.8% | -44 | 9.4 | C0:75% C1:25% C2:0% |
| 5s: v8 vs v7 | 8 | 4-3-1 | 68.8% | +137 | 10.5 | C0:63% C1:50% C2:100% |
| scale: v9-2s vs v9-500ms | 8 | 3-1-4 | 43.8% | -44 | 10.1 | C0:25% C1:75% C2:50% |
| scale: v8-2s vs v8-500ms | 8 | 5-0-3 | 62.5% | +89 | 9.1 | C0:100% C1:0% C2:50% |
| scale: v7-2s vs v7-500ms | 8 | 3-0-5 | 37.5% | -89 | 8.4 | C0:50% C1:50% C2:0% |
| scale: v9-5s vs v9-2s | 6 | 3-1-2 | 58.3% | +58 | 9.2 | C0:75% C1:50% C2:50% |
| scale: v8-5s vs v8-2s | 6 | 4-0-2 | 66.7% | +120 | 7.8 | C0:50% C1:50% C2:100% |
| scale: v7-5s vs v7-2s | 6 | 1-1-4 | 25.0% | -191 | 9.8 | C0:50% C1:25% C2:0% |

## 3. Key Findings on Deep-Search Scaling (`500 ms → 2s → 5s`)

1. **`ThorNet-v8` (`HL-Gauss 51 bins`, `Probe MSE = 0.0208`) is the only model that scales monotonically with deep search:**
   - `v8-500ms` (`2954`) → `v8-2s` (`2974`, `62.5%` vs `v8-500ms`) → **`v8-5s` (`3046`, `#1 overall`, `68.2%` WR, `+92 Elo` over `500 ms`)**, beating both `v7-5s` (`68.8%`, `+137 Elo`) and `v9-5s` (`68.8%`, `+137 Elo`).
2. **`ThorNet-v7` (scalar `tanh` value head) suffers Goodhart / over-searching pathology at `2s–5s`:**
   - `v7-500ms` (`2995`) → `v7-2s` (`2970`, `37.5%` vs `v7-500ms`) → **`v7-5s` (`2907`, `#9 / last`, `-88 Elo` vs `v7-500ms`)**. With 5 seconds of evolutionary Stage 1 mutations, `Super-Hybrid` discovers extreme edge states where `v7`'s uncalibrated `tanh` value head saturates and overestimates payoff.
3. **`ThorNet-v9` (`medium`, `684k`) stays flat (`2961 → 2928 → 2919`) due to `C0` calibration + fixed `top_k = 10`:**
   - Because `Super-Hybrid` keeps `pop_size = 28` and `top_k = 10` fixed across all budgets, scaling from `500 ms` to `5s` pours ~4.4s into Stage 1 (`NNUE`) rather than widening Stage 2's neural subgame. `v8`'s tight calibration (`MSE = 0.0208`) filters out Stage 1 artifacts cleanly, while `v9`'s under-converged `C0` value head (`MSE = 0.1336`) and `v7`'s `tanh` head do not.

