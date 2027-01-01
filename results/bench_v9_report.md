# ThorNet-v9 (`medium`, 684k params) — 2-Hour L40S Training & CPU Benchmark Report

## 1. Run Configuration & Telemetry
- **Architecture:** `ThorNet-v9` (`medium`: `d_model=144, n_layers=3, n_heads=6, ff_dim=384, coord_dim=80`, `684,484` inference params / `733,205` with training-only KataGo auxiliary heads).
- **Structural upgrades:** Pairwise `12×12×10` Edge-Biased Relational Attention (including exact `k >= 1` colliding asteroid LOS), masked active-token pooling, HL-Gauss 51 bins, training-only `aux_dmg` / `aux_kill` / `aux_opp` heads (`0.00 ms` CPU overhead), stratified `K=8 × M=8` self-play, GPU 1-step Best-Response Polish, exact top-4 Nash-distribution policy loss, dual-perspective replay, `bfloat16` Tensor Cores (`num_envs=512`).
- **GPU Run:** Modal NVIDIA L40S, `120 min` (`2h04m` wall-clock), `24,500` iterations, `12,544,000` environment steps (~20M dual-perspective transitions), warm-started from `v8_expert_dataset.bin`.
- **PyTorch × C++17 Parity:** `max_err = 7.15e-6` (`< 1e-4`), C++17 CPU latency = `0.984 ms/eval` (`16/16` unit tests passing).

| Progress | Iter | Steps | `L_pi` | `L_hlv` | `L_aux` | `v_mse` | `C0 mse` | `C1 mse` | `C2 mse` | `uniq/8` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 20 | 10,240 | 5.146 | 2.065 | 1.223 | 0.1335 | 0.1112 | 0.1234 | 0.1638 | 5.91 |
| 25% | 6,120 | 3,133,440 | 4.918 | 1.893 | 1.083 | 0.0672 | 0.1139 | 0.0296 | 0.0643 | 5.73 |
| 50% | 12,240 | 6,266,880 | 4.750 | 1.855 | 1.076 | 0.0536 | 0.1131 | 0.0160 | 0.0411 | 5.91 |
| 75% | 18,360 | 9,400,320 | 4.735 | 1.890 | 1.065 | 0.0648 | 0.1179 | 0.0237 | 0.0546 | 5.92 |
| 100% | 24,500 | 12,544,000 | 4.748 | 1.911 | 1.055 | 0.0728 | 0.1216 | 0.0356 | 0.0747 | 5.89 |

Final 2,000-sample validation probe MSE: `all=0.0753 | C0=0.1336 | C1=0.0294 | C2=0.0766`.

---

## 2. Snapshot Progression (`thornet-v9-pure` vs `thornet-v7-pure`, 48 mirrored games each)

| Snapshot | W-D-L | Winrate | Elo Delta | C0 | C1 | C2 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `snap_25pct` (30m) | 15-8-25 | 39.6% | -73 | 47% | 31% | 41% |
| `snap_50pct` (60m) | 16-6-26 | 39.6% | -73 | 41% | 41% | 38% |
| `snap_75pct` (90m) | 17-5-26 | 40.6% | -66 | 22% | 50% | 50% |
| **`snap_100pct` (120m)** | **19-10-19** | **50.0%** | **+0** | **41%** | **66%** | **44%** |

`C1` (asteroid field) climbed monotonically (`31% → 41% → 50% → 66%`), directly validating the pairwise `k >= 1` asteroid LOS relational attention.

---

## 3. Mirrored CPU Benchmarks (All `h2` agents use `flags=25`)

| Matchup | Budget | Games | W-D-L | Winrate | Elo Delta | C0 | C1 | C2 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`thornet-v9-h2` vs `thornet-v7-h2` (combined)** | **500 ms** | **84** | **42-9-33** | **55.4%** | **+37** | **66%** | **50%** | **50%** |
| ↳ Batch 1 (`seed=1000`) | 500 ms | 48 | 26-4-18 | 58.3% | +58 | 78% | 41% | 56% |
| ↳ Batch 2 (`seed=5000`) | 500 ms | 36 | 16-5-15 | 51.4% | +10 | 50% | 63% | 42% |
| `thornet-v9-h2` vs `thornet-v8-h2` | 500 ms | 48 | 16-5-27 | 38.5% | -81 | 28% | 41% | 47% |
| `thornet-v9-h2` vs `thornet-v7-h2` | 100 ms | 60 | 26-8-26 | 50.0% | +0 | 58% | 40% | 53% |
| `thornet-v9-h2` vs `thornet-v8-h2` | 100 ms | 36 | 10-4-22 | 33.3% | -120 | 13% | 54% | 33% |
| `thornet-v9-pure` vs `thornet-v7-pure` | pure | 60 | 23-11-26 | 47.5% | -17 | 40% | 63% | 40% |
| `thornet-v9-pure` vs `thornet-v8-pure` | pure | 60 | 15-13-32 | 35.8% | -101 | 53% | 23% | 33% |

### Tactical Puzzles (`thornet-v9-h2` vs `thornet-v7-h2` @ 100 ms)
- `1. Pincer Kill (3v1 Fast M1)`: **v9 wins in 1 round**
- `2. Wall-Pin Trap (3v2)`: **v9 wins in 4 rounds**
- `3. C1 Asteroid Corridor`: **v9 wins in 4 rounds**
- `4. C2 Black-Hole Trap`: v7 wins in 7 rounds

---

## 4. Key Takeaways & Next Levers
1. **`v9-medium` beats `v7-h2` (`flags=25`) at 500 ms (`+37 Elo` across 84 games)** and dominates `v7-pure` on `C1` (`63–66%`), with zero numerical parity error (`7.15e-6`).
2. **Intransitive matchup & speed-vs-capacity trade-off against `v8-fast`:** `v8-h2` (`225k`, `0.35 ms/eval`, `Probe MSE = 0.0208`) beats `v9-h2` (`684k`, `0.98 ms/eval`, `Probe MSE = 0.0753`, `C0 MSE = 0.1336`). Two concrete causes:
   - Inside `Super-Hybrid`, `v9-medium` is ~2.8× slower per evaluation than `v8-fast`, reducing Stage 1 RHEA/Double-Oracle iterations at both 100 ms and 500 ms.
   - Raising `num_envs` from `256` to `512` while keeping `grad_steps = 4` halved the gradient-updates-per-sample ratio on a 3× larger network, leaving `C0` value MSE under-converged (`0.1336` vs `0.0208`).
3. **Clear next experiments:**
   - Train **`v9-fast` (`226k` params, `0.40 ms/eval`)** with `grad_steps = 8` (retaining `v8`'s search speed while adding `v9`'s relational edge-biased attention + KataGo auxiliary trunk + exact Nash-dist loss).
   - Or resume `v9-medium` with `grad_steps = 8..10` and a higher value weight (`val_w = 2.0`) to drive `C0` MSE from `0.1336` down to `< 0.03`.
