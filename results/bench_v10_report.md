# ThorNet-v10 (`fast`, 227k params) — 2-Hour L40S Training & Audited CPU Benchmark Report

## 1. Run Configuration & Telemetry
- **Architecture:** `ThorNet-v10` (`fast`: `d_model=96, n_layers=2, n_heads=4, ff_dim=256, coord_dim=64`, `227,058` inference params / `250,339` with training-only KataGo auxiliary heads).
- **Upgrades:** `12×28` inputs (`side`, `is_ship3`, `ship3_alive`, `edge_dist_norm`, `k >= 1` asteroid cover fix), key-padding attention mask (`-1e4` on inactive tokens), 12-channel physics edge-biased attention (exact Nash `EXPO_T` damage + allied pincer angle), 8-intention Strategic Plan Head conditioning the 3-ship AR decoder, aligned HL-Gauss 51-bin centers (`sigma = 0.75 * bin_width`), 4-mirror data augmentation, decaying `0.70/0.30 → 0.90/0.10` outcome target blend, `grad_steps=8`, `bf16` Tensor Cores (`num_envs=512`, `K=8×M=8`, `h2_top=8`).
- **GPU Run:** Modal NVIDIA L40S, `120 min` (`2h06m` wall-clock), `17,460` iterations, `8,939,520` environment steps (~14.3M dual-perspective transitions, `139,680` gradient steps).
- **PyTorch × C++17 Parity:** `max_err = 1.43e-5` (`< 1e-4`), C++17 CPU latency = `0.415 ms/eval`, `16/16` unit tests passing.

| Progress | Iter | Steps | `L_pi` | `L_hlv` | `L_aux` | `v_mse` | `C0 mse` | `C1 mse` | `C2 mse` | `uniq/8` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 20 | 10,240 | 5.616 | 2.053 | 1.272 | 0.0964 | 0.0779 | 0.1256 | 0.0818 | 6.23 |
| 25% | 4,360 | 2,232,320 | 4.849 | 1.652 | 1.066 | 0.0804 | 0.0922 | 0.0590 | 0.0903 | 5.94 |
| 50% | 8,720 | 4,464,640 | 4.748 | 1.580 | 1.061 | 0.0782 | 0.1096 | 0.0369 | 0.0932 | 5.92 |
| 75% | 13,080 | 6,696,960 | 4.707 | 1.555 | 1.062 | 0.0852 | 0.0968 | 0.0546 | 0.1044 | 5.75 |
| 100% | 17,460 | 8,939,520 | 4.667 | 1.550 | 1.038 | 0.1044 | 0.1240 | 0.0697 | 0.1236 | 5.67 |

---

## 2. Snapshot Progression (`v10-pure` vs `v7-pure`, 48 mirrored games each, `--jitter 12`)

| Snapshot | W-D-L | Winrate | Elo Delta | 95% CI (paired bootstrap) | C0 / C1 / C2 |
| :--- | :---: | ---: | ---: | :---: | :--- |
| `snap_25pct` (31m) | 14-3-31 | 32.3% | -129 | `[-211, -51]` | C0:34% C1:31% C2:31% |
| `snap_50pct` (61m) | 11-6-31 | 29.2% | -154 | `[-255, -81]` | C0:31% C1:16% C2:41% |
| `snap_75pct` (90m) | 20-8-20 | 50.0% | +0 | `[-97, +97]` | C0:50% C1:31% C2:69% |
| **`snap_100pct` (120m)** | **23-10-15** | **58.3%** | **+58** | **`[-22, +145]`** | **C0:53% C1:66% C2:56%** |

---

## 3. Audited Head-to-Head Benchmarks (`--jitter 12`, paired bootstrap 95% CI)

All `h2` agents share the audited `nnue_v10` (108-feat) + Double Oracle (`9 → 14`) + `victory = 2000` search engine.

| Matchup | Budget | Games | W-D-L | Winrate | Elo Delta | 95% CI | C0 / C1 / C2 |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| **`v10-pure` vs `v8-pure`** | **pure** | **80** | **46-7-27** | **61.9%** | **+84** | **`[+17, +163]`** | **C0:54% C1:58% C2:75%** |
| `v10-pure` vs `v7-pure` | pure | 80 | 33-19-28 | 53.1% | +22 | `[-48, +93]` | C0:55% C1:54% C2:50% |
| `v10-pure` vs `v9-pure` (684k) | pure | 80 | 33-15-32 | 50.6% | +4 | `[-70, +75]` | C0:38% C1:63% C2:52% |
| `v10-h2` vs `v8-h2` | 100 ms | 80 | 39-13-28 | 56.9% | +48 | `[-30, +117]` | C0:61% C1:52% C2:58% |
| `v10-h2` vs `v9-h2` | 100 ms | 80 | 36-13-31 | 53.1% | +22 | `[-35, +75]` | C0:50% C1:48% C2:62% |
| `v10-h2` vs `v7-h2` | 100 ms | 80 | 36-9-35 | 50.6% | +4 | `[-70, +75]` | C0:45% C1:46% C2:62% |
| `v10-h2` vs `v7-h2` | 500 ms | 48 | 18-5-25 | 42.7% | -51 | `[-137, +36]` | C0:44% C1:47% C2:38% |

---

## 4. SIB — Strategic Intelligence Benchmark (150 games each @ 50 ms vs `thornet-v7-h2`)

| Family | `thornet-v10-h2` (50 ms) | `thornet-v10-pure` (0.4 ms) |
| :--- | ---: | ---: |
| `cerco` | **95.0%** | **92.5%** |
| `emp_trava` | **92.5%** | 70.0% |
| `nave3_sacrificio` | **90.0%** | 45.0% |
| `converter_vantagem` | **70.0%** | **77.5%** |
| `fuga_do_canto` | **65.0%** | 45.0% |
| `duelo_rapida_x_tanque` | **62.5%** | **65.0%** |
| `cobertura` | **60.0%** | 27.5% |
| `buraco_negro` | 42.5% | **57.5%** |
| **OVERALL** | **72.2%** | **60.0%** |
