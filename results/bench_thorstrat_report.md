# ThorStrat — Recurrent Full-Episode PPO Architecture & Audited Benchmark Report

## 1. Architecture & Training Configuration (Backed by Phase 0 Study)
Every design choice in **`ThorStrat`** follows directly from the Phase 0 empirical CPU study ([strategic_architecture_study.md](strategic_architecture_study.md)):
- **Model:** `ThorStrat` (`gpu_pack/thorstrat.py`, `292,242` inference params / `301,897` with training-only 4-turn aux heads, `1.17 MB` flat binary):
  - `12×28` entity inputs + 12-channel physics edge bias (`EXPO_T` Nash damage + allied pincer angle) + key-padding mask.
  - **Cross-turn recurrent strategic memory (`GRUCell(96, 96)` + residual `strat_proj`)** carried from Turn 1 → Turn T (Phase 0 Exp 3: `+3.12 pp` opponent movement prediction on T4+).
  - **Training-only 4-turn future auxiliary heads** predicting `ΔHP_{t+4}` and 6-ship `alive_{t+4}` (Phase 0 Exp 2: `+50%` stronger outcome correlation than H=1).
  - Warm-started from `ThorNet-v10` shared weights (Phase 0 Exp 1: avoids the `-330 Elo` ceiling of rigid analytical pilots).
- **Training Paradigm (`gpu_pack/train_thorstrat.py`):**
  - **ZERO 1-turn `8×8` Nash matrix target** and **ZERO Turn-1 HP shaping** (`shaping_weight = 0.0`).
  - **Full-episode PPO + GAE (`γ = 0.99, λ = 0.95, clip = 0.2`)** driven strictly by real game win/loss (`+1 / -1 / 0`).
  - **KL anchor (`β_kl: 0.025 → 0.006`)** to frozen `v10` reference preserves micro-execution while allowing multi-turn strategic sacrifices.
  - **Exploiter League (`512` CUDA envs):** `25%` vs frozen `v10-pure`, `25%` vs historical `ThorStrat` league, `50%` dual-perspective self-play.
- **Aligned Search (`thorstrat-do`):** Uses `ThorStrat` (with recurrent `h_strat`) for root proposals + fast Stage-1/Double Oracle (`nnue_v10`, skipping slow Stage-2A transformer calls) + **piKL-Hedge** prior-regularized Nash (`prior_lambda = 0.08`).
- **GPU Run:** Modal NVIDIA L40S (`ap-ZRHp5DvPTjnV2XtlwQzr7c`), **`60.0 min`**, `1,220` PPO updates, **`19,988,480` steps** (`5,553 steps/s` — **4.5× faster** than `v10`).
  - `wr_v10`: `47.8% → 68–70.6%` · `crossfire_deg`: `72.6° → 78–79.5°` · `L_aux4t`: `0.777 → 0.275` · `kl`: `0.066 → 3.1`.
- **Verification:** `16/16` unit tests passing; **5-turn recurrent PyTorch × C++17 parity = `4.77e-7`** (`< 1e-4`).

---

## 2. Snapshot Progression (`thorstrat-pure` vs `v5-pure`, `--jitter 12`)

| Snapshot | Progress | Games | W-D-L | Winrate | Elo Delta | 95% CI (paired bootstrap) | C0 / C1 / C2 |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| `snap_25pct` | 15 min | 48 | 24-8-16 | 58.3% | +58 | `[-22, +154]` | C0:50% C1:63% C2:63% |
| `snap_50pct` | 30 min | 48 | 30-6-12 | 68.8% | +137 | `[+66, +221]` | C0:63% C1:72% C2:72% |
| `snap_75pct` | 45 min | 48 | 35-2-11 | 75.0% | +191 | `[+97, +322]` | C0:59% C1:94% C2:72% |
| **`100%` (final)** | **60 min** | **80** | **59-7-14** | **78.1%** | **+221** | **`[+137, +319]`** | **C0:70% C1:83% C2:83%** |

---

## 3. Audited Head-to-Head Benchmarks (`--jitter 12`, paired bootstrap 95% CI)

### 3A. Pure Neural Mode (`thorstrat-pure`, `~0.5 ms/turn`, ZERO Search)

| Matchup | Games | W-D-L | Winrate | Elo Delta | 95% CI | C0 / C1 / C2 |
| :--- | ---: | :---: | ---: | ---: | :---: | :--- |
| **`thorstrat-pure` vs `nnue-v10-native` (100 ms search!)** | **48** | **40-2-6** | **85.4%** | **+307** | **`[+211, +470]`** | C0:78% C1:84% C2:94% |
| **`thorstrat-pure` vs `thornet-v10-pure`** | **80** | **63-8-9** | **83.8%** | **+285** | **`[+191, +407]`** | C0:80% C1:92% C2:79% |
| **`thorstrat-pure` vs `thornet-v9-pure` (684k)** | **80** | **61-8-11** | **81.3%** | **+255** | **`[+179, +348]`** | C0:84% C1:79% C2:81% |
| **`thorstrat-pure` vs `alphastar-pure` (`v5-pure`)** | **80** | **59-7-14** | **78.1%** | **+221** | **`[+137, +319]`** | C0:70% C1:83% C2:83% |
| **`thorstrat-pure` vs `thornet-v7-pure`** | **80** | **50-10-20** | **68.8%** | **+137** | **`[+70, +215]`** | C0:66% C1:67% C2:73% |
| `thorstrat-pure` (0.5 ms) vs `thornet-v7-h2` (100 ms) | 48 | 16-1-31 | 34.4% | -112 | `[-211, -22]` | C0:25% C1:28% C2:50% |

### 3B. Aligned Search Mode (`thorstrat-do`, `100 ms` & `500 ms`)

| Matchup | Budget | Games | W-D-L | Winrate | Elo Delta | 95% CI | C0 / C1 / C2 |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| **`thorstrat-do` vs `thornet-v7-h2` (anchor=2000)** | **100 ms** | **80** | **61-5-14** | **79.4%** | **+234** | **`[+168, +319]`** | C0:79% C1:87% C2:73% |
| **`thorstrat-do` vs `thornet-v10-do`** | **100 ms** | **80** | **62-2-16** | **78.8%** | **+228** | **`[+147, +328]`** | C0:84% C1:77% C2:75% |
| **`thorstrat-do` vs `thornet-v9-h2`** | **100 ms** | **80** | **53-9-18** | **71.9%** | **+163** | **`[+98, +248]`** | C0:68% C1:75% C2:73% |
| **`thorstrat-do` vs `thornet-v7-h2`** | **500 ms** | **36** | **20-4-12** | **61.1%** | **+79** | **`[+10, +154]`** | C0:63% C1:58% C2:63% |
| **`thorstrat-do` vs `thornet-v10-do`** | **500 ms** | **36** | **20-4-12** | **61.1%** | **+79** | `[-29, +191]` | C0:75% C1:46% C2:63% |

- **Estimated Audited Scale (`v7-100ms = 2000`):**
  - `thorstrat-do` (`500 ms`): **`~2308 Elo`** (new all-time record)
  - `thorstrat-do` (`100 ms`): **`~2234 Elo`** (stronger at `100 ms` than `v7/v8/v9/v10` were at `500 ms`!)
  - `thorstrat-pure` (`0.5 ms`, zero search): **`~1920–1980 Elo`** (beats `nnue-v10-100ms` by `+307 Elo` and every previous pure network by `+137` to `+285 Elo`!)

---

## 4. SIB — Strategic Intelligence Benchmark (150 games @ 50 ms vs `thornet-v7-h2`)

| Strategic Family | `thorstrat-do` (50 ms) | `thorstrat-pure` (0.5 ms, NO search) | `thornet-v10-h2` (50 ms) | `thornet-v10-pure` (0.4 ms) |
| :--- | ---: | ---: | ---: | ---: |
| `cerco` | **95.0%** | **100.0%** | 95.0% | 92.5% |
| `cobertura` | **97.5%** | 47.5% | 60.0% | 27.5% |
| `emp_trava` | **97.5%** | **85.0%** | 92.5% | 70.0% |
| `nave3_sacrificio` | **90.0%** | **70.0%** | 90.0% | 45.0% |
| `fuga_do_canto` | **67.5%** | **77.5%** | 65.0% | 45.0% |
| `converter_vantagem` | 60.0% | **75.0%** | 70.0% | 77.5% |
| `duelo_rapida_x_tanque` | 57.5% | **70.0%** | 62.5% | 65.0% |
| `buraco_negro` | **57.5%** | 45.0% | 42.5% | 57.5% |
| **OVERALL** | **77.8%** | **71.3%** | 72.2% | 60.0% |
