# 04. Training Pipeline, Evaluation Methodology & Empirical Findings

## 1. Unified GPU Training Pipeline (`gpu_pack/train_thornet.py`)

`ThorNet-v7` and `ThorNet-v8` share a single GPU training loop (`--version 7|8`, `--preset fast|large`) backed by the batched CUDA simulator (`gpu_pack/thorvarium_cuda.cu`, `gpu_pack/cuda_env.py`). All rollouts, candidate matrix evaluations, CFR+ solves, and gradient updates execute in GPU VRAM (`NVIDIA L40S`, `B = 2048` parallel matches).

### 1.1 Phase A — Behavioral Cloning (BC) Warm-Start
Before RL self-play begins, the network is warm-started via supervised behavioral cloning on a binary expert dataset collected on CPU (`scripts/collect_v8_expert.js`, e.g. 15,816 search-backed transitions from `thornet-v7-h2` + `alphastar-h2` across C0/C1/C2):
- **Policy loss:** Sum of masked cross-entropies across the 3 ships' 4 discrete heads (`move`, `tgt`, `lead`, `wep`).
- **Value loss:** Scalar Huber loss (v7) or HL-Gauss 51-bin cross-entropy (v8) against discounted match outcomes + search equilibrium values.
- BC warm-start prevents early self-play collapse (ships spinning randomly or failing to fire) and anchors initial policy entropy.

### 1.2 Phase B — Batched Simultaneous-Move RL with CFR+ (`gpu_pack/cfr.py`)
Each RL iteration runs `B` parallel self-play episodes against a mixed opponent pool (current self + frozen league snapshots + BC anchor to prevent catastrophic forgetting and cyclic drift):

1. **Candidate Sampling (`K = 4` per team):** From the current state batch $s_t$, both Team 1 and Team 2 sample $K = 4$ unique autoregressive joint plans via `ThorNet.sample_k_unique(...)` (plan 0 = greedy argmax, plans $1..3$ = temperature-sampled unique plans).
2. **All-Pairs Physics & Value Matrix ($B \times 4 \times 4$):** The CUDA simulator executes all $K \times K = 16$ plan pairs in one batched kernel call, yielding next states $s'_{i,j}$ evaluated by the value head to form $U \in \mathbb{R}^{B \times 4 \times 4}$.
3. **Batched CFR+ Equilibrium (`batched_cfr_plus`):** Runs 80 alternating Regret Matching+ iterations in parallel over all $B$ matrices to obtain equilibrium mixed strategies $(x^*, y^*) \in \Delta_4 \times \Delta_4$ and equilibrium value $v_{\text{eq}} = (x^*)^\top U y^*$.
4. **Action Execution & Target Construction:** Both teams sample their executed plan from $(x^*, y^*)$ and advance the environment. At episode completion, each transition receives:
   - **Blended Value Target:**

$$
y_t = 0.70 \cdot z_{\text{disc}, t} + 0.30 \cdot v_{\text{eq}, t}
$$

   where $z_{\text{disc}, t} = \gamma^{T - t} R(s_T)$ is the discounted terminal game outcome ($\gamma = 0.99$) and $v_{\text{eq}, t}$ is the immediate CFR+ matrix equilibrium value.
   - **Nash-Weighted Policy Distillation:** Minimizes cross-entropy toward the CFR+ equilibrium distribution $x^*$ over the $K$ sampled plans, regularized by entropy bonus and KL/BC anchor weight to preserve multimodal diversity.

### 1.3 Telemetry & Checkpointing
Every training run writes structured artifacts for post-hoc CPU diagnosis (`scripts/analyze_v8_run.py`):
- `metrics.csv`: Per-iteration losses (`l_pi`, `l_v`), policy entropies per head, winrate vs league, and step throughput.
- `eval_probe_samples.npz`: Fixed stratified validation set across C0/C1/C2 recording predicted value vs ground-truth outcome for calibration MSE analysis.
- **4 periodic weight snapshots** (`25%`, `50%`, `75%`, `100%`) exported in `.json` + `.bin` format so CPU benchmarks can detect late-training overfitting or regression.

---

## 2. Evaluation Methodology (`scripts/bench.js`, `arena/rating.js`)

### 2.1 Mirrored Pairwise Scheduling
Every head-to-head comparison runs **mirrored pairs**: for each `(scenario, seed)` in C0, C1, C2, Agent A plays Team 1 vs Agent B as Team 2, and then sides are swapped on the exact same seed and scenario geometry. This cancels first-player/spawn-asymmetry variance.

### 2.2 Connected Bradley-Terry MLE + Glicko-2 Ladder
To place agents spanning $> 1700$ Elo on a single accurate scale without saturated 100% winrates, benchmarks use a **connected ladder** where each agent plays its nearest neighbors. `arena/rating.js` fits:
- **Bradley-Terry Maximum Likelihood Estimate (MLE):** Solves for latent log-strengths $\theta_i$ maximizing $\sum_{(i,j)} \left[w_{ij} \log \sigma(\theta_i - \theta_j) + \frac{d_{ij}}{2} \log(\sigma(\theta_i - \theta_j)\sigma(\theta_j - \theta_i))\right]$, converted to Elo via $E_i = E_{\text{anchor}} + \frac{400}{\ln 10}(\theta_i - \theta_{\text{anchor}})$ anchored at `legacy-dificil = 1000`.
- **Glicko-2 Rating Deviation ($\pm 2\text{RD}$):** Quantifies 95% confidence uncertainty per agent.

---

## 3. Empirical Results & Key Ablations

### 3.1 Full Connected Ladder (`results/bench_v7_ladder.md`, 924 mirrored games)
Anchored at `legacy-dificil = 1000`:

| Agent | Paradigm | Time Budget | Elo (BT-MLE) | Glicko-2 (±2RD) |
| :--- | :--- | ---: | ---: | ---: |
| `thornet-v7-h2` (`flags=25`) | ThorNet-v7 + Super-Hybrid H=2 | 500 ms | **~2760** | 2723 (+38 A/B) |
| `thornet-v7-h2` (base) | ThorNet-v7 + Super-Hybrid H=2 | 500 ms | **2723** | 2690 ± 42 |
| `alphastar-h2` (v5) | AlphaStar-v5 + Super-Hybrid H=2 | 500 ms | **2675** | 2641 ± 44 |
| `thornet-v7-h2` (base) | ThorNet-v7 + Super-Hybrid H=2 | 100 ms | **2591** | 2562 ± 45 |
| `alphastar-h2` (v5) | AlphaStar-v5 + Super-Hybrid H=2 | 100 ms | **2538** | 2510 ± 46 |
| `thornet-v7-pure` | ThorNet-v7 pure forward (no search) | ~0.3 ms | **2062** | 2039 ± 41 |
| `alphazero-v6-pure` | AlphaZero-v6 pure forward | ~1.8 ms | **2055** | 2030 ± 44 |
| `alphastar-pure` (v5) | AlphaStar-v5 pure forward | ~1.2 ms | **2014** | 1995 ± 42 |
| `nnue-v6-native` | NNUE + Double Oracle H=1 | 100 ms | **1790** | 1771 ± 48 |
| `hardcore` | Hand-crafted tactical heuristic | ~5 ms | **1385** | 1372 ± 52 |
| `legacy-dificil` | Original game AI (anchor) | ~1 ms | **1000** | 1000 ± 55 |

### 3.2 Search Refinement Ablation (`flags = 25`)
Controlled 120-game mirrored A/B between `thornet-v7-h2` with `flags = 25` (`SH_FLAG_AR_TURN2 | SH_FLAG_COORD_POLISH | SH_FLAG_NASH_COUNTER`) vs `flags = 0` at 500 ms yielded **+38 Elo** with zero additional hardware cost, promoting `flags = 25` to the default production configuration.

### 3.3 ThorNet-v8.1 Findings & The `225k + 4×4` Structural Ceiling
`ThorNet-v8.1` (`models/thornet_v8_fast.{json,bin}`, 224,706 params, 16.87M GPU steps, HL-Gauss 51 bins + C1 asteroid AABB `(half_w, half_h)`) achieved two concrete technical improvements over `v7`:
1. **Calibration:** C1 validation MSE dropped to `0.0208` with smooth bin distributions and no saturation.
2. **C2 Black-Hole Play:** Outperformed `v7` in C2 (`60%` pure, `57%` at 100 ms).

However, overall Elo across C0/C1/C2 tied `v7` (`~2730` vs `~2760` at 500 ms). Post-hoc telemetry analysis (`scripts/analyze_v8_run.py`) showed both losses and winrates plateaued well before 16.87M steps, identifying the **structural ceiling of the current `225k params + 4×4 CFR` regime**:
- **Capacity bottleneck:** A 2-layer, $d=96$ Transformer (~225k params) cannot simultaneously represent precise multi-ship geometric lead-aiming, obstacle occlusion, and 3-ship crossfire coordination across all 3 scenarios.
- **Training search width bottleneck:** Sampling only $K = 4$ candidates per team during GPU self-play limits the policy improvement operator to a $4 \times 4$ matrix; once the policy saturates on its own 4 proposals, CFR+ provides diminishing target signal.

Breaking past the ~2760 Elo ceiling requires scaling the neural architecture (`large` preset: ~1.22M params, 4 layers, $d=192$), widening GPU self-play matrices ($K = 8$ or $12$), and training against an explicit multi-archetype loadout pool (`scripts/bench.js --mode arsenal`).

### 3.4 ThorNet-v9 (`medium`, 684k params, 2-Hour L40S Run)
`ThorNet-v9` upgraded the GPU training loop (`gpu_pack/train_thornet.py`, `12.54M` steps / ~20M dual-perspective transitions in 2h on L40S using `bfloat16` Tensor Cores and `num_envs=512`) with:
- Stratified `K=8 × M=8` candidate sampling + `h2_top = 8` + 40 CFR+ iterations.
- **GPU 1-step Best-Response Polish:** Mutates top-2 support plans against the opponent's preliminary Nash mixture (strictly masked to alive enemy targets) and swaps in strictly improving counters.
- **Exact Top-4 Nash-Distribution Policy Loss + Dual-Perspective Replay:** Stores the top-4 Nash support plans (`uint8`) and normalized weights $\pi_k$, training with $\sum_{k=1}^4 \pi_k\,\text{CE}(\theta(s), a_k)$ across both `obs_own` and `obs_opp` on self-play environments, plus auxiliary physics/opponent losses (`0.25·dmg + 0.15·kill + 0.20·opp`).

**Empirical findings (`results/bench_v9_ladder.md`, `results/bench_v9_strategy_analysis.md`):**
- **Search amplification & 100 ms #1:** On the 696-game connected ladder, `v9-100ms` ranked **#1 in the 100 ms tier (`2878 Elo`, `+34` over `v7-100ms`, `+39` over `v8-100ms`)**, and `v9-500ms` (`2977 Elo`) finished in a statistical 3-way tie at the top with `v8-500ms` (`3001`) and `v7-500ms` (`2995`), while winning `+37 Elo` (`42-9-33`, `55.4%`) head-to-head vs `v7-500ms` across 84 mirrored games.
- **Pure-policy gap & behavioral bottlenecks:** `v9-pure` (`2120 Elo`, `-91` vs `v7-pure`) over-indexes on `TORPEDO` (`93%` usage, `GRENADE` only `6%`, `SHIELD < 1%`), hugs arena walls (`70–73%` of ship-turns), and sprints at `96.5%` max speed. Under search, `v9-h2` wins by combining focus-fire (`71%`), lowest-HP targeting (`57%`), Grenade pressure (`29%`), wider pincer angles (`73°`), and `C1` asteroid LOS (`66%` pure vs `v7`), but still suffers from under-converged `C0` value calibration (`Probe MSE = 0.1336` in `C0` vs `0.0294` in `C1`, caused by keeping `grad_steps=4` at `num_envs=512`), leading to occasional `-550 HP` burst-swing losses and blown Turn-5 leads (`17–25%` of losses).

### 3.5 ThorNet-v10 Training Protocol (Ready for Modal L40S)
`gpu_pack/train_thornet.py --version 10 --preset fast` adds four training-side fixes from the audit:
- **4-Mirror Data Augmentation (`id`, `flip_x`, `flip_y`, `flip_xy`):** Symmetrically flips `obs` coordinates/velocities and discrete movement/lead bins during gradient updates, curing the `0.83–0.96σ` mirror inconsistency measured in `v7`–`v9`.
- **Decaying Search-Value Blend:** Linearly anneals the value target from `0.70 * z_disc + 0.30 * eq_v` at start to **`0.90 * z_disc + 0.10 * eq_v`** at end of training so the value head converges to true game outcomes rather than its own search opinion.
- **Higher Replay Ratio (`grad_steps = 8` at `num_envs = 512`)** and **~238k `fast` baseline** (`~0.42 ms/eval` in C++17) so CPU inference stays fast inside `Super-Hybrid` and value calibration converges cleanly before any capacity scaling.
- **CUDA `v10` kernels (`get_obs_v10_gpu`, `eval_pairs_v10_gpu`, `step_v10_selfplay_gpu`):** Emit the full `12 × 28` state with `side`, `is_ship3`, `ship3_alive`, `edge_dist`, and `k >= 1` asteroid cover directly on GPU.
