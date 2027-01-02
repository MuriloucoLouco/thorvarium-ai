# 03. Neural Network Architectures & Serialization Format

## 1. Weight Serialization Format (`.json` + `.bin`)

All C++17 neural models (`ThorNet`, `AlphaStar`, `AlphaZero v6`) are stored as paired files `<name>.json` and `<name>.bin` rather than PyTorch `.pt` archives so the C++17 AVX2 inference engine can load models directly with zero Python or LibTorch runtime dependency:

- **`<name>.bin`:** Raw contiguous little-endian IEEE-754 `float32` tensor buffer. Every parameter tensor is flattened in row-major (`C`-order) and concatenated in a deterministic layer order. At runtime, Node.js reads the file into a `Float32Array` view over the Node `Buffer` (zero-copy) and passes the raw `const float*` pointer directly to C++.
- **`<name>.json`:** Structural header specifying `version`, `bin_file`, `total_floats`, architecture hyperparameters `cfg` (`d_model`, `n_heads`, `n_layers`, `ff_dim`, `coord_dim`, `value_bins`), ordered `layers` manifest (`name`, `shape`, `offset`, `length`), and training metadata.

`scripts/verify_parity.py` verifies exact numerical parity between PyTorch (`gpu_pack/thornet.py`) and the C++17 AVX2 runtime (`engine/native/nn/thornet_cpp.hpp`), asserting maximum absolute difference $< 10^{-4}$ across value, pooled embedding, and all autoregressive policy logits (measured: `1.53e-5` on `thornet_v7`, `5.48e-5` on `thornet_v8_fast`, `< 1e-6` on fresh exports).

Compact `NNUE` models (`models/nnue_v7.json`) contain only ~30k parameters and are stored as self-contained JSON files parsed by `CompactMLP` (`agents/hybrid/nn_core.js`).

---

## 2. Mode-Averaging in Continuous Policies (Why ThorNet Is Discrete Multimodal)

Early architectures (`AlphaStar v1–v5`, `AlphaZero v6`) parameterized movement and aim with unimodal Gaussian or `tanh`-bounded continuous outputs $\mu(s) \in \mathbb{R}^2$. In simultaneous-move tactical games, optimal responses are strongly **multimodal** (e.g., dodging either left around an asteroid at $-90^\circ$ or right at $+90^\circ$, or leading a target moving either north or south).

Minimizing MSE or negative log-likelihood with a unimodal Gaussian over a bimodal target distribution $\frac{1}{2}\delta(a_L) + \frac{1}{2}\delta(a_R)$ forces the mean $\mu$ to collapse to the arithmetic average $\frac{1}{2}(a_L + a_R)$ — which in Thorvarium often points straight into an asteroid, a black hole, or an incoming torpedo.

`ThorNet` (v7 and v8) eliminates mode-averaging by replacing continuous regression heads with **factorized discrete categorical distributions** over polar movement rings, target ship indices, intercept lead offsets, and weapon slots, coupled **autoregressively across the 3 ships**.

---

## 3. ThorNet-v7 & ThorNet-v8 (`gpu_pack/thornet.py`, `engine/native/nn/thornet_cpp.hpp`)

### 3.1 Entity-Token Input Tensor: $X \in \mathbb{R}^{12 \times 24}$
Every game state is canonicalized from the acting team's perspective into 12 fixed entity tokens of 24 `float32` features (`engine/native/core/features.hpp`, `gpu_pack/thorvarium_cuda.cu`):
- **Tokens `0..2`:** Allied ships 0, 1, 2 (alive flag, normalized $(x, y)$, velocity $(\Delta x, \Delta y)$, $\text{hp}/\text{hp}_{\max}$, chassis model, weapon 1/2 indicators, `disabled`, `cloaked`, `can_cloak`, distance to walls/black hole, global round & scenario encoding).
- **Tokens `3..5`:** Enemy ships 0, 1, 2 (same feature layout, perspective-mirrored).
- **Tokens `6..9`:** Up to 4 asteroid obstacles in scenario C1:
  - In **v7**, tokens `6..9` encode asteroid presence and center $(x_c, y_c)$.
  - In **v8** (`obs_version = 1`), features `3` and `4` of tokens `6..9` additionally encode the exact normalized AABB half-extents $(w / 2 / 700,\; h / 2 / 550)$ so the attention layers can compute line-of-sight occlusion and collision clearance.
- **Token `10`:** Black-hole token (active flag, center $(x_{\text{bh}}, y_{\text{bh}})$, radius $r_{\text{bh}}$).
- **Token `11`:** Global match summary token (round progress $r/32$, scenario one-hot, aggregate team HP ratio, alive counts).

### 3.2 Encoder Backbone (Pre-LayerNorm Entity Transformer)
Input tokens are projected to $d_{\text{model}}$ (`fast`: $d=96$, 4 heads, 2 layers, $d_{\text{ff}}=256$, ~220k params; `large`: $d=192$, 6 heads, 4 layers, $d_{\text{ff}}=512$, ~1.22M params):

$$
H^{(0)} = \text{Linear}_{24 \to d}(X) + E_{\text{type}}, \qquad E_{\text{type}} \in \mathbb{R}^{12 \times d}
$$

Each transformer block $\ell = 1 \dots L$ applies Pre-LayerNorm Multi-Head Self-Attention and a GELU feed-forward residual block:

$$
H^{(\ell)'} = H^{(\ell-1)} + \text{MHA}\bigl(\text{LN}_1^{(\ell)}(H^{(\ell-1)})\bigr)
$$

$$
H^{(\ell)} = H^{(\ell)'} + W_2^{(\ell)} \text{GELU}\bigl(W_1^{(\ell)} \text{LN}_2^{(\ell)}(H^{(\ell)'})\bigr)
$$

After final normalization $Z = \text{LN}_{\text{out}}(H^{(L)}) \in \mathbb{R}^{12 \times d}$, attention pooling produces a global context vector:

$$
\alpha = \text{softmax}\bigl(w_{\text{pool}}^\top Z^\top\bigr) \in \Delta_{12}, \qquad p = \sum_{k=0}^{11} \alpha_k Z_k \in \mathbb{R}^d
$$

### 3.3 Autoregressive Multimodal Policy Head
For each allied ship $s \in \{0, 1, 2\}$ sequentially, the policy head conditions on the ship's token embedding $Z_s$, the pooled global state $p$, and a running **team coordination context** $c_s \in \mathbb{R}^{d_{\text{coord}}}$ ($d_{\text{coord}} = 64$, initialized $c_0 = \mathbf{0}$):

$$
h_s = \text{GELU}\bigl(W_{\text{pol}} [Z_s \,\Vert\, p \,\Vert\, c_s] + b_{\text{pol}}\bigr) \in \mathbb{R}^d
$$

Four discrete categorical heads emit logits from $h_s$:
1. **Movement (`33` classes):** Index `0` = stay in place; indices `1..16` = 16 angles at $50\%$ max speed; indices `17..32` = 16 angles at $100\%$ max speed.
2. **Target (`3` classes):** Enemy ship slot $j \in \{0, 1, 2\}$, masked by `opp_alive` ($-\infty$ for dead enemies).
3. **Intercept Lead (`9` classes):** Relative lead offset applied to the chosen target's position/velocity vector (covering zero-lead, predictive velocity lead, and lateral trap offsets).
4. **Weapon Slot (`2` classes):** Equipped `arma1` (`0`) vs `arma2` (`1`).

After sampling (or taking argmax) $(m_s, t_s, l_s, w_s)$ for alive ship $s < 2$, the coordination context is updated via learned embeddings before decoding ship $s+1$:

$$
c_{s+1} = c_s + E_{\text{move}}(m_s) + E_{\text{tgt}}(t_s) + E_{\text{lead}}(l_s) + E_{\text{wep}}(w_s)
$$

This allows ship 1 and ship 2 to explicitly coordinate crossfire, pincer paths, and focus-fire with ship 0's already-committed plan. At inference time (`v7_sample_k_native`), sampling $K$ unique joint plans yields genuinely distinct multimodal tactical hypotheses rather than noisy perturbations around a single mean.

### 3.4 Value Head: Scalar `tanh` (v7) vs HL-Gauss 51 Bins (v8)
Both versions compute a hidden value representation $h_v = \text{GELU}(W_{v1} p + b_{v1}) \in \mathbb{R}^d$:

- **ThorNet-v7 (`value_bins = 1`):** Predicts a single scalar $v = \tanh(w_{v2}^\top h_v + b_{v2}) \in [-1, 1]$ trained with Huber / MSE regression loss.
- **ThorNet-v8 (`value_bins = 51`):** Implements **Histogram Loss with Gaussian smoothing (HL-Gauss)** (Farebrother et al., 2024). The value head outputs 51 logits $z \in \mathbb{R}^{51}$ over uniform bin edges $b_0, \dots, b_{51}$ spanning $[-1, 1]$ (width $\Delta = 2/51$, bin centers $c_k = -1 + (k + 0.5)\Delta$, smoothing $\sigma = 0.75\Delta$).
  - **Target distribution** for scalar target $y \in [-1, 1]$:

$$
q_k(y) = \Phi\!\left(\frac{b_{k+1} - y}{\sigma}\right) - \Phi\!\left(\frac{b_k - y}{\sigma}\right), \qquad \Phi(u) = \frac{1}{2}\left(1 + \text{erf}\!\left(\frac{u}{\sqrt{2}}\right)\right)
$$

  - **Training loss:** Cross-entropy $\mathcal{L}_v = -\sum_{k=0}^{50} q_k(y) \log \text{softmax}(z)_k$.
  - **Scalar expectation at inference:** $\hat{v} = \sum_{k=0}^{50} \text{softmax}(z)_k \, c_k \in [-1, 1]$.

Replacing scalar MSE with HL-Gauss eliminates gradient saturation near $\pm 1$ and improves value calibration on high-variance scenarios (measured C1 probe MSE dropped from `0.068` in v7 to `0.0208` in v8.1).

### 3.5 ThorNet-v9 Upgrades (Relational Edge-Biased Attention, Masked Pooling & Auxiliary Heads)
`ThorNet-v9` (`models/thornet_v9_medium.{json,bin}`, `medium` preset: `d_model=144, n_layers=3, n_heads=6, ff_dim=384, coord_dim=80`, `684,484` inference params, `0.98 ms/eval` in C++17 AVX2, parity `7.15e-6`) extends `v8` with three architectural additions:

1. **Pairwise Edge-Biased Attention ($E \in \mathbb{R}^{12 \times 12 \times 10}$):** Computed identically from `obs` in PyTorch (`compute_edge_features`) and C++17 (`V7NetCPP::compute_edge_features`). Channels encode signed relative displacement $(\Delta x / 620, \Delta y / 470)$, normalized distance $d / 778$, unit direction $(\cos\theta, \sin\theta)$, exact `los_blocked(i, j)` segment-AABB intersection against **colliding** asteroids (`k >= 1`, tokens `7..10`, matching `battle_engine.js`), AoE proximity flags (`dist <= 70` for Grenade, `dist <= 110` for EMP), team relation (`+1 / -1 / 0`), and `both_active`. A shared MLP (`10 → 32 → L·H`) projects $E$ into attention biases added to $Q K^\top / \sqrt{d_h}$ in every layer and head.
2. **Masked Active-Token Pooling:** Averages `final_norm(H)` strictly over active tokens (`obs[:, :, 0] > 0.5`), preventing empty asteroid slots in `C0`/`C2` from diluting ship representations.
3. **Training-Only Auxiliary Physics & Opponent Heads (`0.00 ms` CPU cost):** During GPU training, auxiliary heads on the trunk predict next-turn per-ship damage (`aux_dmg`, 6 floats), next-turn kills (`aux_kill`, 6 logits), and opponent 3-ship actions (`aux_opp_*`). All `aux_*` parameters are stripped during `.bin` export.

### 3.6 ThorNet-v10 (Physics-Aware Inputs, Key-Padding Mask, Nash Edges & Strategic Plan Head)
`ThorNet-v10` (`gpu_pack/thornet.py`, `engine/native/nn/thornet_cpp.hpp`, default `fast` preset: `d_model=96, n_layers=2, n_heads=4, ff_dim=256, coord_dim=64`, ~238k inference params) directly addresses every representation and architecture flaw identified by the 32,000-game audit:

1. **Enriched & Corrected `12 × 28` Input Tensor:** Fixes `asteroids[0]` phantom cover/mobility (`k >= 1` only) and appends 4 explicit features per token: `side` (`+1` Team 1 / `-1` Team 2), `is_ship3` (SWF `mortas2` rule ship), `ship3_alive`, and normalized distance to arena walls (`edge_dist_norm`).
2. **Key-Padding Attention Mask:** Adds `-1e4` attention bias to inactive key tokens (`obs[:, :, 0] <= 0.5`) in every layer, eliminating the `10–19%` attention previously wasted on empty slots.
3. **12-Channel Physics Edge-Biased Attention ($E \in \mathbb{R}^{12 \times 12 \times 12}$):** Extends v9's 10 geometric channels with exact interpolated **Nash damage per shot** (`EXPO_T[weapon][target_model][dist] / 300`, zeroed on `los_blocked` for Torpedo/Triple) and **allied pincer crossfire angle** around the enemy centroid.
4. **8-Intention Strategic Plan Head (`PLAN_BINS = 8`):** Predicts 8 high-level tactical intentions from `pooled` and initializes the autoregressive 3-ship coordination context via `ctx = plan_emb(plan_id)`.
5. **Exact HL-Gauss 51-Bin Centers:** Aligns bin expectation support to exact bin centers `-1 + (k + 0.5) * (2 / 51)` (`-0.9804 .. +0.9804`) with `sigma = 0.75 * bin_width` (`0.0294`).

---

## 4. NNUE (`agents/hybrid/nn_core.js`, `engine/native/core/features.hpp`)

`NNUE` (`models/nnue_v7.json`) is a compact 80-feature MLP (`80 → 128 → 64 → 1`, `tanh` output, ~19k parameters) evaluating hand-engineered tactical state features (per-ship HP, shield/EMP/cloak status, distance matrices, threat cones, wall/black-hole proximity, scenario flags).

- **Role:** Stage 1 evaluator inside `Super-Hybrid` (`~0.005 ms/eval` in C++ — ~60× faster than `ThorNet`).
- **Training:** Distilled via supervised regression against value targets generated by deeper neural/search teachers (`nnue_v7` distilled from `alphastar_v5` + search rollouts).

---

## 5. Legacy Architectures (`models/legacy/`, `gpu_pack/legacy/`)

Retained for historical benchmarking and ablation reproducibility:

- **AlphaStar v1–v5 (`engine/native/nn/alphastar_cpp.hpp`, `gpu_pack/legacy/model.py`):** Entity Transformer (~878k params in v5) with **unimodal continuous Gaussian** movement/aim heads. Reached `2014 Elo` pure and `2675 Elo` with 500 ms `Super-Hybrid`, but plateaued across v4→v5 due to mode-averaging in continuous heads and slower C++ forward pass (`~1.2 ms/eval` vs `0.31 ms/eval` for `ThorNet`).
- **AlphaZero v6 (`engine/native/nn/v6_net_cpp.hpp`, `gpu_pack/legacy/model_v6.py`):** Deeper Transformer using **Pre-RMSNorm**, **SwiGLU** feed-forward layers ($\text{SwiGLU}(x) = (\text{SiLU}(x W_g) \odot x W_u) W_d$, where $\text{RMSNorm}(x) = x / \sqrt{\frac{1}{d}\sum x_i^2 + \epsilon} \odot \gamma$), and an explicit **Bilinear Action-Value Critic** $Q(s, a_1, a_2) = \phi(s, a_1)^\top W_Q \psi(s, a_2)$ designed to predict the entire payoff matrix $U_{i,j}$ without physics simulation. Empirically (`results/bench_v7_ladder.md`), `v6-pure` reached `2055 Elo`, but its heavy inference cost (`~3.7M` params) and bilinear approximation error underperformed exact C++ physics rollouts paired with a fast `220k` `ThorNet`.
