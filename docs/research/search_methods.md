# 02. Search Algorithms & Game-Theoretic Planning

## 1. Simultaneous-Move Normal-Form Games

In turn-based sequential games (chess, Go), minimax / Alpha-Beta search computes $\max_a \min_b V(s, a, b)$ because the second player observes $a$ before choosing $b$. In Thorvarium 2, both teams commit to their turn plans simultaneously. Solving a single turn therefore corresponds to solving a **two-player zero-sum matrix game** (normal-form game).

Given a finite set of candidate joint plans for Team 1, $\mathcal{P}_1 = \{p_1, \dots, p_M\}$, and for Team 2, $\mathcal{P}_2 = \{q_1, \dots, q_N\}$, we evaluate every pair $(p_i, q_j)$ by simulating the deterministic turn transition $s_{i,j} = T(s, p_i, q_j)$ and scoring the resulting state with an evaluation function $V(s_{i,j}) \in [-1, 1]$. This yields the payoff matrix:

$$
U \in \mathbb{R}^{M \times N}, \qquad U_{i,j} = V\bigl(T(s, p_i, q_j)\bigr)
$$

By von Neumann's minimax theorem, the game has a unique minimax value $v^*$ achieved by a pair of mixed strategies $(x^*, y^*) \in \Delta_M \times \Delta_N$ (a **Nash equilibrium**):

$$
v^* = \max_{x \in \Delta_M} \min_{y \in \Delta_N} x^\top U y = \min_{y \in \Delta_N} \max_{x \in \Delta_M} x^\top U y
$$

where $\Delta_M = \{x \in \mathbb{R}_{\ge 0}^M : \sum_{i=1}^M x_i = 1\}$. At runtime, Team 1 samples its executed plan $p_i \sim x^*$. Because $x^*$ guarantees expected value at least $v^*$ against *any* column strategy $y \in \Delta_N$, the opponent cannot exploit Team 1 even with perfect knowledge of $x^*$.

---

## 2. Regret Matching+ (CFR+) Solver

Solving $U \in \mathbb{R}^{M \times N}$ via linear programming is unnecessary when an iterative no-regret solver converges in microseconds inside C++ or CUDA. Both CPU (`agents/search/tactical_eval.js`, `engine/native/search/super_hybrid.hpp`) and GPU (`gpu_pack/cfr.py`) use **Counterfactual Regret Minimization Plus (CFR+ / Regret Matching+)** with alternating updates and linear iteration weighting.

Initialize cumulative positive regrets $R_1^{(0)} = \mathbf{0} \in \mathbb{R}^M$, $R_2^{(0)} = \mathbf{0} \in \mathbb{R}^N$, and strategy sums $\bar{x}^{(0)} = \mathbf{0}$, $\bar{y}^{(0)} = \mathbf{0}$. At iteration $t = 1 \dots T$:

1. **Row strategy from positive regrets:**

$$
x^{(t)}_i = \begin{cases}
\dfrac{R_{1,i}^{(t-1)}}{\sum_k R_{1,k}^{(t-1)}} & \text{if } \sum_k R_{1,k}^{(t-1)} > 0 \\
\dfrac{1}{M} & \text{otherwise}
\end{cases}
$$

2. **Column counterfactual value & regret update (alternating):**

$$
u_2^{(t)} = -(x^{(t)})^\top U \in \mathbb{R}^N, \qquad \bar{u}_2^{(t)} = u_2^{(t)} \cdot y^{(t-1)}
$$

$$
R_2^{(t)} = \max\bigl(\mathbf{0},\; R_2^{(t-1)} + u_2^{(t)} - \bar{u}_2^{(t)} \mathbf{1}\bigr)
$$

Compute $y^{(t)}$ from $R_2^{(t)}$ analogously to step 1.

3. **Row counterfactual value & regret update:**

$$
u_1^{(t)} = U y^{(t)} \in \mathbb{R}^M, \qquad \bar{u}_1^{(t)} = (x^{(t)})^\top u_1^{(t)}
$$

$$
R_1^{(t)} = \max\bigl(\mathbf{0},\; R_1^{(t-1)} + u_1^{(t)} - \bar{u}_1^{(t)} \mathbf{1}\bigr)
$$

4. **Linear averaging:**

$$
\bar{x}^{(t)} = \bar{x}^{(t-1)} + t \cdot x^{(t)}, \qquad \bar{y}^{(t)} = \bar{y}^{(t-1)} + t \cdot y^{(t)}
$$

After $T$ iterations (typically $T = 80$ in GPU training and $T = 400$ in CPU search), the average strategy pair $(\hat{x}, \hat{y}) = (\bar{x}^{(T)}/\sum \bar{x}^{(T)},\; \bar{y}^{(T)}/\sum \bar{y}^{(T)})$ converges to an $\varepsilon$-Nash equilibrium at rate $O(1/T)$, and the equilibrium value is $v_{\text{eq}} = \hat{x}^\top U \hat{y}$.

---

## 3. Super-Hybrid Search (`engine/native/search/super_hybrid.hpp`)

Because the raw action space $A_1(s)$ is continuous and high-dimensional (3 ships $\times$ 5 parameters), we cannot enumerate all actions. `Super-Hybrid` combines **neural candidate generation**, **Rolling Horizon Evolutionary Algorithm (RHEA)** mutation, **Double Oracle** best-response expansion, and **two-stage Nash evaluation** inside a strict wall-clock time budget (`budget_ms`).

### 3.1 Candidate Seeding
At the start of each turn, both teams' initial candidate pools ($\mathcal{P}_1^{(0)}, \mathcal{P}_2^{(0)}$) are populated from three complementary sources:
1. **Multimodal Neural Seeds (`v7_sample_k_native`):** $K_{\text{my}} = 8$ (and $K_{\text{opp}} = 6$) unique joint plans sampled autoregressively from `ThorNet` (index 0 is always the greedy argmax plan; indices $1..K-1$ are temperature-sampled unique tactical plans).
2. **Surgical Tactical Seeds (`agents/search/surgical_seeds.js`):** Deterministic geometric plans for high-value edge cases (focus-fire on low-HP enemies, grenade splash on clustered targets, EMP lock on high-threat ships, shield/evasion maneuvers).
3. **Heuristic Seeds (`generate_candidates`):** Diverse movement + lead-aim plans ensuring coverage when the neural prior is overly sharp.

### 3.2 Stage 1 — Fast Evolutionary Double Oracle (NNUE + Heuristic)
Stage 1 rapidly explores and mutates the candidate pools using the ultra-fast static evaluator (`nnue_blend * NNUE(s') + (1 - nnue_blend) * TacticalEval(s')`, costing ~0.005 ms per evaluation):

1. Build the $M \times N$ payoff matrix $U^{(1)}$ over current pools $\mathcal{P}_1, \mathcal{P}_2$ in parallel across OpenMP threads.
2. Solve $U^{(1)}$ with CFR+ to obtain current Nash strategies $(x, y)$.
3. **Best-Response / Evolutionary Mutation Loop** (while Stage 1 budget remains):
   - Sample parent plans from the Nash support ($x_i > 0$ for Team 1, $y_j > 0$ for Team 2).
   - Mutate individual ship waypoints, aim lead vectors, and weapon choices (including per-ship coordinate perturbations).
   - Evaluate mutated plans against the opponent's current Nash mixture $y$ (or $x$) — i.e. approximate **Double Oracle** best responses.
   - Replace dominated plans with strictly higher expected payoff against the opponent's Nash distribution, updating $U^{(1)}$ incrementally.
4. Prune both pools to the top $K_{\text{top}} = 10$ plans ranked by Nash support weight and minimax security value.

### 3.3 Stage 2 — High-Accuracy Horizon-2 Neural Nash Refinement
Stage 2 takes the top $K_{\text{top}} \times K_{\text{top}}$ subgame ($10 \times 10 = 100$ turn-1 transitions) and re-evaluates every cell with the full neural network (`ThorNet`) plus a 2-turn lookahead ($H = 2$):

For each cell $(i, j)$ producing state $s' = T(s, p_i, q_j)$:
- **Turn-1 value:** $V_1(s') = \beta \cdot V_{\text{net}}(s') + (1 - \beta) \cdot V_{\text{nnue}}(s')$ (default $\beta = 0.55$).
- **Turn-2 continuation (`SH_FLAG_AR_TURN2`, bit 0):** From $s'$, run greedy autoregressive inference of `ThorNet` for both teams to obtain continuation plans $(p_2^*, q_2^*)$, step the physics engine one more turn to $s'' = T(s', p_2^*, q_2^*)$, and evaluate $V_2(s'')$.
- **Blended cell payoff:**

$$
U^{(2)}_{i,j} = (1 - \gamma_{h2}) V_1(s') + \gamma_{h2} V_2(s''), \qquad \gamma_{h2} = 0.35
$$

### 3.4 Production Search Flags (`flags = 25`)
Three algorithmic refinements in `super_hybrid.hpp` are controlled by a bitmask `flags`. Controlled 120-game ablations established that `flags = 25` (`1 | 8 | 16`) adds **+38 Elo** over the baseline `Super-Hybrid` search and is the production default in `agents/rl/thornet_agent.js`:

- **`SH_FLAG_AR_TURN2` (bit 0, value `1`):** Uses `ThorNet` greedy autoregressive inference for the Turn-2 continuation $(p_2^*, q_2^*)$ instead of a heuristic rollout.
- **`SH_FLAG_COORD_POLISH` (bit 3, value `8`):** After Stage 1 pruning, runs coordinate-ascent polishing on the top candidate plans—perturbing one ship's `(dest_x, dest_y, aim_x, aim_y)` at a time while holding teammates fixed—to tighten lead-aiming and dodging against the opponent's Nash mixture.
- **`SH_FLAG_NASH_COUNTER` (bit 4, value `16`):** Before finalizing Stage 2, explicitly computes a targeted counter-plan maximizing expected payoff directly against the Stage 1 opponent Nash distribution $y^{(1)}$ and injects it into the Stage 2 row pool, eliminating blind spots where the opponent's mixed strategy puts mass on a single exploitable line.

### 3.5 Audited Search Fixes (v10 Production Defaults)
Instrumentation of `super_hybrid.hpp` revealed three latent bugs that had caused `v7`, `v8`, and `v9` to tie within ±30 Elo despite different neural networks:

1. **Dead Double Oracle expansion:** `opp_pool` started at ~18.7 seeds while `max_opp_pool` was `9` (100 ms) to `18` (5s), so `opp_pool.size() < max_opp_pool` was never true (`0` counter-responses added). **Fix:** trim initial `opp_pool` to `9` and allow Double Oracle expansion up to `14`.
2. **10× underestimated neural forward cost (`est_fwd_ms`):** `0.082 * net_cost_scale` estimated `0.031 ms` for `v7` (real cost: `~0.31 ms`), starving Stage 2 and preventing H=2 from running (`0–4%` cell coverage). **Fix:** calibrated `0.78 * net_cost_scale` (matching real `0.30 ms` for `fast` and `0.98 ms` for `medium`).
3. **Oversized terminal victory scale (`10000` vs `±1800`):** Made a 20% win chance outweigh a completely dominant board. **Fix:** terminal victory = `2000.0` in both `features.hpp` and `super_hybrid.hpp`.
4. **108-feature Stage-1 evaluator (`models/nnue_v10.json`):** Adds exact physics-table Nash exposure (`engine/native/core/expo_table.hpp`), side (`team 1/2`), Ship-3 (`mortas2`) status, absolute HP/speed, and border proximity. Cuts validation error from `0.675` (`nnue_v7`) to `0.545` (`78.7%` vs `70.8%` accuracy).

Combined, these CPU fixes deliver **+80 to +93 Elo at 100 ms** and **+124 Elo at 500 ms** over pre-patch `v7`/`v8`/`v9` (`240` mirrored games per matchup, 95% CI strictly positive).

---

## 4. Regime-Adaptive Time Allocation & SM-MCTS

- **Regime Classifier (`agents/search/regime_classifier.js`):** Classifies each turn into opening, tactical clash, or endgame based on inter-team distance and alive ship counts, scaling `turn_budget_ms` so critical mid-game engagement turns receive more Stage 1/2 compute than low-contact opening turns.
- **Simultaneous-Move MCTS (`engine/native/search/sm_mcts.hpp`):** An alternative tree-search implementation using independent Regret Matching+ bandits at every internal tree node (decoupled simultaneous-move UCT/EXP3/RM+ selection). Retained in the codebase and verified by unit tests (`tests/sm_mcts.test.js`), though empirically outperformed by `Super-Hybrid` at 100–500 ms budgets because Thorvarium's continuous action branching favors evolutionary best-response refinement over deep fixed-branch trees.
