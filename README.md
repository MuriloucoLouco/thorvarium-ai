# thorvarium-ai

Game-theoretic search, neural policy/value networks, and multi-backend simulation engines (JavaScript, C++17 AVX2, CUDA) for **Thorvarium 2** — a deterministic, 2-player, zero-sum, simultaneous-move 3v3 tactical space combat game.

## Architecture Overview (Single-Turn Execution)

```text
BattleEngine (JS)
  │ pack 187-double state
  ▼
C++17 Native Runtime (engine/native/)
  ├─ ThorNet AVX2 (0.31 ms/eval) ──▶ K=8/6 unique autoregressive joint plans (33×3×9×2)
  ├─ Surgical + Heuristic Seeds  ──▶ Focus-fire, AoE, EMP/shield, evasion candidates
  ├─ Stage 1: RHEA + Double Oracle (NNUE + TacticalEval, OpenMP parallel)
  │    └─ Prune to Top-10 × Top-10 + CoordPolish + NashCounter
  └─ Stage 2: Horizon-2 Neural Nash Matrix (ThorNet V1 + AR Turn-2 rollout V2)
       └─ CFR+ (Regret Matching+, 400 iters) ──▶ Mixed strategy x* ──▶ Sampled plan
```

## Key Benchmark Results

Evaluated on mirrored C0/C1/C2 matches using a connected Bradley-Terry MLE + Glicko-2 ladder anchored at `legacy-dificil = 1000` (`results/bench_v7_ladder.md`):

- **`thornet-v7-h2` (`flags=25`, 500 ms):** `~2760 Elo` (active champion; `2723` base + `+38 Elo` verified from `SH_FLAG_AR_TURN2 | SH_FLAG_COORD_POLISH | SH_FLAG_NASH_COUNTER`)
- **`thornet-v8-h2` (500 ms):** `~2730 Elo` (HL-Gauss 51-bin value head + C1 asteroid AABB; stronger in C2 black-hole scenarios and calibrated at `MSE=0.0208`)
- **`alphastar-h2` (v5, 500 ms):** `2675 Elo`
- **`thornet-v7-pure` (~0.3 ms, no search):** `2062 Elo`
- **`nnue-v6-native` (100 ms):** `1790 Elo`
- **`hardcore` (heuristic):** `1385 Elo`
- **`legacy-dificil` (anchor):** `1000 Elo`

## Quickstart

### Prerequisites
- Node.js ≥ 20, `g++` with C++17 + OpenMP + AVX2 support
- Python ≥ 3.11 + PyTorch (optional, only for GPU training and parity verification)

### Build & Test
```bash
npm install
npm run build:native      # Compiles engine/native/thorvarium_native.node (-O3 -march=native -fopenmp)
npm test                  # Runs 16 unit & integration tests (JS/C++ parity, CFR+, SM-MCTS, ThorNet)
```

### Run Benchmarks & Parity Checks
```bash
# Mirrored A/B match
node scripts/bench.js --mode ab --a thornet-v7-h2 --b alphastar-h2 --pairs 12 --budget 100

# Connected multi-agent ladder (Bradley-Terry MLE + Glicko-2)
node scripts/bench.js --mode ladder --workers 4 --save results/ladder.md

# Tactical diagnostics (puzzles, arsenal matrix, scenario autopsy)
node scripts/bench.js --mode puzzles --a thornet-v7-h2 --b alphastar-h2 --budget 100
node scripts/bench.js --mode arsenal --a thornet-v7-h2 --budget 100 --pairs 4
node scripts/bench.js --mode autopsy --a thornet-v7-h2 --b alphastar-h2 --pairs 6 --budget 100

# PyTorch vs C++17 AVX2 numerical parity (< 1e-4)
npm run verify:parity

# CPU smoke test of the unified GPU trainer
npm run train:thornet -- --smoke-cpu
```

## Documentation

Read in order for a complete technical reference of the system:

1. [01. Game Specification & Simulation Engine](docs/01_GAME_AND_ENGINE.md) — Formal game definition, arena/weapon mechanics, 24-subframe physics, JS/C++17/CUDA backends, and 187-double state layout.
2. [02. Search Algorithms & Game-Theoretic Planning](docs/02_SEARCH_ALGORITHMS.md) — Simultaneous payoff matrices, CFR+ / Regret Matching+, `Super-Hybrid` Stage 1 & 2, `CoordPolish`, `NashCounter`, and `AR-Turn2`.
3. [03. Neural Network Architectures & Serialization Format](docs/03_NEURAL_ARCHITECTURES.md) — `.json`+`.bin` format, mode-averaging in continuous policies, `ThorNet-v7`, `ThorNet-v8` (HL-Gauss 51 bins), `NNUE`, and legacy `AlphaStar v1–v5` / `AlphaZero v6`.
4. [04. Training Pipeline, Evaluation Methodology & Empirical Findings](docs/04_TRAINING_AND_EVALUATION.md) — CUDA self-play, BC warm-start, `batched_cfr_plus`, telemetry, Bradley-Terry MLE + Glicko-2, and empirical ablations.

## Repository Structure

```text
engine/
├── js/             # Reference JavaScript physics engine (BattleEngine)
└── native/         # Modular C++17 AVX2 engine (core/, nn/, search/, N-API bindings)
agents/             # Active & legacy agents (agents/registry.js, rl/thornet_agent.js)
gpu_pack/           # Unified CUDA simulator + PyTorch ThorNet v7/v8 trainer + legacy/
models/             # Active production weights (.json/.bin) + legacy/ historical models
scripts/            # Unified bench.js, verify_parity.py, dataset/telemetry tools + experiments/
arena/              # Parallel tournament runner, Bradley-Terry/Glicko-2 rating, PSRO league
tests/              # 16 automated unit & integration tests
results/            # Saved benchmark ladders and ablation logs
docs/               # Technical specification (01..04) + archive/ historical devlogs
```

Large training datasets and telemetry archives are hosted on the GitHub Release [`v8.1-datasets`](https://github.com/MuriloucoLouco/thorvarium-ai/releases/tag/v8.1-datasets).
