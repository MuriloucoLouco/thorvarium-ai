# Repository Architecture & Interfaces

This document describes the stable structure of `thorvarium-ai` and the contracts connecting its components. Individual AI models, search algorithms, and training scripts can be replaced without changing these interfaces.

---

## High-Level Data Flow

```text
                ┌──────────────────────────────┐
                │            Agents            │
                │  JS / C++17 / external TPI   │
                └──────────────┬───────────────┘
                               │ choose_loadout / plan_turn
                               ▼
┌──────────────────────────────────────────────────────────┐
│                   Simulation Engines                     │
│  engine/js (reference)  ·  engine/native (C++17)  · CUDA │
└──────────────┬───────────────────────────┬───────────────┘
               │                           │
               ▼                           ▼
   arena/ & scripts/bench.js       protocol/ffdk_bridge.js
   (matches, ratings, diagnostics) (connects any agent to game server)
```

---

## 1. Simulation Backends

All three backends implement the same game rules (`docs/game.md`) and 24-subframe turn resolution for different performance needs:

| Backend | Path | Purpose |
| :--- | :--- | :--- |
| **JavaScript reference** | `engine/js/` | Canonical oracle (`BattleEngine`), unit tests, protocol serialization, and debugging |
| **C++17 native addon** | `engine/native/` | High-throughput CPU simulation, parallel search, and AVX2 neural inference loaded by Node.js via N-API |
| **CUDA batch simulator** | `gpu_pack/thorvarium_cuda.cu` | Massive parallel self-play and rollout kernels exposed to PyTorch through `gpu_pack/cuda_env.py` |

### JavaScript API (`engine/js/index.js`)
- `BattleEngine` — stateful match simulator (`resolve_turn(moves1, moves2)`, `outcome`, `round`, `ships`).
- `clone_engine(eng)` — fast in-memory clone for search rollouts without re-parsing arena geometry.
- `serialize_state(eng, perspective_team)` — produces a team-perspective JSON view, hiding cloaked enemy positions (`prev_x`, `prev_y`).
- `mulberry32(seed)` — deterministic PRNG used across simulations and benchmarks.

### C++17 Native Module Layout (`engine/native/`)
Compiled into `engine/native/thorvarium_native.node` via `npm run build:native`:

```text
engine/native/
├── core/
│   ├── types.hpp          # Constants, Vec2, ShipState, MoveCmd, NativeEngineState
│   ├── physics.hpp        # 24-subframe physics integrator and collision checks
│   ├── features.hpp       # Heuristic evaluators and neural feature extractors
│   └── serialization.hpp  # Pack/unpack between NativeEngineState and flat float64 buffer
├── nn/                    # Native AVX2 neural inference runtimes (pluggable per model family)
├── search/                # Native search algorithms (pluggable per agent)
├── thorvarium_native.cpp  # Node-API bindings
└── index.js               # JS wrapper and typed-array marshaling
```

To avoid allocating JS objects on every search call, `engine/native/index.js` packs `BattleEngine` into a flat `Float64Array(187)` containing the match header, up to 4 asteroid AABBs, and all 6 ship records. Inside C++, clones are plain `memcpy` operations. Numerical parity between `BattleEngine` (JS) and the C++17 engine is checked in `tests/ai_lab.test.js`.

---

## 2. Agent Contract & Registry

Every agent — whether rule-based, search-based, neural, or hybrid — exposes the same interface:

- `name` (`string`) — identifier used in logs and leaderboards.
- `paradigm` (`string`) — short tag describing the agent's approach.
- `choose_loadout({ equipe, seed, rng })` — returns the fleet choice (3 ship models and weapons) for the match.
- `plan_turn(eng, team, { time_budget_ms, seed, rng })` — returns the array of move commands for all living ships of `team` for the current turn.

`agents/registry.js` is the single factory for discovering and instantiating agents:
- `list_available_agents()` — returns IDs whose required artifacts (such as model files) are present on disk.
- `create_agent(id, options)` — instantiates the requested agent with optional overrides (`model_path`, `threads`, etc.).

Subdirectories under `agents/` group implementations by paradigm (`baselines/`, `search/`, `evolution/`, `hybrid/`, `rl/`, `distill/`, `archive/`). Adding a new learning or search method only requires implementing this interface and adding a case in `agents/registry.js`.

---

## 3. External Protocols (`protocol/`)

- **Thorvarium Protocol Interface (TPI v1):** A JSON-Lines stdin/stdout protocol (`protocol/tpi_schema.json`, `protocol/tpi_runner.js`, `protocol/tpi_stdio_adapter.js`) that allows agents written in any language to play inside `arena/` and `scripts/bench.js` as external subprocesses. Message types: `handshake`/`hello`, `choose_loadout`/`loadout`, `plan_turn`/`moves`, `game_over`/`ack`.
- **Live game bridge:** `protocol/ffdk_bridge.js` and `protocol/ffdk_client.js` connect any registered agent to the live Thorvarium server over XML framing (`protocol/framing.js`).

---

## 4. Arena & Rating (`arena/`)

- `arena/match.js` — executes single matches between two agents with optional time budgets and seed control.
- `arena/tournament.js` & `arena/worker.js` — parallel worker-thread tournament runner.
- `arena/rating.js` — computes Bradley-Terry MLE Elo ratings (relative to a configurable anchor agent) and Glicko-2 uncertainty intervals.
- `arena/psro_league.js` — league tracking utilities including intransitive cycle detection (verified in `tests/ai_lab.test.js`).

---

## 5. Native Weight Serialization Convention

Models executed by C++17 runtimes use a language-agnostic pair of files instead of Python-only archives (`.pt`), eliminating any LibTorch/Python dependency at runtime:

- **`<name>.bin`** — raw contiguous little-endian IEEE-754 `float32` array containing all parameter tensors flattened in row-major order. Node.js maps/reads this into a `Float32Array` and passes the raw pointer to C++.
- **`<name>.json`** — metadata header specifying format version, `bin_file`, `total_floats`, architecture configuration (`cfg`), ordered `layers` manifest (`name`, `shape`, `offset`, `length`), and optional training metadata.

Small MLP evaluators stored as compact JSON files are loaded directly by `agents/hybrid/nn_core.js`.
