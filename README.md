# thorvarium-ai

A simulation, agent framework, tournament arena, and AI research workspace for **Thorvarium 2** — a deterministic, two-player, zero-sum, simultaneous-move 3v3 tactical space combat game.

Each turn, both players simultaneously submit movement, aim, and weapon orders for their 3 ships on a $620 \times 470$ arena. A deterministic physics engine resolves the turn across 49 movement frames across three map types (open space, asteroid field, and black hole). See [docs/game.md](docs/game.md) for the complete rules.

## Platform Architecture

Agents, simulation engines, evaluation harnesses, and live game integration are decoupled behind stable interfaces so that new search algorithms or learning architectures can be added or replaced without touching the rest of the repository:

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

- **Simulation engines:** A reference JavaScript engine (`engine/js/`), a high-throughput C++17 native Node addon (`engine/native/`), and a batched CUDA simulator for GPU training (`gpu_pack/thorvarium_cuda.cu`).
- **Agent interface:** Every agent exposes `choose_loadout` and `plan_turn` and is instantiated through `agents/registry.js`. External bots written in any language can participate via the JSON-Lines stdin/stdout protocol (`protocol/tpi_schema.json`).
- **Evaluation:** `arena/` runs parallel matches and computes Bradley-Terry Elo and Glicko-2 ratings; `scripts/bench.js` wraps head-to-head comparisons, ladders, and tactical diagnostics.

See [docs/architecture.md](docs/architecture.md) for the full interface specification and [docs/evaluation.md](docs/evaluation.md) for how agents are compared.

## Quickstart

### Prerequisites
- Node.js ≥ 20
- `g++` with C++17, OpenMP, and AVX2 support (for the native engine)
- Python ≥ 3.11 + PyTorch (optional, used for GPU training and numerical parity checks)

### Build & Test
```bash
npm install
npm run build:native      # Compiles engine/native/thorvarium_native.node
npm test                  # Runs all 16 unit and integration tests
```

### Run Matches & Diagnostics
List the available agent IDs on your machine (depends on which weight files are present in `models/`):
```bash
node -e "console.log(require('./agents/registry.js').list_available_agents().join('\n'))"
```

Run a side-swapped head-to-head match or a connected multi-agent ladder:
```bash
node scripts/bench.js --mode ab --a <agent-a> --b <agent-b> --pairs 12 --budget 100
node scripts/bench.js --mode ladder --workers 4 --save results/ladder.md
```

Additional modes (`puzzles`, `arsenal`, `autopsy`) are documented in [docs/evaluation.md](docs/evaluation.md) and [scripts/README.md](scripts/README.md).

## Documentation Map

### Platform (stable interfaces & rules)
- [docs/game.md](docs/game.md) — Thorvarium 2 rules, turn structure, ships, weapons, and the three map types.
- [docs/architecture.md](docs/architecture.md) — Simulation backends, agent contract, registry, TPI v1 protocol, live bridge, and weight serialization format.
- [docs/evaluation.md](docs/evaluation.md) — Side-swapped evaluation, connected ladders, Bradley-Terry/Glicko-2 ratings, and `scripts/bench.js` modes.

### Research (current implementations & results)
- [docs/research/README.md](docs/research/README.md) — Overview of the implemented search/ML paradigms and current benchmark standings.
- [docs/research/search_methods.md](docs/research/search_methods.md) — Simultaneous-move payoff matrices, CFR+, evolutionary Double Oracle search, and SM-MCTS.
- [docs/research/neural_models.md](docs/research/neural_models.md) — Neural architectures currently implemented (`ThorNet`, `NNUE`, and legacy `AlphaStar` / `AlphaZero` families).
- [docs/research/training_pipeline.md](docs/research/training_pipeline.md) — Current GPU training loop, telemetry, ablations, and empirical findings.

Historical devlogs are preserved in `docs/archive/`.

## Repository Structure

```text
engine/
├── js/             # Reference JavaScript simulator (BattleEngine)
└── native/         # Modular C++17 native engine (core/, nn/, search/, N-API bindings)
agents/             # Agent implementations grouped by paradigm + agents/registry.js
arena/              # Match runner, parallel tournaments, rating math, PSRO league
protocol/           # External bot protocol (TPI v1) and live game server bridge
models/             # Active weight files + legacy/ archive (see models/README.md)
gpu_pack/           # Batched CUDA simulator + PyTorch training scripts + legacy/
scripts/            # Unified benchmark CLI, parity checker, dataset & analysis tools
tests/              # Automated unit and integration tests
results/            # Saved tournament ladders and ablation outputs
docs/               # Platform specs (game, architecture, evaluation) + research/ + archive/
```

Large training datasets and telemetry archives are not tracked by git (see `.gitignore`); they are hosted on GitHub Releases:

- [`v8.1-datasets`](https://github.com/MuriloucoLouco/thorvarium-ai/releases/tag/v8.1-datasets) — expert datasets and warm-start buffers. Download into `gpu_pack/` (`v8_expert_dataset.bin`, `v7_warmstart_e1.bin`, `expert_search_buffer.npz`).
- [`v9-telemetry`](https://github.com/MuriloucoLouco/thorvarium-ai/releases/tag/v9-telemetry) — training metrics and snapshots of the 2h v9 run. Restore with `tar -xzf v9_telemetry.tar.gz -C results/`.
- [`v10-telemetry`](https://github.com/MuriloucoLouco/thorvarium-ai/releases/tag/v10-telemetry) — training metrics and snapshots of the 2h v10 run. Restore with `tar -xzf v10_telemetry.tar.gz -C results/`.

```bash
gh release download v8.1-datasets --dir gpu_pack
gh release download v9-telemetry --dir /tmp && tar -xzf /tmp/v9_telemetry.tar.gz -C results/
```

After cloning, run `npm install && npm run build:native` (the `.node` binary is not committed). Python dependencies for training and parity checks go in `.venv` (PyTorch required).

## License

GPL-3.0-or-later — see [LICENSE](LICENSE).
