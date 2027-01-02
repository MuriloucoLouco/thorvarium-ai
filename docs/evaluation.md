# Evaluation Methodology

Evaluating bots in a simultaneous-move 3v3 game requires controlling for map/spawn variance, wide skill gaps, and tactical blind spots.

---

## 1. Side-Swapped Pairs

Every head-to-head comparison schedules **mirrored pairs**: for each `(scenario, seed)`, Agent A plays Team 1 vs Agent B as Team 2, and then sides are swapped on the exact same seed and map geometry. This cancels spawn asymmetry and first-team tie-breaking bias.

Matches are balanced across all three map types (`docs/game.md`):
- `C0`: Open Space (scenario `0`)
- `C1`: Asteroid Field (scenario `1`)
- `C2`: Black Hole (scenario `2`)

---

## 2. Direct Paired CIs & Connected Ladders

Head-to-head comparisons report **direct Elo deltas with 95% paired bootstrap confidence intervals** (resampling over mirrored seed pairs). Large multi-tier ladders must follow strict anti-leakage rules:

- **Mid-ladder anchor:** Anchor ratings at an active mid-tier agent (default `v7-100ms = 2000`) rather than a distant weak tail (`legacy-dificil`), because near-100% winrates at the tail inject ±200 Elo of drift across the entire scale.
- **No search-vs-own-pure leakage:** Never link a search agent to its own pure network in a ladder. Search agents seed opponent candidates from their own network (index 0 = deterministic argmax), which leaks the pure opponent's exact move (~99–100% winrate vs 67–94% against other networks). Bridge pure and search tiers only through cross-family matchups.
- **C0 spawn jitter (`--jitter`):** Pure deterministic networks playing on `C0` without jitter repeat the same few distinct games; small spawn perturbations ensure distinct samples.
- **Randomized C2 black-hole destinations:** Destinations are re-sampled every turn to match the live game.

`arena/rating.js` computes Bradley-Terry MLE Elo ratings and Glicko-2 uncertainty intervals (`±2RD`).

## 3. Diagnostic Modes (`scripts/bench.js` & `scripts/sib.js`)

| Tool / Mode | Flag | What it measures |
| :--- | :--- | :--- |
| Head-to-head A/B | `bench.js --mode ab` | Mirrored matches with Elo delta, **95% paired bootstrap CI**, and per-map breakdown |
| Connected ladder | `bench.js --mode ladder` | Multi-agent Bradley-Terry MLE + Glicko-2 anchored at `v7-100ms = 2000` (zero self-leakage) |
| **SIB (8 strategic families)** | **`scripts/sib.js`** (`npm run bench:sib`) | Randomized positions across 8 strategic families (`cerco`, `fuga_do_canto`, `duelo_rapida_x_tanque`, `converter_vantagem`, `cobertura`, `emp_trava`, `nave3_sacrificio`, `buraco_negro`) played from both sides against a fixed reference |
| Loadout matrix | `bench.js --mode arsenal` | Tests alternative ship/weapon compositions across `C0`/`C1`/`C2` |
| Scenario autopsy | `bench.js --mode autopsy` | Per-map breakdown with average round length and ending HP differential |

Example commands:
```bash
node scripts/bench.js --mode ab --a <agent-a> --b <agent-b> --pairs 12 --budget 100
node scripts/bench.js --mode ladder --workers 4 --save results/ladder.md
node scripts/bench.js --mode puzzles --a <agent-a> --b <agent-b> --budget 100
node scripts/bench.js --mode arsenal --a <agent-a> --budget 100 --pairs 4
node scripts/bench.js --mode autopsy --a <agent-a> --b <agent-b> --pairs 6 --budget 100
```

Available `<agent>` IDs are returned by `list_available_agents()` in `agents/registry.js`.

---

## 4. Saved Results

Historical benchmark outputs and ablations are committed under `results/`. When introducing a new agent or architecture, keep comparisons on the same anchor, scenario mix, and time budget so ratings remain comparable across generations.
