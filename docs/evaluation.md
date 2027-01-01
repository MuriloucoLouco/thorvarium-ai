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

## 2. Connected Ladders & Rating Systems

Naive all-pairs round-robin tournaments waste games when agents differ by >500 Elo (producing uninformative 100%–0% scores). Instead, ladder benchmarks connect each agent primarily to neighbors of similar strength, forming a single connected graph from a weak anchor baseline up to the strongest agents.

`arena/rating.js` computes two complementary metrics from the match graph:

- **Bradley-Terry MLE (Elo):** Solves for latent log-strengths $\theta_i$ maximizing match log-likelihood (counting draws as half-win/half-loss), then maps $\theta_i$ to an Elo scale relative to a chosen anchor agent:

$$
E_i = E_{\text{anchor}} + \frac{400}{\ln 10}(\theta_i - \theta_{\text{anchor}})
$$

- **Glicko-2 ($\pm 2\text{RD}$):** Estimates rating uncertainty (`RD`), showing whether an Elo gap is statistically resolved or still within sampling noise.

---

## 3. Diagnostic Modes (`scripts/bench.js`)

`scripts/bench.js` provides a single CLI for all standard evaluations:

| Mode | Flag | What it measures |
| :--- | :--- | :--- |
| Head-to-head A/B | `--mode ab` | Side-swapped matches between `--a` and `--b`, reporting W-D-L, winrate, Elo delta, average rounds, and per-map breakdown |
| Connected ladder | `--mode ladder` | Multi-agent Bradley-Terry MLE + Glicko-2 ranking saved to Markdown (`--save <path>`) |
| Tactical puzzles | `--mode puzzles` | Pre-built mid-game positions (e.g., 3v1 pursuit, wall trap, obstacle corridor, black-hole fight) to inspect specific behaviors without starting from turn 0 |
| Loadout matrix | `--mode arsenal` | Tests alternative ship/weapon compositions against the default loadout pool across `C0`/`C1`/`C2` |
| Scenario autopsy | `--mode autopsy` | Per-map breakdown with average round length and ending HP differential |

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
