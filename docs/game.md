# Thorvarium 2 — Game Rules

**Thorvarium 2** is a deterministic, two-player, zero-sum, simultaneous-move 3v3 tactical space combat game.

Every match is played on a $620 \times 470$ pixel arena (`ARENA_MIN_X = 41..661`, `ARENA_MIN_Y = 43..513`). Before combat begins, each player chooses a fleet of **3 ships** (chassis model and 2 weapons per ship). Matches last at most **32 turns** and end early when all ships of one team are destroyed.

---

## Turn Structure

Both players observe the same board state at the start of a turn and submit orders for all of their living ships **simultaneously** (neither player sees the other's orders beforehand). For each living ship $i$, an order specifies:

- A destination point $(x_{\text{dest}}, y_{\text{dest}})$ clamped to that ship's maximum movement radius.
- An aim point $(x_{\text{aim}}, y_{\text{aim}})$ inside the arena.
- A weapon selection: slot 1, slot 2, or no fire.

Once both orders are locked in, the engine deterministically resolves the turn across **49 movement frames** (`SIM_STEPS = 50` divisor, matching `Sprite_421` in `thorvarium2.swf`), advancing ships, projectiles, collisions, shields, and map hazards.

Because orders are simultaneous, there is no first-move advantage inside a turn, and any predictable deterministic strategy can be countered by an opponent that pre-aims at its exact destination.

### Outcome & Team 1 Ship-3 Rule (`mortas2`)
- If all enemy ships are destroyed, the surviving team wins (`+1` / `-1`).
- If both teams lose their last ships on the same turn, or if turn 32 ends without a wipeout, the match is resolved as a draw (`0`) in terminal scoring.
- **Faithful SWF `mortas2` rule:** In `thorvarium2.swf`, Team 2's death counter loops over `i = 3..6` (including Team 1's Ship 3). Consequently, when Team 1's Ship 3 dies, Team 1 only needs to destroy **2** enemy ships to win. This creates a real side asymmetry (~65% Team 1 score on identical mirrors) that strong agents must account for via fleet slot ordering and side-aware evaluation.

---

## Ship Chassis

Each ship selects one of five chassis models (`1` through `5`), trading durability for speed and hitbox size. Exact numeric stats live in `engine/js/game_data.js` (`SHIP_MODELS`).

| Model | Role | Trade-off |
| :---: | :--- | :--- |
| `1` | Interceptor | Lowest HP, highest speed, smallest hitbox |
| `2` | Flanker / Utility | Moderate HP, high speed; commonly paired with control or stealth weapons |
| `3` | Balanced Cruiser | Mid-range HP and speed |
| `4` | Heavy Cruiser | High HP, lower speed |
| `5` | Battleship | Highest HP, lowest speed, largest hitbox |

---

## Weapons

Each ship equips 2 weapons from the `WEAPONS` enum in `engine/js/game_data.js`:

- **Torpedo (`TORPEDO`)** — Linear projectile fired toward the aim point. High single-target damage; blocked by asteroids and shields.
- **Laser (`LASER`)** — High-velocity beam. Lower burst damage than a torpedo, harder to dodge at mid-range.
- **Grenade (`GRENADE`)** — Explosive projectile that detonates at the aim point with radial splash damage, threatening targets behind cover or moving laterally.
- **Triple Torpedo (`TRIPLE_TORPEDO`)** — Fan of three torpedoes covering lateral dodge paths.
- **EMP (`EMP`)** — Disables hit targets for the next turn (`disabled = true`), preventing them from firing and restricting movement.
- **Shield (`SHIELD`)** — Defensive activation that absorbs incoming projectile damage during the turn.
- **Cloak (`CLOAK`)** — Single-use stealth activation (`can_cloak` → `cloaked`). Hidden enemy ships mask their true position from the opponent's serialized state (falling back to last known `prev_x, prev_y`).

---

## Arena Scenarios (Maps)

Every match is generated with a seeded PRNG (`generate_scenario(scenario_id, rng)` in `engine/js/game_data.js`) on one of three map types:

- **Scenario `0` — Open Space:** No obstacles or hazards. Pure positioning, lead-aiming, and focus-fire.
- **Scenario `1` — Asteroid Field:** Up to 4 axis-aligned rectangular obstacles (AABBs). Ships and linear projectiles (`TORPEDO`, `TRIPLE_TORPEDO`) collide with asteroids `k >= 1` (`asteroids[0]` does not collide, faithful to `Sprite_496`); `GRENADE` and `LASER` pass through asteroids.
- **Scenario `2` — Black Hole:** A central hazard that **teleports** ships intersecting its hitbox to randomized arena destinations each turn (it does not pull or destroy ships).

In benchmark logs and scripts, these three map types are abbreviated `C0`, `C1`, and `C2`.

---

## Canonical Source of Truth

- Constants, chassis stats, weapon enums, scenario generation, and XML builders/parsers: `engine/js/game_data.js`
- Physics and turn resolution: `engine/js/battle_engine.js` and `engine/js/battle_sim.js`
- Geometry definitions: `engine/js/geometry_v1.json` and `engine/js/geometry_v2.json`
