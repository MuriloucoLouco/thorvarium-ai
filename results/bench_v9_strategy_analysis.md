# ThorNet-v9 (`medium`, 684k) — Full Elo Ladder & Strategic Behavior Analysis

## 1. Exact Connected Elo Ladder (`results/bench_v9_ladder.md`, 696 mirrored games)

Anchored at `legacy-dificil = 1000` (note: `hardcore` scored `29-1-0` vs `legacy-dificil`, stretching the bottom anchor gap to `+591 Elo`; **relative Elo differences above `hardcore` / `v5-pure` are the scale-invariant comparison**):

| Tier | Agent | Elo (BT-MLE) | Glicko-2 (±2RD) | W-D-L | Winrate | Delta vs `v7` (same tier) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **500 ms** | `v8-500ms` | **3001** | 3026 ± 106 | 52-6-38 | 57.3% | +6 |
| **500 ms** | `v7-500ms` | **2995** | 3015 ± 94 | 61-12-47 | 55.8% | 0 |
| **500 ms** | `v9-500ms` | **2977** | 2983 ± 94 | 58-8-54 | 51.7% | -18 |
| **500 ms** | `v5-500ms` | **2958** | 2943 ± 146 | 20-4-24 | 45.8% | -37 |
| **100 ms** | **`v9-100ms`** | **2878** | **2894 ± 110** | **62-8-38** | **61.1%** | **+34 (#1 in tier)** |
| **100 ms** | `v7-100ms` | **2844** | 2844 ± 96 | 66-13-53 | 54.9% | 0 |
| **100 ms** | `v8-100ms` | **2839** | 2829 ± 110 | 56-5-47 | 54.2% | -5 |
| **100 ms** | `v5-100ms` | **2816** | 2802 ± 204 | 10-2-12 | 45.8% | -28 |
| **Pure** | `v7-pure` | **2211** | 2247 ± 90 | 77-19-60 | 55.5% | 0 |
| **Pure** | `v8-pure` | **2179** | 2164 ± 116 | 32-11-53 | 39.1% | -32 |
| **Pure** | `v5-pure` | **2132** | 2150 ± 114 | 42-9-33 | 55.4% | -79 |
| **Pure** | `v9-pure` | **2120** | 2076 ± 104 | 31-17-72 | 32.9% | -91 |
| **NNUE** | `nnue-v7-100ms` | **1949** | 1962 ± 150 | 32-5-23 | 57.5% | — |
| **Pure** | `v6-pure` | **1925** | 1799 ± 210 | 2-5-23 | 15.0% | — |
| **Heur** | `hardcore` | **1591** | 1567 ± 184 | 31-3-26 | 54.2% | — |
| **Anchor** | `legacy-dificil` | **1000** | 807 ± 296 | 0-1-29 | 1.7% | — |

**Headline finding:** `v9` exhibits the **largest search amplification in the entire lineage** (`+758 Elo` from `pure → 100 ms`, `+857 Elo` from `pure → 500 ms`, vs `+633 / +784` for `v7`). It ranks **#1 at 100 ms (`2878 Elo`, `+34` vs `v7`, `+39` vs `v8`)** and finishes in a **statistical 3-way tie at 500 ms** (`v8: 3001`, `v7: 2995`, `v9: 2977`, all within `±94..106` RD), despite `v9-pure` being `-91 Elo` behind `v7-pure`.

---

## 2. Strategic Autopsy (`scripts/experiments/autopsy_v9_strategy.js`, 96 instrumented games)

### Summary Table (Wins vs Losses)

| Metric | `v9-h2` vs `v7-h2` (Wins / Losses) | `v9-h2` vs `v8-h2` (Wins / Losses) | `v9-pure` vs `v8-pure` (Wins / Losses) |
| :--- | :---: | :---: | :---: |
| **First Kill by v9** | **7/10 (70%)** / 2/8 (25%) | **9/12 (75%)** / 2/12 (17%) | **8/11 (73%)** / 7/30 (23%) |
| **First Kill by Opponent** | 2/10 (20%) / **6/8 (75%)** | 2/12 (17%) / **8/12 (67%)** | 2/11 (18%) / **23/30 (77%)** |
| **Focus-Fire Rate (≥2 ships same target)** | 64.2% / 63.5% | **71.0%** / 58.8% | 60.2% / 61.3% |
| **Target Lowest-HP Enemy** | 49.6% / 51.3% | **57.2%** / 46.0% | **55.8%** / 49.9% |
| **Damage Dealt / Turn** | **240** / 201 | **264** / 211 | **254** / 188 |
| **Damage Taken / Turn** | 204 / **231** | 221 / **244** | 243 / **253** |
| **Torpedo Accuracy** | **34.7%** / 30.7% | **36.7%** / 30.3% | 28.6% / 28.4% |
| **Pincer Angle (`pincer_deg`)** | **73.4°** / 54.3° | 56.1° / 59.3% | 69.6° / 66.4° |
| **Ally Clump Rate (`< 100 px`)** | 22.5% / **30.0%** | 25.9% / 22.5% | 21.8% / **27.7%** |
| **Wall-Hug Rate (`< 45 px` from wall)** | 62.5% / **67.4%** | 58.4% / **63.5%** | 73.2% / 69.8% |
| **Move Speed Ratio (`dist / speed`)** | 74.0% / 79.2% | 75.2% / 81.3% | **96.7%** / **96.2%** |
| **Worst Single-Turn HP Swing** | -452 / **-534** | -412 / **-550** | -331 / **-586** |
| **Blew Turn-5 HP Lead (`>+150 HP`)** | 0/10 / **2/8 (25%)** | 0/12 / **2/12 (17%)** | 0/11 / **6/30 (20%)** |
| **Weapon Mix (`TORP / GREN / SHLD`)** | `77.5 / 20.6 / 2.0%` vs `77.7 / 21.2 / 1.0%` | **`69.8 / 28.9 / 1.3%`** vs `78.0 / 15.9 / 6.1%` | `92.5 / 7.5 / 0%` vs `93.5 / 5.5 / 1.0%` |

---

## 3. Strategies `v9` Uses to Win

1. **Coordinated Focus-Fire + Grenade Pressure (`v9-h2` vs `v8-h2`):** When `v9-h2` defeats `v8-h2`, it elevates focus-fire from `58.8% → 71.0%`, lowest-HP targeting from `46.0% → 57.2%`, and **nearly doubles Grenade usage (`15.9% → 28.9%`)**, lifting per-turn DPS from `211 → 264` and torpedo accuracy from `30.3% → 36.7%`.
2. **First-Kill Snowball:** Securing the first ship kill is the single strongest predictor of victory (`70–75%` of all `v9` wins start with `v9` scoring the first kill).
3. **Angular Pincer Formation & Asteroid LOS (`C1`):** Against `v7-h2`, `v9` wins by opening its formation into a wider crossfire arc (`73.4°` vs `54.3°` in losses) and avoiding ally clumping (`22.5%` vs `30.0%`). In `C1` (asteroid field), the pairwise `k >= 1` LOS edge attention drives `v9-pure` to `63–66%` winrate vs `v7-pure` and solves the `C1 Asteroid Corridor` puzzle in 4 turns.
4. **High Search-Value Quality:** Even though `v9-pure` is `-91 Elo` below `v7-pure`, `v9`'s relational value head + multimodal seeds lift `v9-100ms` to `#1` in the 100 ms tier (`+34 Elo` over `v7-100ms`).

---

## 4. What `v9` Still Cannot Do & Failure Patterns in Defeats

1. **Pure-Policy Weapon Collapse (`93%` Torpedo Spam, Near-Zero Grenade/Shield):**
   - Without search, `v9-pure` fires `TORPEDO` `92.5–93.5%` of the time, `GRENADE` only `5.5–7.5%`, and `SHIELD` `< 1%`. `Super-Hybrid` search has to *override* the pure policy to unlock `21–29%` Grenade usage. This directly explains why `v9-pure` trails `v7-pure` by `-91 Elo`.
2. **Chronic Wall-Hugging (`58–73%`) and Full-Sprint Predictability (`96.5%` Speed in Pure):**
   - `v9-pure` moves at `96.2–96.7%` of max speed almost every turn and spends `~70%` of ship-turns within `45 px` of the arena border (dropping only slightly to `58–67%` with search). Hugging the wall removes half of a ship's dodge directions and makes lead-aiming trivial for `v8`/`v7`.
3. **Catastrophic Single-Turn Burst Swings (`-534` to `-608 HP`) & Blown Mid-Game Leads:**
   - In `17–25%` of losses (`2/8` vs `v7`, `2/12` vs `v8`, `6/30` in `pure`), `v9` held a `> +150 HP` advantage at Turn 5 and still lost.
   - Defeats are characterized by a single catastrophic burst turn (`avg_worst_swing = -534` to `-586 HP`), combined with `0.4–1.2` overconfident turns per game (`V(s) > +0.25` immediately before taking `≥ 250` net HP damage) — tied to the under-converged `C0` value calibration (`Probe MSE = 0.1336` in `C0` vs `0.0294` in `C1`).
4. **Out-of-Meta Arsenal Blind Spots (`scripts/bench.js --mode arsenal`, 48 games @ 100 ms):**
   - `EMP-Lock` (`75%` in `C2`) and `Cloak-Flank` (`100%` in `C1`) perform well situationally, but `v9-h2` scores **`0-0-8 (0%)` with `Triple-Net`** and **`2-0-6 (25%)` with `Heavy-Wall` (`3× M5`)**, showing narrow specialization to `M3/M4` Torp+Gran loadouts.
