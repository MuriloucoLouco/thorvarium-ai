'use strict';

const { BattleEngine, mulberry32 } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function elo_diff_from_wr(wr) {
  const p = Math.min(0.995, Math.max(0.005, wr));
  return -400 * Math.log10(1 / p - 1);
}

function run_matchup({ label, cand_budget, base_budget = 100, threads = 4, pairs = 10 }) {
  const cand = create_agent('alphastar-h2', { threads });
  const base = create_agent('alphastar-h2', { threads });
  let w = 0;
  let l = 0;
  let d = 0;
  let turns = 0;
  let ms_cand = 0;
  let ms_base = 0;

  for (let p = 0; p < pairs; p += 1) {
    for (let swap = 0; swap < 2; swap += 1) {
      const a1 = swap === 0 ? cand : base;
      const a2 = swap === 0 ? base : cand;
      const b1 = swap === 0 ? cand_budget : base_budget;
      const b2 = swap === 0 ? base_budget : cand_budget;
      const rng = mulberry32(120000 + cand_budget * 7 + p * 43 + swap * 19);
      const eng = new BattleEngine();
      eng.set_choices(1, a1.choose_loadout({ equipe: 1, rng }));
      eng.set_choices(2, a2.choose_loadout({ equipe: 2, rng }));

      for (let t = 0; t < 28 && !eng.outcome; t += 1) {
        const t0 = performance.now();
        const m1 = a1.plan_turn(eng, 1, { time_budget_ms: b1, seed: 100 + p * 97 + t, rng });
        const d1 = performance.now() - t0;
        const t1 = performance.now();
        const m2 = a2.plan_turn(eng, 2, { time_budget_ms: b2, seed: 200 + p * 97 + t, rng });
        const d2 = performance.now() - t1;
        if (swap === 0) {
          ms_cand += d1;
          ms_base += d2;
        } else {
          ms_base += d1;
          ms_cand += d2;
        }
        turns += 1;
        eng.resolve_turn(m1, m2);
      }

      const won = (swap === 0 && eng.outcome === 'team1') || (swap === 1 && eng.outcome === 'team2');
      const lost = (swap === 0 && eng.outcome === 'team2') || (swap === 1 && eng.outcome === 'team1');
      if (won) w += 1;
      else if (lost) l += 1;
      else d += 1;
    }
  }

  const total = pairs * 2;
  const wr = (w + 0.5 * d) / total;
  const delta_elo = elo_diff_from_wr(wr);
  console.log(
    `${label.padEnd(28)} | ${w}W-${d}D-${l}L (${(wr * 100).toFixed(1)}%) | ΔElo=${delta_elo >= 0 ? '+' : ''}${delta_elo.toFixed(0)} ` +
      `| avgMs: cand=${(ms_cand / turns).toFixed(1)}ms vs base=${(ms_base / turns).toFixed(1)}ms`
  );
}

console.log('=== AlphaStar-H2 Time-Scaling Benchmark (vs alphastar-h2 @ 100ms, 4 threads) ===');
run_matchup({ label: '500ms  vs 100ms (20 games)', cand_budget: 500, base_budget: 100, threads: 4, pairs: 10 });
run_matchup({ label: '2000ms vs 100ms (16 games)', cand_budget: 2000, base_budget: 100, threads: 4, pairs: 8 });
