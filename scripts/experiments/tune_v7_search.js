'use strict';

/**
 * Ablação A/B rápida de hiperparâmetros de busca para ThorNet-v7 (Tier 1 CPU, $0)
 * contra o campeão anterior alphastar-h2 (v5) em 100ms e 500ms.
 */

const os = require('node:os');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function play_one_game(agentA, agentB, { seed, cenario, budget, max_rounds = 32 }) {
  const rng = mulberry32(seed);
  const scenario = generate_scenario(cenario, rng);
  const lA = agentA.choose_loadout({ equipe: 1, seed: seed * 13 + 1, rng });
  const lB = agentB.choose_loadout({ equipe: 2, seed: seed * 13 + 2, rng });
  const eng = new BattleEngine({
    team1_choices: { ...lA, equipe: 1, scenario },
    team2_choices: { ...lB, equipe: 2, scenario },
    version: 'v2',
  });
  for (let r = 1; r <= max_rounds && !eng.outcome; r += 1) {
    const m1 = agentA.plan_turn(eng, 1, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 1 });
    const m2 = agentB.plan_turn(eng, 2, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 2 });
    eng.resolve_turn(m1, m2);
  }
  if (eng.outcome === 'team1' || eng.outcome === 'team1_win') return 1;
  if (eng.outcome === 'team2' || eng.outcome === 'team2_win') return -1;
  return 0;
}

function elo_stats(w, d, l) {
  const n = w + d + l;
  if (n === 0) return { wr: 0.5, elo: 0, ci95: 0 };
  const wr = (w + 0.5 * d) / n;
  const clamped = Math.min(0.995, Math.max(0.005, wr));
  const elo = -400 * Math.log10(1 / clamped - 1);
  const se = Math.sqrt((wr * (1 - wr)) / n);
  const wr_hi = Math.min(0.995, wr + 1.96 * se);
  const wr_lo = Math.max(0.005, wr - 1.96 * se);
  const ci95 = 0.5 * (-400 * Math.log10(1 / wr_hi - 1) - (-400 * Math.log10(1 / wr_lo - 1)));
  return { wr, elo, ci95 };
}

if (!isMainThread) {
  const { jobs, specA, specB, budget } = workerData;
  const aA = create_agent(specA.id, specA.opts);
  const aB = create_agent(specB.id, specB.opts);
  const res = [];
  for (const j of jobs) {
    const r1 = play_one_game(aA, aB, { seed: j.seed, cenario: j.cenario, budget });
    const r2 = -play_one_game(aB, aA, { seed: j.seed, cenario: j.cenario, budget });
    res.push({ cenario: j.cenario, r1, r2 });
  }
  parentPort.postMessage(res);
} else {
  async function run_ab(label, specA, specB, { pairs, budget, workers }) {
    const jobs = [];
    for (let i = 0; i < pairs; i += 1) {
      jobs.push({ seed: 91000 + i * 23, cenario: i % 3 });
    }
    const n_w = Math.min(workers, jobs.length);
    const buckets = Array.from({ length: n_w }, () => []);
    jobs.forEach((j, idx) => buckets[idx % n_w].push(j));
    const t0 = performance.now();
    const parts = await Promise.all(
      buckets.map(
        (chunk) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, { workerData: { jobs: chunk, specA, specB, budget } });
            w.on('message', resolve);
            w.on('error', reject);
          })
      )
    );
    const all = parts.flat();
    let w = 0, d = 0, l = 0;
    const byCen = [{ w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }];
    for (const item of all) {
      for (const r of [item.r1, item.r2]) {
        if (r > 0) { w += 1; byCen[item.cenario].w += 1; }
        else if (r < 0) { l += 1; byCen[item.cenario].l += 1; }
        else { d += 1; byCen[item.cenario].d += 1; }
      }
    }
    const st = elo_stats(w, d, l);
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    const cenStr = byCen.map((c, idx) => `C${idx}:${(elo_stats(c.w, c.d, c.l).wr * 100).toFixed(0)}%`).join(' ');
    console.log(
      `${label.padEnd(42)} | ${w}W-${d}D-${l}L (${(st.wr * 100).toFixed(1)}%) | ` +
      `Elo ${st.elo >= 0 ? '+' : ''}${st.elo.toFixed(0)} (±${st.ci95.toFixed(0)}) | ${cenStr} | ${dt}s`
    );
    return { label, w, d, l, ...st };
  }

  (async () => {
    const workers = Math.min(4, os.cpus().length);
    const v5 = { id: 'alphastar-h2', opts: { threads: 1 } };
    const configs = [
      ['v7-opt-E1 (h2=0, k=7, vb=0.55)',    { id: 'thornet-v7-h2', opts: { threads: 1, nnue_blend: 0.35, v7_value_blend: 0.55, h2_weight: 0.0,  top_k: 7, pop_size: 24, my_neural_seeds: 8, opp_neural_seeds: 6 } }],
      ['v7-opt-H2 (h2=0.35, k=7, vb=0.55)', { id: 'thornet-v7-h2', opts: { threads: 1, nnue_blend: 0.35, v7_value_blend: 0.55, h2_weight: 0.35, top_k: 7, pop_size: 24, my_neural_seeds: 8, opp_neural_seeds: 6 } }],
      ['v7-opt-H2-hiV (h2=0.40, k=7, vb=0.65)', { id: 'thornet-v7-h2', opts: { threads: 1, nnue_blend: 0.35, v7_value_blend: 0.65, h2_weight: 0.40, top_k: 7, pop_size: 24, my_neural_seeds: 8, opp_neural_seeds: 6 } }],
    ];
    console.log('=== Tuning ThorNet-v7-h2 vs alphastar-h2 @ 100ms (60 games each) ===');
    for (const [label, spec] of configs) {
      await run_ab(label, spec, v5, { pairs: 30, budget: 100, workers });
    }
    console.log('\n=== Confirming Top Configs vs alphastar-h2 @ 500ms (60 games each) ===');
    for (const [label, spec] of configs.slice(0, 2)) {
      await run_ab(`${label} @500ms`, spec, v5, { pairs: 30, budget: 500, workers });
    }
  })();
}
