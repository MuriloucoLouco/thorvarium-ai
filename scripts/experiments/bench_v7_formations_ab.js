'use strict';

/**
 * Experimento 2 — Ablação A/B de Formações Coordenadas 3-Naves (Pinça + Crossfire Net + Hammer&Anvil)
 * e Co-Evolução Nash-Counter / Coord-Polish dentro do thornet-v7-h2 (CPU, $0).
 */

const os = require('node:os');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function play_one(aA, aB, { seed, cenario, budget }) {
  const rng = mulberry32(seed);
  const scenario = generate_scenario(cenario, rng);
  const lA = aA.choose_loadout({ equipe: 1, seed: seed * 13 + 1, rng });
  const lB = aB.choose_loadout({ equipe: 2, seed: seed * 13 + 2, rng });
  const eng = new BattleEngine({
    team1_choices: { ...lA, equipe: 1, scenario },
    team2_choices: { ...lB, equipe: 2, scenario },
    version: 'v2',
  });
  for (let r = 1; r <= 32 && !eng.outcome; r += 1) {
    const m1 = aA.plan_turn(eng, 1, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 1 });
    const m2 = aB.plan_turn(eng, 2, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 2 });
    eng.resolve_turn(m1, m2);
  }
  if (eng.outcome === 'team1' || eng.outcome === 'team1_win') return 1;
  if (eng.outcome === 'team2' || eng.outcome === 'team2_win') return -1;
  return 0;
}

function elo_stats(w, d, l) {
  const n = w + d + l || 1;
  const wr = (w + 0.5 * d) / n;
  const clamped = Math.min(0.995, Math.max(0.005, wr));
  const elo = -400 * Math.log10(1 / clamped - 1);
  const se = Math.sqrt((wr * (1 - wr)) / n);
  const ci95 = 0.5 * (-400 * Math.log10(1 / Math.min(0.995, wr + 1.96 * se) - 1) - (-400 * Math.log10(1 / Math.max(0.005, wr - 1.96 * se) - 1)));
  return { wr, elo, ci95 };
}

if (!isMainThread) {
  const { jobs, specA, specB, budget } = workerData;
  const aA = create_agent(specA.id, specA.opts);
  const aB = create_agent(specB.id, specB.opts);
  const out = [];
  for (const j of jobs) {
    const r1 = play_one(aA, aB, { seed: j.seed, cenario: j.cenario, budget });
    const r2 = -play_one(aB, aA, { seed: j.seed, cenario: j.cenario, budget });
    out.push({ cenario: j.cenario, r1, r2 });
  }
  parentPort.postMessage(out);
} else {
  async function run_ab(label, specA, specB, { pairs, budget, workers }) {
    const jobs = [];
    for (let i = 0; i < pairs; i += 1) jobs.push({ seed: 95000 + i * 29, cenario: i % 3 });
    const nw = Math.min(workers, jobs.length);
    const buckets = Array.from({ length: nw }, () => []);
    jobs.forEach((j, idx) => buckets[idx % nw].push(j));
    const t0 = performance.now();
    const parts = await Promise.all(
      buckets.map((chunk) => new Promise((res, rej) => {
        const w = new Worker(__filename, { workerData: { jobs: chunk, specA, specB, budget } });
        w.on('message', res);
        w.on('error', rej);
      }))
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
      `${label.padEnd(44)} | ${w}W-${d}D-${l}L (${(st.wr * 100).toFixed(1)}%) | ` +
      `Elo ${st.elo >= 0 ? '+' : ''}${st.elo.toFixed(0)} (±${st.ci95.toFixed(0)}) | ${cenStr} | ${dt}s`
    );
  }

  (async () => {
    const workers = Math.min(4, os.cpus().length);
    const baseV7 = { id: 'thornet-v7-h2', opts: { threads: 1, flags: 1, grandmaster_seeds: false, formations: false } };
    console.log('=== ABLAÇÃO A/B: FORMAÇÕES 3-NAVES & CO-EVO NASH-COUNTER (vs baseline v7-h2 @ 100ms, 60 jogos cada) ===');
    await run_ab('A. +Formations (Pincer+Crossfire+Hammer)', { id: 'thornet-v7-h2', opts: { threads: 1, flags: 1, formations: true } }, baseV7, { pairs: 30, budget: 100, workers });
    await run_ab('B. +Grandmaster+Formations', { id: 'thornet-v7-h2', opts: { threads: 1, flags: 1, grandmaster_seeds: true, formations: true } }, baseV7, { pairs: 30, budget: 100, workers });
    await run_ab('C. +NashCounter+CoordPolish (flags=25)', { id: 'thornet-v7-h2', opts: { threads: 1, flags: 1 | 8 | 16, formations: true } }, baseV7, { pairs: 30, budget: 100, workers });
    await run_ab('D. FULL (GM+Form+NashCnt+GMPol+Wide)', { id: 'thornet-v7-h2', opts: { threads: 1, flags: 1 | 8 | 16 | 128 | 1024, grandmaster_seeds: true, formations: true } }, baseV7, { pairs: 30, budget: 100, workers });
  })();
}
