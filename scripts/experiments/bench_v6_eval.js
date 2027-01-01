'use strict';

/**
 * Benchmark espelhado A/B para AlphaZero v6 (ThorvariumV6Net C++17 AVX2):
 *   - v6-pure vs v5-pure (alphastar-pure)
 *   - v6-qsearch vs v5-pure (testa o Crítico Bilinear Q sem rollouts)
 *   - v6-qsearch vs v6-pure
 *   - v6-super vs alphastar-h2 (e super-hybrid-v6) @ budget configurável
 *
 * Uso:
 *   node scripts/bench_v6_eval.js --v6 models/alphazero_v6.json --pairs 40 --budget 500 --workers 4 --threads 2
 */

const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const DEFAULT_V6_PATH = path.join(ROOT_DIR, 'models', 'alphazero_v6.json');

function parse_args(argv) {
  const opts = {
    v6_path: process.env.THORVARIUM_V6_MODEL || DEFAULT_V6_PATH,
    pairs: 30,
    budget: 500,
    threads: 2,
    workers: null,
    max_rounds: 32,
    suite: 'all', // pure | search | all
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--v6' && argv[i + 1]) opts.v6_path = path.resolve(argv[++i]);
    else if (a === '--pairs' && argv[i + 1]) opts.pairs = Math.max(2, Number(argv[++i]) || 30);
    else if (a === '--budget' && argv[i + 1]) opts.budget = Math.max(50, Number(argv[++i]) || 500);
    else if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 2);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(10, Number(argv[++i]) || 32);
    else if (a === '--suite' && argv[i + 1]) opts.suite = argv[++i];
  }
  if (!opts.workers) {
    opts.workers = Math.max(1, Math.floor(os.cpus().length / opts.threads));
  }
  return opts;
}

function play_one_game(agentA, agentB, { seed, cenario, budgetA, budgetB, max_rounds }) {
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
    const m1 = agentA.plan_turn(eng, 1, { time_budget_ms: budgetA, seed: seed * 97 + r * 2 + 1 });
    const m2 = agentB.plan_turn(eng, 2, { time_budget_ms: budgetB, seed: seed * 97 + r * 2 + 2 });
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
  const { jobs, specA, specB, max_rounds } = workerData;
  const agentA = create_agent(specA.id, specA.opts);
  const agentB = create_agent(specB.id, specB.opts);
  const results = [];
  for (const j of jobs) {
    // Mirrored pair: game 1 (A as team1, B as team2), game 2 (B as team1, A as team2)
    const r1 = play_one_game(agentA, agentB, {
      seed: j.seed,
      cenario: j.cenario,
      budgetA: specA.budget,
      budgetB: specB.budget,
      max_rounds,
    });
    const r2_raw = play_one_game(agentB, agentA, {
      seed: j.seed,
      cenario: j.cenario,
      budgetA: specB.budget,
      budgetB: specA.budget,
      max_rounds,
    });
    const r2 = -r2_raw;
    results.push({ cenario: j.cenario, r1, r2 });
  }
  parentPort.postMessage(results);
} else {
  async function run_matchup(label, specA, specB, opts) {
    const jobs = [];
    for (let i = 0; i < opts.pairs; i += 1) {
      const cenario = i % 3; // balanceado 0, 1, 2
      jobs.push({ seed: 70000 + i * 17, cenario });
    }
    const n_workers = Math.min(opts.workers, jobs.length);
    const buckets = Array.from({ length: n_workers }, () => []);
    jobs.forEach((j, idx) => buckets[idx % n_workers].push(j));

    const t0 = performance.now();
    const parts = await Promise.all(
      buckets.map(
        (chunk) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, {
              workerData: { jobs: chunk, specA, specB, max_rounds: opts.max_rounds },
            });
            w.on('message', resolve);
            w.on('error', reject);
          })
      )
    );
    const all = parts.flat();
    let w = 0, d = 0, l = 0;
    const byCen = [
      { w: 0, d: 0, l: 0 },
      { w: 0, d: 0, l: 0 },
      { w: 0, d: 0, l: 0 },
    ];
    for (const item of all) {
      for (const r of [item.r1, item.r2]) {
        if (r > 0) { w += 1; byCen[item.cenario].w += 1; }
        else if (r < 0) { l += 1; byCen[item.cenario].l += 1; }
        else { d += 1; byCen[item.cenario].d += 1; }
      }
    }
    const st = elo_stats(w, d, l);
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    const cenStr = byCen
      .map((c, idx) => `C${idx}:${((elo_stats(c.w, c.d, c.l).wr) * 100).toFixed(0)}%`)
      .join(' ');
    console.log(
      `${label.padEnd(36)} | ${w}W-${d}D-${l}L (${(st.wr * 100).toFixed(1)}%) | ` +
        `Elo ${st.elo >= 0 ? '+' : ''}${st.elo.toFixed(0)} (±${st.ci95.toFixed(0)}) | ${cenStr} | ${dt}s`
    );
  }

  (async () => {
    const opts = parse_args(process.argv.slice(2));
    console.log(`[bench_v6] model=${opts.v6_path} pairs=${opts.pairs} (${opts.pairs * 2} games/matchup) budget=${opts.budget}ms workers=${opts.workers} threads=${opts.threads}`);
    const v6Pure = { id: 'alphazero-v6-pure', budget: 50, opts: { model_path: opts.v6_path } };
    const v6Q = { id: 'alphazero-v6-qsearch', budget: 50, opts: { model_path: opts.v6_path, k_my: 8, m_opp: 8 } };
    const v5Pure = { id: 'alphastar-pure', budget: 50, opts: {} };
    const v6Super = { id: 'alphazero-v6-super', budget: opts.budget, opts: { model_path: opts.v6_path, threads: opts.threads } };
    const v6Dual = { id: 'alphazero-v6-dual', budget: opts.budget, opts: { root_model_path: opts.v6_path, threads: opts.threads } };
    const v5H2 = { id: 'alphastar-h2', budget: opts.budget, opts: { threads: opts.threads } };
    const v5Super = { id: 'super-hybrid-v6', budget: opts.budget, opts: { threads: opts.threads } };

    if (opts.suite === 'all' || opts.suite === 'pure') {
      await run_matchup('v6-pure vs v5-pure', v6Pure, v5Pure, opts);
      await run_matchup('v6-qsearch(8x8) vs v5-pure', v6Q, v5Pure, opts);
      await run_matchup('v6-qsearch(8x8) vs v6-pure', v6Q, v6Pure, opts);
    }
    if (opts.suite === 'all' || opts.suite === 'search') {
      await run_matchup(`v6-super vs alphastar-h2 @${opts.budget}ms`, v6Super, v5H2, opts);
      await run_matchup(`v6-super vs super-hybrid-v6 @${opts.budget}ms`, v6Super, v5Super, opts);
    }
    if (opts.suite === 'dual') {
      await run_matchup(`v6-dual vs super-hybrid-v6 @${opts.budget}ms`, v6Dual, v5Super, opts);
    }
  })();
}
