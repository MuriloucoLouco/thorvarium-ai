'use strict';

/**
 * Benchmark espelhado A/B para ThorNet-v7 (Multimodal Autoregressive Entity Transformer C++17 AVX2):
 *   - v7-bc-pure vs hardcore & v5-pure (verifica ganho do warm-start BC)
 *   - v7-pure vs hardcore, v7-bc-pure, v5-pure (verifica ganho do RL GPU self-play)
 *   - v7-h2 vs alphastar-h2 @ budget configurável (100ms / 500ms)
 *
 * Uso:
 *   node scripts/bench_v7_eval.js --pairs 30 --suite pure
 *   node scripts/bench_v7_eval.js --pairs 30 --budget 100 --suite search
 */

const os = require('node:os');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const DEFAULT_V7_PATH = path.join(ROOT_DIR, 'models', 'thornet_v7.json');
const DEFAULT_V7_BC_PATH = path.join(ROOT_DIR, 'models', 'thornet_v7_bc.json');

function parse_args(argv) {
  const opts = {
    v7_path: process.env.THORVARIUM_V7_MODEL || DEFAULT_V7_PATH,
    v7_bc_path: DEFAULT_V7_BC_PATH,
    pairs: 30,
    budget: 100,
    threads: 1,
    workers: null,
    max_rounds: 32,
    suite: 'pure', // pure | search | all
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--v7' && argv[i + 1]) opts.v7_path = path.resolve(argv[++i]);
    else if (a === '--v7-bc' && argv[i + 1]) opts.v7_bc_path = path.resolve(argv[++i]);
    else if (a === '--pairs' && argv[i + 1]) opts.pairs = Math.max(2, Number(argv[++i]) || 30);
    else if (a === '--budget' && argv[i + 1]) opts.budget = Math.max(50, Number(argv[++i]) || 100);
    else if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 1);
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
      const cenario = i % 3;
      jobs.push({ seed: 80000 + i * 19, cenario });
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
      .map((c, idx) => `C${idx}:${(elo_stats(c.w, c.d, c.l).wr * 100).toFixed(0)}%`)
      .join(' ');
    console.log(
      `${label.padEnd(36)} | ${w}W-${d}D-${l}L (${(st.wr * 100).toFixed(1)}%) | ` +
        `Elo ${st.elo >= 0 ? '+' : ''}${st.elo.toFixed(0)} (±${st.ci95.toFixed(0)}) | ${cenStr} | ${dt}s`
    );
  }

  (async () => {
    const opts = parse_args(process.argv.slice(2));
    console.log(
      `[bench_v7] model=${opts.v7_path} pairs=${opts.pairs} (${opts.pairs * 2} games/matchup) ` +
        `budget=${opts.budget}ms workers=${opts.workers} threads=${opts.threads}`
    );
    const v7Pure = { id: 'thornet-v7-pure', budget: 50, opts: { model_path: opts.v7_path } };
    const v7Bc = { id: 'thornet-v7-bc-pure', budget: 50, opts: { model_path: opts.v7_bc_path } };
    const v5Pure = { id: 'alphastar-pure', budget: 50, opts: {} };
    const hardcore = { id: 'hardcore', budget: 50, opts: {} };
    const v7H2 = { id: 'thornet-v7-h2', budget: opts.budget, opts: { model_path: opts.v7_path, threads: opts.threads } };
    const v5H2 = { id: 'alphastar-h2', budget: opts.budget, opts: { threads: opts.threads } };

    if (opts.suite === 'all' || opts.suite === 'pure') {
      await run_matchup('v7-bc-pure vs hardcore', v7Bc, hardcore, opts);
      await run_matchup('v7-pure vs hardcore', v7Pure, hardcore, opts);
      await run_matchup('v7-pure vs v7-bc-pure', v7Pure, v7Bc, opts);
      await run_matchup('v7-bc-pure vs v5-pure', v7Bc, v5Pure, opts);
      await run_matchup('v7-pure vs v5-pure', v7Pure, v5Pure, opts);
    }
    if (opts.suite === 'all' || opts.suite === 'search') {
      await run_matchup(`v7-h2 vs alphastar-h2 @${opts.budget}ms`, v7H2, v5H2, opts);
    }
  })();
}
