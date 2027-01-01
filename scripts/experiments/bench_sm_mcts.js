'use strict';

/**
 * Benchmark A/B espelhado: sm-mcts-v6 (árvore crescente RM+ com Progressive Widening)
 * contra alphastar-h2 / alphastar-deep (Double Oracle H=2/H=3).
 *
 * Uso:
 *   node scripts/bench_sm_mcts.js --budget 500 --pairs 30 --workers 8 --threads 1
 *   node scripts/bench_sm_mcts.js --budget 2000 --pairs 50 --workers 4 --threads 2 --opp alphastar-deep
 */

const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function parse_args(argv) {
  const opts = {
    budget: 500,
    pairs: 30,
    workers: 8,
    threads: 1,
    max_rounds: 32,
    opp: 'alphastar-h2',
    a_agent: 'sm-mcts-v6',
    model_path: null,
    root_k: 10,
    max_depth: 8,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--budget' && argv[i + 1]) opts.budget = Math.max(50, Number(argv[++i]) || 500);
    else if (a === '--pairs' && argv[i + 1]) opts.pairs = Math.max(2, Number(argv[++i]) || 30);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 8);
    else if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (a === '--opp' && argv[i + 1]) opts.opp = argv[++i];
    else if (a === '--agent' && argv[i + 1]) opts.a_agent = argv[++i];
    else if (a === '--model' && argv[i + 1]) opts.model_path = path.resolve(argv[++i]);
    else if (a === '--root-k' && argv[i + 1]) opts.root_k = Math.max(4, Number(argv[++i]) || 10);
    else if (a === '--max-depth' && argv[i + 1]) opts.max_depth = Math.max(2, Number(argv[++i]) || 8);
  }
  return opts;
}

function elo_d(wr) {
  if (wr >= 0.999) return '>+600';
  if (wr <= 0.001) return '<-600';
  const d = Math.round(-400 * Math.log10(1 / wr - 1));
  return `${d >= 0 ? '+' : ''}${d}`;
}

if (!isMainThread) {
  const { tasks, opts } = workerData;
  const common = { threads: opts.threads };
  if (opts.model_path) common.model_path = opts.model_path;
  const agentA = create_agent(opts.a_agent, {
    ...common,
    root_k: opts.root_k,
    max_depth: opts.max_depth,
  });
  const agentB = create_agent(opts.opp, { ...common });

  const results = [];
  for (const t of tasks) {
    const rng_setup = mulberry32(t.seed);
    const cen = t.pair_idx % 3; // 0, 1, 2 (incluindo Buraco Negro)
    const scenario = generate_scenario(cen, rng_setup);
    const l1_base = agentA.choose_loadout({ equipe: 1, seed: t.seed + 11, rng: rng_setup });
    const l2_base = agentB.choose_loadout({ equipe: 2, seed: t.seed + 29, rng: rng_setup });
    l1_base.scenario = scenario;
    l2_base.scenario = scenario;

    // Jogo 1: A = team1, B = team2
    // Jogo 2: B = team1, A = team2 (mesmos loadouts e cenário espelhados!)
    for (let swap = 0; swap < 2; swap += 1) {
      const p1 = swap === 0 ? agentA : agentB;
      const p2 = swap === 0 ? agentB : agentA;
      const c1 = {
        ...((swap === 0 ? l1_base : l2_base)),
        equipe: 1,
        scenario,
        ships: (swap === 0 ? l1_base : l2_base).ships.map((s) => ({ ...s })),
      };
      const c2 = {
        ...((swap === 0 ? l2_base : l1_base)),
        equipe: 2,
        scenario,
        ships: (swap === 0 ? l2_base : l1_base).ships.map((s) => ({ ...s })),
      };
      const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });
      const rng1 = mulberry32(t.seed * 17 + swap * 101 + 3);
      const rng2 = mulberry32(t.seed * 31 + swap * 211 + 7);
      let rounds = 0;
      while (!eng.outcome && rounds < opts.max_rounds) {
        const m1 = p1.plan_turn(eng, 1, { time_budget_ms: opts.budget, seed: t.seed + rounds * 13 + swap, rng: rng1 });
        const m2 = p2.plan_turn(eng, 2, { time_budget_ms: opts.budget, seed: t.seed + rounds * 29 + swap + 5, rng: rng2 });
        eng.resolve_turn(m1, m2);
        rounds += 1;
      }
      let winner = eng.outcome || 'draw';
      if (winner === 'team1_win') winner = 'team1';
      if (winner === 'team2_win') winner = 'team2';
      let a_res = 0.5;
      if (swap === 0) {
        if (winner === 'team1') a_res = 1.0;
        else if (winner === 'team2') a_res = 0.0;
      } else {
        if (winner === 'team2') a_res = 1.0;
        else if (winner === 'team1') a_res = 0.0;
      }
      results.push({ pair_idx: t.pair_idx, cen, swap, a_res, rounds });
    }
  }
  parentPort.postMessage(results);
} else {
  const opts = parse_args(process.argv.slice(2));
  const t0 = Date.now();
  const all_tasks = [];
  for (let p = 0; p < opts.pairs; p += 1) {
    all_tasks.push({ pair_idx: p, seed: 5000 + p * 97 });
  }
  const n_workers = Math.min(opts.workers, all_tasks.length, os.cpus().length);
  const buckets = Array.from({ length: n_workers }, () => []);
  all_tasks.forEach((t, idx) => buckets[idx % n_workers].push(t));

  let done = 0;
  const all_res = [];
  console.log(
    `[bench_sm_mcts] ${opts.a_agent} vs ${opts.opp} | budget=${opts.budget}ms | pairs=${opts.pairs} (${opts.pairs * 2} games) | workers=${n_workers} x threads=${opts.threads} | root_k=${opts.root_k} max_depth=${opts.max_depth}`
  );

  for (let w = 0; w < n_workers; w += 1) {
    const worker = new Worker(__filename, { workerData: { tasks: buckets[w], opts } });
    worker.on('message', (res) => {
      all_res.push(...res);
      done += 1;
      if (done === n_workers) {
        let win = 0, draw = 0, loss = 0, rounds = 0;
        const by_cen = [
          { w: 0, d: 0, l: 0 },
          { w: 0, d: 0, l: 0 },
          { w: 0, d: 0, l: 0 },
        ];
        for (const r of all_res) {
          rounds += r.rounds;
          if (r.a_res > 0.75) { win += 1; by_cen[r.cen].w += 1; }
          else if (r.a_res < 0.25) { loss += 1; by_cen[r.cen].l += 1; }
          else { draw += 1; by_cen[r.cen].d += 1; }
        }
        const total = win + draw + loss;
        const wr = (win + 0.5 * draw) / Math.max(1, total);
        const sec = ((Date.now() - t0) / 1000).toFixed(1);
        console.log(
          `\nRESULT (${sec}s): ${opts.a_agent} vs ${opts.opp} @ ${opts.budget}ms -> ${win}W-${draw}D-${loss}L | WR=${(wr * 100).toFixed(1)}% | Elo=${elo_d(wr)} | avg_rounds=${(rounds / total).toFixed(1)}`
        );
        for (let c = 0; c < 3; c += 1) {
          const bc = by_cen[c];
          const tot = bc.w + bc.d + bc.l;
          const cwr = (bc.w + 0.5 * bc.d) / Math.max(1, tot);
          console.log(`  Cen ${c}: ${bc.w}W-${bc.d}D-${bc.l}L (${(cwr * 100).toFixed(1)}%, ${elo_d(cwr)})`);
        }
      }
    });
    worker.on('error', (err) => {
      console.error(err);
      process.exit(1);
    });
  }
}
