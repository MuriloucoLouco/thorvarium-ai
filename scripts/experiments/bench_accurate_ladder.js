'use strict';

/**
 * Benchmark de alta precisão em escada conectada (360 partidas) até 5000 ms (H=3),
 * com progresso ao vivo por etapa, ranking parcial e salvamento de .md + .matches.json.
 *
 * Uso:
 *   nice -n 15 node scripts/bench_accurate_ladder.js --workers 2 --threads 4 --save results/bench_accurate_5s.md
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');
const { compute_ratings } = require('../../arena/rating.js');

const V3_PATH = path.join(__dirname, '..', '..', 'models', 'alphastar_v3.json');
const NN6_PATH = path.join(__dirname, '..', '..', 'models', 'nnue_v6.json');

const ROSTER = [
  { id: 'v5-5000ms-H3', agent: 'alphastar-deep', budget: 5000 },
  { id: 'v5-2000ms', agent: 'alphastar-deep', budget: 2000 },
  { id: 'v5-500ms', agent: 'alphastar-h2', budget: 500 },
  { id: 'v5-100ms', agent: 'alphastar-h2', budget: 100 },
  { id: 'v3-100ms', agent: 'alphastar-h2', budget: 100, extra_opts: { model_path: V3_PATH, nnue_model_path: NN6_PATH } },
  { id: 'v5-pure', agent: 'alphastar-pure', budget: 100, fixed_threads: 1 },
  { id: 'nnue-v6-100ms', agent: 'nnue-v6-native', budget: 100 },
  { id: 'hardcore', agent: 'hardcore', budget: 100, fixed_threads: 1 },
  { id: 'legacy-dificil', agent: 'legacy-dificil', budget: 100, fixed_threads: 1 },
];
const BY_ID = Object.fromEntries(ROSTER.map((r) => [r.id, r]));

function parse_args(argv) {
  const opts = {
    threads: 4,
    workers: null,
    max_rounds: 32,
    save: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 4);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (a === '--save' && argv[i + 1]) opts.save = path.resolve(argv[++i]);
  }
  if (!opts.workers) {
    opts.workers = Math.max(1, Math.floor(os.cpus().length / opts.threads));
  }
  return opts;
}

function fmt_dur(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return m > 0 ? `${m}m${String(r).padStart(2, '0')}s` : `${r}s`;
}

function elo_d(wr) {
  if (wr >= 0.999) return '>+600';
  if (wr <= 0.001) return '<-600';
  const d = Math.round(-400 * Math.log10(1 / wr - 1));
  return `${d >= 0 ? '+' : ''}${d}`;
}

function summarize_pair(a_id, b_id, matches) {
  let w = 0, d = 0, l = 0, rounds = 0;
  for (const m of matches) {
    rounds += m.rounds;
    if (m.p1 === a_id) {
      if (m.winner === 'team1') w += 1;
      else if (m.winner === 'team2') l += 1;
      else d += 1;
    } else {
      if (m.winner === 'team2') w += 1;
      else if (m.winner === 'team1') l += 1;
      else d += 1;
    }
  }
  const n = matches.length;
  const wr = n > 0 ? (w + 0.5 * d) / n : 0.5;
  return { w, d, l, n, wr, delta: elo_d(wr), avg_r: n > 0 ? (rounds / n).toFixed(1) : '0.0' };
}

function format_ranking(title, matches) {
  const active = new Set();
  for (const m of matches) { active.add(m.p1); active.add(m.p2); }
  const ids = ROSTER.map((r) => r.id).filter((id) => active.has(id));
  const res = compute_ratings(ids, matches, { anchor_name: 'legacy-dificil', anchor_rating: 1000 });
  const lines = [
    `## ${title}`,
    '',
    '| # | Agente | Elo | Glicko-2 (±2RD) | V-E-D | Winrate | Rounds med. | ms/turno |',
    '| :-: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |',
  ];
  res.leaderboard.forEach((row, i) => {
    lines.push(
      `| ${i + 1} | ${row.name} | **${row.elo}** | ${row.glicko_rating} ± ${2 * row.glicko_rd} | ${row.wins}-${row.draws}-${row.losses} | ${(row.winrate * 100).toFixed(1)}% | ${row.avg_rounds.toFixed(2)} | ${row.avg_ms_per_turn.toFixed(1)} ms |`
    );
  });
  return lines.join('\n');
}

if (!isMainThread) {
  const { jobs, threads, max_rounds } = workerData;
  const cache = new Map();
  const get = (id) => {
    if (!cache.has(id)) {
      const cfg = BY_ID[id];
      cache.set(id, create_agent(cfg.agent, { threads: cfg.fixed_threads || threads, ...(cfg.extra_opts || {}) }));
    }
    return cache.get(id);
  };
  const out = [];
  for (const job of jobs) {
    const a1 = get(job.p1);
    const a2 = get(job.p2);
    const b1 = BY_ID[job.p1].budget;
    const b2 = BY_ID[job.p2].budget;
    const rng = mulberry32(job.seed);
    const eng = new BattleEngine();
    const c1 = a1.choose_loadout({ equipe: 1, seed: job.seed * 3 + 1, rng });
    const c2 = a2.choose_loadout({ equipe: 2, seed: job.seed * 3 + 2, rng });
    if (job.forced_scenario !== null && job.forced_scenario !== undefined) {
      const sc = generate_scenario(job.forced_scenario, mulberry32(job.seed * 19 + 7));
      c1.scenario = sc;
      c2.scenario = sc;
    }
    eng.set_choices(1, c1);
    eng.set_choices(2, c2);

    let p1_ms = 0, p2_ms = 0, turns = 0;
    for (let t = 0; t < max_rounds && !eng.outcome; t += 1) {
      const s0 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: b1, seed: job.seed * 97 + t * 2 + 1, rng });
      p1_ms += performance.now() - s0;
      const s1 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: b2, seed: job.seed * 97 + t * 2 + 2, rng });
      p2_ms += performance.now() - s1;
      eng.resolve_turn(m1, m2);
      turns += 1;
    }
    const r = {
      block: job.block,
      ladder: job.ladder,
      p1: job.p1,
      p2: job.p2,
      winner: eng.outcome || 'draw',
      rounds: turns,
      p1_ms_sum: p1_ms,
      p1_turns: turns,
      p2_ms_sum: p2_ms,
      p2_turns: turns,
    };
    out.push(r);
    parentPort.postMessage({ type: 'progress', r });
  }
  parentPort.postMessage({ type: 'done', out });
} else {
  const opts = parse_args(process.argv.slice(2));
  let seed = 120001;
  const make_pairs = (block, a, b, pairs, { ladder = true, forced_scenario = null } = {}) => {
    const arr = [];
    for (let i = 0; i < pairs; i += 1) {
      arr.push({ block, ladder, forced_scenario, p1: a, p2: b, seed });
      arr.push({ block, ladder, forced_scenario, p1: b, p2: a, seed });
      seed += 1;
    }
    return arr;
  };

  const stage1 = [
    ...make_pairs('hc_vs_leg', 'hardcore', 'legacy-dificil', 10),
    ...make_pairs('nn6_vs_leg', 'nnue-v6-100ms', 'legacy-dificil', 10),
    ...make_pairs('nn6_vs_hc', 'nnue-v6-100ms', 'hardcore', 12),
    ...make_pairs('pure_vs_hc', 'v5-pure', 'hardcore', 12),
    ...make_pairs('pure_vs_nn6', 'v5-pure', 'nnue-v6-100ms', 16),
    ...make_pairs('v3_100_vs_pure', 'v3-100ms', 'v5-pure', 16),
    ...make_pairs('v5_100_vs_v3_100', 'v5-100ms', 'v3-100ms', 16),
    ...make_pairs('100_vs_nn6', 'v5-100ms', 'nnue-v6-100ms', 12),
    ...make_pairs('500_vs_100', 'v5-500ms', 'v5-100ms', 20),
    ...make_pairs('bh_500_vs_100', 'v5-500ms', 'v5-100ms', 12, { ladder: false, forced_scenario: 2 }),
    ...make_pairs('bh_100_vs_nn6', 'v5-100ms', 'nnue-v6-100ms', 10, { ladder: false, forced_scenario: 2 }),
  ];
  const stage2 = [
    ...make_pairs('2s_vs_500', 'v5-2000ms', 'v5-500ms', 16),
    ...make_pairs('2s_vs_100', 'v5-2000ms', 'v5-100ms', 12),
  ];
  const stage3 = [
    ...make_pairs('5s_vs_2s', 'v5-5000ms-H3', 'v5-2000ms', 14),
    ...make_pairs('5s_vs_500', 'v5-5000ms-H3', 'v5-500ms', 8),
  ];

  const stages = [
    { name: 'Etapa 1/3 — Base, Rapidas (100ms/500ms) & Buraco Negro', jobs: stage1, verbose: false },
    { name: 'Etapa 2/3 — Deep Think 2000ms (vs 500ms e 100ms)', jobs: stage2, verbose: true },
    { name: 'Etapa 3/3 — Topo 5000ms H=3 (vs 2000ms e 500ms)', jobs: stage3, verbose: true },
  ];

  const total = stages.reduce((a, s) => a + s.jobs.length, 0);
  console.log(`=== Benchmark Preciso Thorvarium-AI (${total} partidas | ${opts.workers} workers x ${opts.threads} threads) ===`);

  const t_global = performance.now();
  const all = [];
  const by_block = {};

  async function run_stage(st) {
    const t_st = performance.now();
    const buckets = Array.from({ length: opts.workers }, () => []);
    st.jobs.forEach((j, idx) => buckets[idx % opts.workers].push(j));
    console.log(`\n--- ${st.name} (${st.jobs.length} partidas) ---`);
    let done = 0;
    let last_log = 0;
    await Promise.all(
      buckets.map(
        (chunk) =>
          new Promise((resolve, reject) => {
            if (!chunk.length) return resolve([]);
            const w = new Worker(__filename, {
              workerData: { jobs: chunk, threads: opts.threads, max_rounds: opts.max_rounds },
            });
            w.on('message', (msg) => {
              if (msg.type === 'progress') {
                const r = msg.r;
                done += 1;
                all.push(r);
                if (!by_block[r.block]) by_block[r.block] = [];
                by_block[r.block].push(r);
                const now = performance.now();
                if (st.verbose || done === st.jobs.length || now - last_log >= 8000) {
                  last_log = now;
                  const el = (now - t_st) / 1000;
                  const eta = (el / done) * (st.jobs.length - done);
                  const wn = r.winner === 'team1' ? r.p1 : r.winner === 'team2' ? r.p2 : 'EMPATE';
                  console.log(`  [${done}/${st.jobs.length} | ${fmt_dur(el)} | ETA ~${fmt_dur(eta)}] ${r.p1} vs ${r.p2} -> ${wn} (${r.rounds}r)`);
                }
              } else if (msg.type === 'done') {
                resolve(msg.out);
              }
            });
            w.on('error', reject);
          })
      )
    );
  }

  (async () => {
    for (let i = 0; i < stages.length; i += 1) {
      await run_stage(stages[i]);
      if (i < stages.length - 1) {
        console.log(
          '\n' +
            format_ranking(
              `Ranking Parcial apos Etapa ${i + 1}/3 (${all.length}/${total} partidas | ${fmt_dur((performance.now() - t_global) / 1000)})`,
              all.filter((m) => m.ladder)
            )
        );
      }
    }

    const total_s = ((performance.now() - t_global) / 1000).toFixed(1);
    const ladder = all.filter((m) => m.ladder);
    const pair_defs = [
      ['5s_vs_2s', 'v5-5000ms-H3', 'v5-2000ms', '5000ms (H=3) vs 2000ms'],
      ['5s_vs_500', 'v5-5000ms-H3', 'v5-500ms', '5000ms (H=3) vs 500ms'],
      ['2s_vs_500', 'v5-2000ms', 'v5-500ms', '2000ms vs 500ms'],
      ['2s_vs_100', 'v5-2000ms', 'v5-100ms', '2000ms vs 100ms'],
      ['500_vs_100', 'v5-500ms', 'v5-100ms', '500ms vs 100ms'],
      ['v5_100_vs_v3_100', 'v5-100ms', 'v3-100ms', 'v5-100ms vs v3-100ms'],
      ['v3_100_vs_pure', 'v3-100ms', 'v5-pure', 'v3-100ms vs v5-pure (0.9ms)'],
      ['pure_vs_nn6', 'v5-pure', 'nnue-v6-100ms', 'v5-pure (0.9ms) vs nnue-v6'],
      ['bh_500_vs_100', 'v5-500ms', 'v5-100ms', '[Buraco Negro] 500ms vs 100ms'],
      ['bh_100_vs_nn6', 'v5-100ms', 'nnue-v6-100ms', '[Buraco Negro] 100ms vs nnue-v6'],
    ];

    const lines = [
      `# Benchmark de Alta Precisao — Thorvarium-AI (${all.length} partidas | ${total_s}s | ${opts.workers}w x ${opts.threads}t)`,
      '',
      '## Confrontos Diretos',
      '',
      '| Confronto | Placar (V-E-D) | Winrate | ΔElo direto | Rounds med. |',
      '| :--- | :---: | ---: | ---: | ---: |',
    ];
    for (const [blk, a, b, lbl] of pair_defs) {
      const s = summarize_pair(a, b, by_block[blk] || []);
      lines.push(`| ${lbl} (${s.n}g) | **${s.w}-${s.d}-${s.l}** | **${(s.wr * 100).toFixed(1)}%** | ${s.delta} | ${s.avg_r} |`);
    }
    lines.push('');
    lines.push(format_ranking('Ranking Unificado Convergido (Bradley-Terry MLE, ancora legacy-dificil = 1000)', ladder));

    const report = lines.join('\n');
    console.log('\n' + report);

    if (opts.save) {
      fs.mkdirSync(path.dirname(opts.save), { recursive: true });
      fs.writeFileSync(opts.save, report + '\n', 'utf8');
      const json_p = opts.save.replace(/\.md$/i, '') + '.matches.json';
      fs.writeFileSync(json_p, JSON.stringify({ roster: ROSTER, matches: all }, null, 2), 'utf8');
      console.log(`\nSalvo em: ${opts.save}\nPartidas brutas: ${json_p}`);
    }
  })().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
