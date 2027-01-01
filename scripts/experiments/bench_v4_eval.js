'use strict';

/**
 * Avaliação completa em escada conectada para medir o ganho do AlphaStar v4
 * (Coordenação Autoregressiva + KataGo Aux + R-NaD) sobre o AlphaStar v3:
 *
 *   legacy-dificil <-> hardcore <-> nnue-v5 <-> pure (v3/v4) <-> 100ms (v3/v4)
 *       <-> 500ms (v3/v4) <-> 2000ms (v3/v4)
 *   + Bloco isolado de Cenário 2 (Buraco Negro).
 *
 * Uso:
 *   npm run bench:v4
 *   node scripts/bench_v4_eval.js --v4 models/alphastar_v4.json --v3 models/alphastar_v3.json
 *   node scripts/bench_v4_eval.js --quick --workers 2 --threads 4 --save results/bench_v4_eval.md
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');
const { compute_ratings } = require('../../arena/rating.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const DEFAULT_V4_PATH = path.join(ROOT_DIR, 'models', 'alphastar_v4.json');
const DEFAULT_V3_PATH = path.join(ROOT_DIR, 'models', 'alphastar_v3.json');

function parse_args(argv) {
  const opts = {
    v4_path: DEFAULT_V4_PATH,
    v3_path: DEFAULT_V3_PATH,
    quick: false,
    threads: 4,
    workers: null,
    max_rounds: 32,
    save: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--v4' && argv[i + 1]) opts.v4_path = path.resolve(argv[++i]);
    else if (a === '--v3' && argv[i + 1]) opts.v3_path = path.resolve(argv[++i]);
    else if (a === '--quick') opts.quick = true;
    else if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 4);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (a === '--save' && argv[i + 1]) opts.save = path.resolve(argv[++i]);
  }
  if (!opts.workers) {
    opts.workers = Math.max(1, Math.floor(os.cpus().length / opts.threads));
  }
  return opts;
}

function build_roster(opts) {
  const b_fast = opts.quick ? 50 : 100;
  const b_mid = opts.quick ? 200 : 500;
  const b_deep = opts.quick ? 500 : 2000;
  const list = [
    { id: 'legacy-dificil', agent: 'legacy-dificil', budget: b_fast, fixed_threads: 1, model_path: null },
    { id: 'hardcore', agent: 'hardcore', budget: b_fast, fixed_threads: 1, model_path: null },
    { id: 'nnue-v5-100ms', agent: 'nnue-v5-native', budget: b_fast, model_path: null },
    { id: 'v3-pure', agent: 'alphastar-pure', budget: b_fast, fixed_threads: 1, model_path: opts.v3_path },
    { id: 'v4-pure', agent: 'alphastar-pure', budget: b_fast, fixed_threads: 1, model_path: opts.v4_path },
    { id: `v3-${b_fast}ms`, agent: 'alphastar-h2', budget: b_fast, model_path: opts.v3_path },
    { id: `v4-${b_fast}ms`, agent: 'alphastar-h2', budget: b_fast, model_path: opts.v4_path },
    { id: `v3-${b_mid}ms`, agent: 'alphastar-h2', budget: b_mid, model_path: opts.v3_path },
    { id: `v4-${b_mid}ms`, agent: 'alphastar-h2', budget: b_mid, model_path: opts.v4_path },
    { id: `v3-${b_deep}ms`, agent: 'alphastar-deep', budget: b_deep, model_path: opts.v3_path },
    { id: `v4-${b_deep}ms`, agent: 'alphastar-deep', budget: b_deep, model_path: opts.v4_path },
  ];
  return { list, b_fast, b_mid, b_deep };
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

function format_ranking(title, roster, matches) {
  const active = new Set();
  for (const m of matches) { active.add(m.p1); active.add(m.p2); }
  const ids = roster.map((r) => r.id).filter((id) => active.has(id));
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
  const { jobs, roster, threads, max_rounds } = workerData;
  const by_id = Object.fromEntries(roster.map((r) => [r.id, r]));
  const cache = new Map();
  const get = (id) => {
    if (!cache.has(id)) {
      const cfg = by_id[id];
      const opts = { threads: cfg.fixed_threads || threads };
      if (cfg.model_path) opts.model_path = cfg.model_path;
      cache.set(id, create_agent(cfg.agent, opts));
    }
    return cache.get(id);
  };
  for (const job of jobs) {
    const a1 = get(job.p1);
    const a2 = get(job.p2);
    const b1 = by_id[job.p1].budget;
    const b2 = by_id[job.p2].budget;
    const rng = mulberry32(job.seed);
    const c1 = a1.choose_loadout({ equipe: 1, seed: job.seed * 2 + 1, rng });
    const c2 = a2.choose_loadout({ equipe: 2, seed: job.seed * 2 + 2, rng });
    if (job.forced_cenario !== null && job.forced_cenario !== undefined) {
      const sc = generate_scenario(job.forced_cenario, rng);
      c1.scenario = sc;
      c2.scenario = sc;
    }
    const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });
    let p1_ms_sum = 0, p1_turns = 0, p2_ms_sum = 0, p2_turns = 0;
    while (!eng.outcome && eng.round <= max_rounds) {
      const t1 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: b1, seed: job.seed * 100 + eng.round * 2, rng });
      p1_ms_sum += performance.now() - t1;
      p1_turns += 1;

      const t2 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: b2, seed: job.seed * 100 + eng.round * 2 + 1, rng });
      p2_ms_sum += performance.now() - t2;
      p2_turns += 1;

      eng.resolve_turn(m1, m2);
    }
    parentPort.postMessage({
      block: job.block,
      p1: job.p1,
      p2: job.p2,
      winner: eng.outcome || 'draw',
      rounds: eng.round,
      p1_ms_sum,
      p1_turns,
      p2_ms_sum,
      p2_turns,
    });
  }
  process.exit(0);
}

function make_pairs(block, a, b, n_pairs, base_seed, forced_cenario = null) {
  const jobs = [];
  for (let i = 0; i < n_pairs; i += 1) {
    const seed = base_seed + i;
    jobs.push({ block, p1: a, p2: b, seed, forced_cenario });
    jobs.push({ block, p1: b, p2: a, seed, forced_cenario });
  }
  return jobs;
}

async function run_jobs(jobs, roster, opts) {
  const buckets = Array.from({ length: Math.min(opts.workers, jobs.length) }, () => []);
  jobs.forEach((j, idx) => buckets[idx % buckets.length].push(j));
  const results = [];
  const t0 = performance.now();
  await Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          const w = new Worker(__filename, {
            workerData: { jobs: chunk, roster, threads: opts.threads, max_rounds: opts.max_rounds },
          });
          w.on('message', (msg) => {
            results.push(msg);
            const done = results.length;
            const total = jobs.length;
            if (done === total || done % Math.max(2, Math.floor(total / 8)) === 0) {
              const dt = (performance.now() - t0) / 1000;
              const eta = done > 0 ? (dt / done) * (total - done) : 0;
              process.stdout.write(`  [${done}/${total}] ${fmt_dur(dt)} decorridos | ETA ~${fmt_dur(eta)}\n`);
            }
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`Worker exited with code ${code}`));
            else resolve();
          });
        })
    )
  );
  return results;
}

async function main() {
  const opts = parse_args(process.argv.slice(2));
  if (!fs.existsSync(opts.v4_path)) {
    console.error(`Modelo v4 não encontrado em: ${opts.v4_path}`);
    console.error('Exporte primeiro com: PYTHONPATH=. .venv/bin/python agents/rl/export_alphastar.py models/alphastar_v4.pt');
    process.exit(1);
  }
  if (!fs.existsSync(opts.v3_path)) {
    console.error(`Modelo v3 não encontrado em: ${opts.v3_path}`);
    process.exit(1);
  }

  const { list: roster, b_fast, b_mid, b_deep } = build_roster(opts);
  const q = opts.quick;
  const f3 = `v3-${b_fast}ms`, f4 = `v4-${b_fast}ms`;
  const m3 = `v3-${b_mid}ms`, m4 = `v4-${b_mid}ms`;
  const d3 = `v3-${b_deep}ms`, d4 = `v4-${b_deep}ms`;

  const stages = [
    {
      name: 'Etapa 1: Rede Pura + Calibração + Buraco Negro',
      jobs: [
        ...make_pairs('v4-pure vs v3-pure', 'v4-pure', 'v3-pure', q ? 12 : 60, 41000),
        ...make_pairs('v4-100ms vs v3-100ms', f4, f3, q ? 6 : 20, 42000),
        ...make_pairs('[Buraco Negro] v4 vs v3', f4, f3, q ? 4 : 14, 43000, 2),
        ...make_pairs('v4-pure vs nnue-v5', 'v4-pure', 'nnue-v5-100ms', q ? 4 : 10, 44000),
        ...make_pairs('v3-pure vs nnue-v5', 'v3-pure', 'nnue-v5-100ms', q ? 4 : 10, 44500),
        ...make_pairs('nnue-v5 vs hardcore', 'nnue-v5-100ms', 'hardcore', q ? 4 : 8, 45000),
        ...make_pairs('hardcore vs legacy-dificil', 'hardcore', 'legacy-dificil', q ? 4 : 8, 45500),
        ...make_pairs('v4-100ms vs nnue-v5', f4, 'nnue-v5-100ms', q ? 4 : 10, 46000),
        ...make_pairs('v3-100ms vs nnue-v5', f3, 'nnue-v5-100ms', q ? 4 : 10, 46500),
      ],
    },
    {
      name: `Etapa 2: Busca Média (${b_mid} ms)`,
      jobs: [
        ...make_pairs(`v4-${b_mid}ms vs v3-${b_mid}ms`, m4, m3, q ? 4 : 16, 47000),
        ...make_pairs(`v4-${b_mid}ms vs v4-${b_fast}ms`, m4, f4, q ? 4 : 10, 47500),
        ...make_pairs(`v3-${b_mid}ms vs v3-${b_fast}ms`, m3, f3, q ? 4 : 10, 48000),
      ],
    },
    {
      name: `Etapa 3: Deep Think (${b_deep} ms)`,
      jobs: [
        ...make_pairs(`v4-${b_deep}ms vs v3-${b_deep}ms`, d4, d3, q ? 3 : 12, 49000),
        ...make_pairs(`v4-${b_deep}ms vs v4-${b_mid}ms`, d4, m4, q ? 3 : 8, 49500),
        ...make_pairs(`v3-${b_deep}ms vs v3-${b_mid}ms`, d3, m3, q ? 3 : 8, 50000),
      ],
    },
  ];

  const all_matches = [];
  const t_all = performance.now();
  console.log(`=== Benchmark AlphaStar v4 vs v3 (${opts.workers}w x ${opts.threads}t) ===`);
  console.log(`v4: ${opts.v4_path}`);
  console.log(`v3: ${opts.v3_path}\n`);

  for (const st of stages) {
    console.log(`>>> ${st.name} (${st.jobs.length} partidas)`);
    const res = await run_jobs(st.jobs, roster, opts);
    all_matches.push(...res);
    console.log(`\n${format_ranking(`Ranking Parcial — ${st.name}`, roster, all_matches)}\n`);
  }

  const elapsed_s = ((performance.now() - t_all) / 1000).toFixed(1);
  const direct_blocks = [
    ['v4-pure vs v3-pure', 'v4-pure', 'v3-pure'],
    ['v4-100ms vs v3-100ms', f4, f3],
    ['[Buraco Negro] v4 vs v3', f4, f3],
    [`v4-${b_mid}ms vs v3-${b_mid}ms`, m4, m3],
    [`v4-${b_deep}ms vs v3-${b_deep}ms`, d4, d3],
  ];

  const report = [
    `# Benchmark AlphaStar v4 vs v3 (${all_matches.length} partidas | ${elapsed_s}s | ${opts.workers}w x ${opts.threads}t)`,
    '',
    '## Confrontos Diretos (v4 vs v3)',
    '',
    '| Bloco | Placar v4 (V-E-D) | Winrate | ΔElo direto | Rounds med. |',
    '| :--- | :---: | ---: | ---: | ---: |',
  ];
  for (const [bname, a, b] of direct_blocks) {
    const sub = all_matches.filter((m) => m.block === bname);
    if (!sub.length) continue;
    const s = summarize_pair(a, b, sub);
    report.push(`| ${bname} | **${s.w}-${s.d}-${s.l}** | **${(s.wr * 100).toFixed(1)}%** | ${s.delta} | ${s.avg_r} |`);
  }
  report.push('', format_ranking('Ranking Unificado Convergido (Bradley-Terry MLE, ancora legacy-dificil = 1000)', roster, all_matches));
  const md = report.join('\n');
  console.log('\n' + md + '\n');

  if (opts.save) {
    fs.mkdirSync(path.dirname(opts.save), { recursive: true });
    fs.writeFileSync(opts.save, md, 'utf8');
    const json_path = opts.save.replace(/\.md$/i, '.matches.json');
    fs.writeFileSync(json_path, JSON.stringify(all_matches, null, 2), 'utf8');
    console.log(`Salvo em ${opts.save} e ${json_path}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
