'use strict';

/**
 * Benchmark completo em escada conectada (Bradley-Terry MLE + Glicko-2 ±2RD,
 * ancora legacy-dificil = 1000) comparando ThorNet-v7 (BC, pure, 100ms, 500ms)
 * contra toda a linhagem historica (legacy-dificil, hardcore, nnue-v6, v3-pure,
 * v5-pure, v6-pure, v5-100ms, v5-500ms).
 *
 * Uso:
 *   node scripts/bench_v7_ladder.js --workers 4 --threads 1 --save results/bench_v7_ladder.md
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');
const { compute_ratings } = require('../../arena/rating.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const V3_PATH = path.join(ROOT_DIR, 'models', 'alphastar_v3.json');
const V5_PATH = path.join(ROOT_DIR, 'models', 'alphastar_v5.json');
const V6_PATH = path.join(ROOT_DIR, 'models', 'alphazero_v6.json');
const V7_PATH = path.join(ROOT_DIR, 'models', 'thornet_v7.json');
const V7_BC_PATH = path.join(ROOT_DIR, 'models', 'thornet_v7_bc.json');

const ROSTER = [
  { id: 'v5-500ms', agent: 'alphastar-h2', budget: 500, extra_opts: { model_path: V5_PATH } },
  { id: 'v7-500ms', agent: 'thornet-v7-h2', budget: 500, extra_opts: { model_path: V7_PATH } },
  { id: 'v5-100ms', agent: 'alphastar-h2', budget: 100, extra_opts: { model_path: V5_PATH } },
  { id: 'v7-100ms', agent: 'thornet-v7-h2', budget: 100, extra_opts: { model_path: V7_PATH } },
  { id: 'v7-pure', agent: 'thornet-v7-pure', budget: 50, fixed_threads: 1, extra_opts: { model_path: V7_PATH } },
  { id: 'v6-pure', agent: 'alphazero-v6-pure', budget: 50, fixed_threads: 1, extra_opts: { model_path: V6_PATH } },
  { id: 'v5-pure', agent: 'alphastar-pure', budget: 50, fixed_threads: 1, extra_opts: { model_path: V5_PATH } },
  { id: 'v7-bc-pure', agent: 'thornet-v7-bc-pure', budget: 50, fixed_threads: 1, extra_opts: { model_path: V7_BC_PATH } },
  { id: 'v3-pure', agent: 'alphastar-pure', budget: 50, fixed_threads: 1, extra_opts: { model_path: V3_PATH } },
  { id: 'nnue-v6-100ms', agent: 'nnue-v6-native', budget: 100 },
  { id: 'hardcore', agent: 'hardcore', budget: 50, fixed_threads: 1 },
  { id: 'legacy-dificil', agent: 'legacy-dificil', budget: 50, fixed_threads: 1 },
];
const BY_ID = Object.fromEntries(ROSTER.map((r) => [r.id, r]));

function parse_args(argv) {
  const opts = {
    threads: 1,
    workers: Math.min(4, os.cpus().length),
    max_rounds: 32,
    save: path.join(ROOT_DIR, 'results', 'bench_v7_ladder.md'),
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (a === '--save' && argv[i + 1]) opts.save = path.resolve(argv[++i]);
  }
  return opts;
}

function elo_d(wr) {
  if (wr >= 0.999) return '>+600';
  if (wr <= 0.001) return '<-600';
  const d = Math.round(-400 * Math.log10(1 / wr - 1));
  return `${d >= 0 ? '+' : ''}${d}`;
}

function summarize_pair(a_id, b_id, matches) {
  let w = 0, d = 0, l = 0, rounds = 0;
  const byCen = [{ w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }];
  for (const m of matches) {
    rounds += m.rounds;
    let res = 0;
    if (m.p1 === a_id) {
      if (m.winner === 'team1') res = 1;
      else if (m.winner === 'team2') res = -1;
    } else {
      if (m.winner === 'team2') res = 1;
      else if (m.winner === 'team1') res = -1;
    }
    if (res > 0) { w += 1; byCen[m.cenario].w += 1; }
    else if (res < 0) { l += 1; byCen[m.cenario].l += 1; }
    else { d += 1; byCen[m.cenario].d += 1; }
  }
  const n = matches.length;
  const wr = n > 0 ? (w + 0.5 * d) / n : 0.5;
  const cenStr = byCen.map((c, idx) => {
    const cn = c.w + c.d + c.l;
    return `C${idx}:${cn > 0 ? Math.round(((c.w + 0.5 * c.d) / cn) * 100) : 0}%`;
  }).join(' ');
  return { w, d, l, n, wr, delta: elo_d(wr), avg_r: n > 0 ? (rounds / n).toFixed(1) : '0.0', cenStr };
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
  return { text: lines.join('\n'), leaderboard: res.leaderboard };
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
    const rng = mulberry32(job.seed);
    const scenario = generate_scenario(job.cenario, rng);
    const l1 = a1.choose_loadout({ equipe: 1, seed: job.seed * 13 + 1, rng });
    const l2 = a2.choose_loadout({ equipe: 2, seed: job.seed * 13 + 2, rng });
    const eng = new BattleEngine({
      team1_choices: { ...l1, equipe: 1, scenario },
      team2_choices: { ...l2, equipe: 2, scenario },
      version: 'v2',
    });
    let t1_ms = 0, t2_ms = 0, turns = 0;
    for (let r = 1; r <= max_rounds && !eng.outcome; r += 1) {
      const s1 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: BY_ID[job.p1].budget, seed: job.seed * 97 + r * 2 + 1 });
      t1_ms += performance.now() - s1;
      const s2 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: BY_ID[job.p2].budget, seed: job.seed * 97 + r * 2 + 2 });
      t2_ms += performance.now() - s2;
      eng.resolve_turn(m1, m2);
      turns += 1;
    }
    let winner = 'draw';
    if (eng.outcome === 'team1' || eng.outcome === 'team1_win') winner = 'team1';
    else if (eng.outcome === 'team2' || eng.outcome === 'team2_win') winner = 'team2';
    out.push({
      tag: job.tag,
      p1: job.p1,
      p2: job.p2,
      winner,
      rounds: turns,
      cenario: job.cenario,
      p1_ms: turns > 0 ? t1_ms / turns : 0,
      p2_ms: turns > 0 ? t2_ms / turns : 0,
    });
  }
  parentPort.postMessage(out);
} else {
  function make_pair_jobs(tag, a_id, b_id, pairs, base_seed) {
    const jobs = [];
    for (let i = 0; i < pairs; i += 1) {
      const cenario = i % 3;
      const seed = base_seed + i * 19;
      jobs.push({ tag, p1: a_id, p2: b_id, cenario, seed });
      jobs.push({ tag, p1: b_id, p2: a_id, cenario, seed });
    }
    return jobs;
  }

  async function run_stage(name, specs, opts) {
    const jobs = [];
    let seed_cursor = 100000 + name.length * 1009;
    for (const [tag, a, b, pairs] of specs) {
      jobs.push(...make_pair_jobs(tag, a, b, pairs, seed_cursor));
      seed_cursor += pairs * 100;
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
              workerData: { jobs: chunk, threads: opts.threads, max_rounds: opts.max_rounds },
            });
            w.on('message', resolve);
            w.on('error', reject);
          })
      )
    );
    const results = parts.flat();
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(`\n=== ${name} (${results.length} games in ${dt}s) ===`);
    const summaryRows = [];
    for (const [tag, a, b] of specs) {
      const sub = results.filter((m) => m.tag === tag);
      const s = summarize_pair(a, b, sub);
      console.log(
        `  ${tag.padEnd(32)} | ${s.w}W-${s.d}D-${s.l}L (${(s.wr * 100).toFixed(1)}%) | ΔElo ${s.delta.padStart(5)} | ${s.cenStr} | r=${s.avg_r}`
      );
      summaryRows.push({ tag, ...s });
    }
    return { results, summaryRows };
  }

  (async () => {
    const opts = parse_args(process.argv.slice(2));
    const t_all = performance.now();
    console.log(`[bench_v7_ladder] workers=${opts.workers} threads=${opts.threads} save=${opts.save}`);

    const stage1 = await run_stage(
      'Etapa 1/2 — Escada Base + Redes Puras (v3 / v5 / v6 / v7-bc / v7)',
      [
        ['hardcore vs legacy-dificil', 'hardcore', 'legacy-dificil', 18],
        ['nnue-v6-100ms vs hardcore', 'nnue-v6-100ms', 'hardcore', 18],
        ['v3-pure vs hardcore', 'v3-pure', 'hardcore', 18],
        ['v3-pure vs nnue-v6-100ms', 'v3-pure', 'nnue-v6-100ms', 18],
        ['v5-pure vs v3-pure', 'v5-pure', 'v3-pure', 24],
        ['v5-pure vs nnue-v6-100ms', 'v5-pure', 'nnue-v6-100ms', 18],
        ['v6-pure vs v5-pure', 'v6-pure', 'v5-pure', 24],
        ['v7-bc-pure vs hardcore', 'v7-bc-pure', 'hardcore', 18],
        ['v7-bc-pure vs v3-pure', 'v7-bc-pure', 'v3-pure', 18],
        ['v7-bc-pure vs v5-pure', 'v7-bc-pure', 'v5-pure', 24],
        ['v7-pure vs v7-bc-pure', 'v7-pure', 'v7-bc-pure', 24],
        ['v7-pure vs v5-pure', 'v7-pure', 'v5-pure', 48],
        ['v7-pure vs v6-pure', 'v7-pure', 'v6-pure', 30],
      ],
      opts
    );

    const stage2 = await run_stage(
      'Etapa 2/2 — Ponte Busca 100ms e 500ms (v5 vs v7)',
      [
        ['v5-100ms vs v5-pure', 'v5-100ms', 'v5-pure', 24],
        ['v7-100ms vs v7-pure', 'v7-100ms', 'v7-pure', 24],
        ['v7-pure vs v5-100ms', 'v7-pure', 'v5-100ms', 24],
        ['v7-100ms vs v5-100ms', 'v7-100ms', 'v5-100ms', 30],
        ['v5-500ms vs v5-100ms', 'v5-500ms', 'v5-100ms', 18],
        ['v7-500ms vs v7-100ms', 'v7-500ms', 'v7-100ms', 18],
        ['v7-500ms vs v5-500ms', 'v7-500ms', 'v5-500ms', 24],
      ],
      opts
    );

    const all_matches = [...stage1.results, ...stage2.results];
    const all_rows = [...stage1.summaryRows, ...stage2.summaryRows];
    const total_s = ((performance.now() - t_all) / 1000).toFixed(1);
    const ranking = format_ranking(
      'Ranking Unificado Convergido (Bradley-Terry MLE, ancora legacy-dificil = 1000)',
      all_matches
    );
    console.log('\n' + ranking.text);

    const md = [
      `# Benchmark Completo ThorNet-v7 — Escada Unificada (${all_matches.length} partidas | ${total_s}s | ${opts.workers}w x ${opts.threads}t)`,
      '',
      '## Confrontos Diretos',
      '',
      '| Confronto | Placar (V-E-D) | Winrate | ΔElo direto | Por cenario | Rounds med. |',
      '| :--- | :---: | ---: | ---: | :--- | ---: |',
      ...all_rows.map(
        (r) => `| ${r.tag} (${r.n}g) | **${r.w}-${r.d}-${r.l}** | **${(r.wr * 100).toFixed(1)}%** | ${r.delta} | ${r.cenStr} | ${r.avg_r} |`
      ),
      '',
      ranking.text,
      '',
    ].join('\n');

    fs.mkdirSync(path.dirname(opts.save), { recursive: true });
    fs.writeFileSync(opts.save, md, 'utf8');
    fs.writeFileSync(opts.save.replace(/\.md$/, '.matches.json'), JSON.stringify(all_matches, null, 2), 'utf8');
    console.log(`\n[SAVED] ${opts.save}`);
  })();
}
