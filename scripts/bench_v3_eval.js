'use strict';

/**
 * Avaliação completa em escada conectada (~18 min em 16 núcleos) para medir
 * o ganho real do AlphaStar v3 sobre o v2 sem efeito teto e sem ilhas desconectadas:
 *
 *   legacy-dificil <-> hardcore <-> nnue-v4 <-> pure (v2/v3) <-> h2 100ms (v2/v3)
 *       <-> deep 2s (v2/v3) <-> deep 10s H=3 (v2/v3)
 *   + Bloco isolado de Cenário 2 (Buraco Negro) para o 12º token.
 *
 * Uso:
 *   node scripts/bench_v3_eval.js
 *   node scripts/bench_v3_eval.js --v3 models/alphastar_v3.json --v2 models/alphastar_v1.json
 *   node scripts/bench_v3_eval.js --no-10s
 *   node scripts/bench_v3_eval.js --quick
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario } = require('../engine/js/index.js');
const { create_agent } = require('../agents/registry.js');
const { compute_ratings } = require('../arena/rating.js');

const ROOT_DIR = path.join(__dirname, '..');
const DEFAULT_V3_PATH = path.join(ROOT_DIR, 'models', 'alphastar_v3.json');
const DEFAULT_V2_PATH = path.join(ROOT_DIR, 'models', 'alphastar_v1.json');

function parse_args(argv) {
  const opts = {
    v3_path: DEFAULT_V3_PATH,
    v2_path: DEFAULT_V2_PATH,
    quick: false,
    no_10s: false,
    threads: 4,
    workers: null,
    max_rounds: 32,
    save: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--v3' && argv[i + 1]) opts.v3_path = path.resolve(argv[++i]);
    else if (a === '--v2' && argv[i + 1]) opts.v2_path = path.resolve(argv[++i]);
    else if (a === '--quick') opts.quick = true;
    else if (a === '--no-10s') opts.no_10s = true;
    else if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 4);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (a === '--save' && argv[i + 1]) opts.save = path.resolve(argv[++i]);
  }
  const cpus = Math.max(1, os.cpus().length);
  if (!opts.workers) {
    opts.workers = Math.max(1, Math.floor(cpus / opts.threads));
  }
  return opts;
}

function build_roster(opts) {
  const t = opts.threads;
  const b_fast = opts.quick ? 40 : 100;
  const b_mid = opts.quick ? 250 : 2000;
  const b_deep = opts.quick ? 800 : 10000;

  const list = [
    { id: 'legacy-dificil', agent: 'legacy-dificil', budget: b_fast, threads: 1, model_path: null },
    { id: 'hardcore', agent: 'hardcore', budget: b_fast, threads: 1, model_path: null },
    { id: 'nnue-v4-native', agent: 'nnue-v4-native', budget: b_fast, threads: t, model_path: null },
    { id: 'as-v2-pure', agent: 'alphastar-pure', budget: b_fast, threads: 1, model_path: opts.v2_path },
    { id: 'as-v3-pure', agent: 'alphastar-pure', budget: b_fast, threads: 1, model_path: opts.v3_path },
    { id: `as-v2-h2-${b_fast}ms`, agent: 'alphastar-h2', budget: b_fast, threads: t, model_path: opts.v2_path },
    { id: `as-v3-h2-${b_fast}ms`, agent: 'alphastar-h2', budget: b_fast, threads: t, model_path: opts.v3_path },
    { id: `as-v2-deep-${b_mid}ms`, agent: 'alphastar-deep', budget: b_mid, threads: t, model_path: opts.v2_path },
    { id: `as-v3-deep-${b_mid}ms`, agent: 'alphastar-deep', budget: b_mid, threads: t, model_path: opts.v3_path },
  ];
  if (!opts.no_10s) {
    list.push(
      { id: `as-v2-deep-${b_deep}ms`, agent: 'alphastar-deep', budget: b_deep, threads: t, model_path: opts.v2_path },
      { id: `as-v3-deep-${b_deep}ms`, agent: 'alphastar-deep', budget: b_deep, threads: t, model_path: opts.v3_path }
    );
  }
  return { list, b_fast, b_mid, b_deep };
}

function elo_diff_str(wr) {
  if (wr >= 0.999) return '> +600';
  if (wr <= 0.001) return '< -600';
  const d = -400 * Math.log10(1 / wr - 1);
  return `${d >= 0 ? '+' : ''}${Math.round(d)}`;
}

function summarize_block(label, a_id, b_id, matches) {
  let w = 0;
  let d = 0;
  let l = 0;
  let rounds = 0;
  let a_ms = 0;
  let a_turns = 0;
  let b_ms = 0;
  let b_turns = 0;

  for (const m of matches) {
    rounds += m.rounds;
    if (m.p1 === a_id) {
      if (m.winner === 'team1') w += 1;
      else if (m.winner === 'team2') l += 1;
      else d += 1;
      a_ms += m.p1_ms_sum;
      a_turns += m.p1_turns;
      b_ms += m.p2_ms_sum;
      b_turns += m.p2_turns;
    } else {
      if (m.winner === 'team2') w += 1;
      else if (m.winner === 'team1') l += 1;
      else d += 1;
      a_ms += m.p2_ms_sum;
      a_turns += m.p2_turns;
      b_ms += m.p1_ms_sum;
      b_turns += m.p1_turns;
    }
  }
  const n = matches.length;
  const wr = n > 0 ? (w + 0.5 * d) / n : 0.5;
  return {
    label,
    a_id,
    b_id,
    n,
    w,
    d,
    l,
    wr,
    delta_elo: elo_diff_str(wr),
    avg_rounds: n > 0 ? (rounds / n).toFixed(1) : '0.0',
    a_ms: a_turns > 0 ? (a_ms / a_turns).toFixed(1) : '0.0',
    b_ms: b_turns > 0 ? (b_ms / b_turns).toFixed(1) : '0.0',
  };
}

if (!isMainThread) {
  const { jobs, roster_by_id, max_rounds } = workerData;
  const cache = new Map();
  const get_agent = (id) => {
    if (!cache.has(id)) {
      const cfg = roster_by_id[id];
      const agent_opts = { threads: cfg.threads };
      if (cfg.model_path) agent_opts.model_path = cfg.model_path;
      cache.set(id, create_agent(cfg.agent, agent_opts));
    }
    return cache.get(id);
  };

  const results = [];
  for (const job of jobs) {
    const a1 = get_agent(job.p1);
    const a2 = get_agent(job.p2);
    const b1 = roster_by_id[job.p1].budget;
    const b2 = roster_by_id[job.p2].budget;
    const rng = mulberry32(job.seed);

    const eng = new BattleEngine();
    const c1 = a1.choose_loadout({ equipe: 1, seed: job.seed * 3 + 1, rng });
    const c2 = a2.choose_loadout({ equipe: 2, seed: job.seed * 3 + 2, rng });
    if (job.forced_scenario !== null && job.forced_scenario !== undefined) {
      const scen = generate_scenario(job.forced_scenario, mulberry32(job.seed * 17 + 5));
      c1.scenario = scen;
      c2.scenario = scen;
    }
    eng.set_choices(1, c1);
    eng.set_choices(2, c2);

    let p1_ms = 0;
    let p2_ms = 0;
    let turns = 0;
    for (let t = 0; t < max_rounds && !eng.outcome; t += 1) {
      const t0 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: b1, seed: job.seed * 97 + t * 2 + 1, rng });
      p1_ms += performance.now() - t0;

      const t1 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: b2, seed: job.seed * 97 + t * 2 + 2, rng });
      p2_ms += performance.now() - t1;

      eng.resolve_turn(m1, m2);
      turns += 1;
    }

    const winner = eng.outcome === 'team1' ? 'team1' : eng.outcome === 'team2' ? 'team2' : 'draw';
    const res = {
      block: job.block,
      ladder: job.ladder,
      p1: job.p1,
      p2: job.p2,
      winner,
      rounds: turns,
      p1_ms_sum: p1_ms,
      p1_turns: turns,
      p2_ms_sum: p2_ms,
      p2_turns: turns,
    };
    results.push(res);
    parentPort.postMessage({ type: 'progress', result: res });
  }
  parentPort.postMessage({ type: 'done', results });
} else {
  const opts = parse_args(process.argv.slice(2));

  if (!fs.existsSync(opts.v3_path)) {
    console.error(`Modelo v3 nao encontrado em: ${opts.v3_path}`);
    console.error('Exporte primeiro o checkpoint treinado na GPU:');
    console.error('  PYTHONPATH=. .venv/bin/python agents/rl/export_alphastar.py <caminho/alphastar_v3.pt> --out-prefix models/alphastar_v3');
    process.exit(1);
  }
  if (!fs.existsSync(opts.v2_path)) {
    console.error(`Modelo v2 de referencia nao encontrado em: ${opts.v2_path}`);
    process.exit(1);
  }

  const { list: roster, b_fast, b_mid, b_deep } = build_roster(opts);
  const roster_by_id = Object.fromEntries(roster.map((r) => [r.id, r]));

  const id_h2_v2 = `as-v2-h2-${b_fast}ms`;
  const id_h2_v3 = `as-v3-h2-${b_fast}ms`;
  const id_d2_v2 = `as-v2-deep-${b_mid}ms`;
  const id_d2_v3 = `as-v3-deep-${b_mid}ms`;
  const id_d10_v2 = `as-v2-deep-${b_deep}ms`;
  const id_d10_v3 = `as-v3-deep-${b_deep}ms`;

  const jobs = [];
  let seed = 70000;
  const add_pairs = (block, a, b, pairs, { ladder = true, forced_scenario = null } = {}) => {
    for (let p = 0; p < pairs; p += 1) {
      jobs.push({ block, ladder, forced_scenario, p1: a, p2: b, seed });
      jobs.push({ block, ladder, forced_scenario, p1: b, p2: a, seed });
      seed += 1;
    }
  };

  // 1) Rede neural pura: v3 vs v2
  add_pairs('pure_v3_vs_v2', 'as-v3-pure', 'as-v2-pure', opts.quick ? 8 : 100);

  // 2) Busca rapida (100ms): v3 vs v2
  add_pairs('h2_v3_vs_v2', id_h2_v3, id_h2_v2, opts.quick ? 4 : 20);

  // 3) Cenario 2 isolado (Buraco Negro, 100ms) — fora da tabela geral de Elo para nao distorcer Cenario 0/1
  add_pairs('black_hole_v3_vs_v2', id_h2_v3, id_h2_v2, opts.quick ? 4 : 15, {
    ladder: false,
    forced_scenario: 2,
  });

  // 4) Calibracao rapida ancorada em legacy-dificil = 1000 (grafo conectado da base ate 100ms)
  const cal_p = opts.quick ? 2 : 5;
  add_pairs('cal', 'hardcore', 'legacy-dificil', cal_p);
  add_pairs('cal', 'as-v2-pure', 'legacy-dificil', cal_p);
  add_pairs('cal', 'as-v2-pure', 'hardcore', cal_p);
  add_pairs('cal', 'as-v3-pure', 'hardcore', cal_p);
  add_pairs('cal', 'nnue-v4-native', 'hardcore', cal_p);
  add_pairs('cal', 'nnue-v4-native', 'as-v2-pure', cal_p);
  add_pairs('cal', 'nnue-v4-native', 'as-v3-pure', cal_p);
  add_pairs('cal', id_h2_v2, 'nnue-v4-native', cal_p);
  add_pairs('cal', id_h2_v3, 'nnue-v4-native', cal_p);
  add_pairs('cal', id_h2_v2, 'as-v2-pure', opts.quick ? 2 : 4);
  add_pairs('cal', id_h2_v3, 'as-v3-pure', opts.quick ? 2 : 4);

  // 5) Ponte 100ms <-> 2s + Confronto direto 2s (v3 vs v2)
  add_pairs('bridge_2s_h2', id_d2_v2, id_h2_v2, opts.quick ? 2 : 4);
  add_pairs('bridge_2s_h2', id_d2_v2, id_h2_v3, opts.quick ? 2 : 6);
  add_pairs('deep2s_v3_vs_v2', id_d2_v3, id_d2_v2, opts.quick ? 2 : 10);

  // 6) Ponte 2s <-> 10s (H=3) + Confronto direto 10s (v3 vs v2)
  if (!opts.no_10s) {
    add_pairs('bridge_10s_2s', id_d10_v2, id_d2_v2, opts.quick ? 1 : 3);
    add_pairs('bridge_10s_2s', id_d10_v2, id_d2_v3, opts.quick ? 1 : 3);
    add_pairs('deep10s_v3_vs_v2', id_d10_v3, id_d10_v2, opts.quick ? 1 : 4);
  }

  // Ordena jobs mais pesados primeiro e distribui em round-robin nos workers para balanceamento
  const job_weight = (j) => roster_by_id[j.p1].budget + roster_by_id[j.p2].budget;
  jobs.sort((a, b) => job_weight(b) - job_weight(a));

  const buckets = Array.from({ length: opts.workers }, () => []);
  jobs.forEach((job, idx) => buckets[idx % opts.workers].push(job));

  console.log(
    `=== Avaliacao AlphaStar v3 (${jobs.length} partidas | ${opts.workers} workers x ${opts.threads} threads${opts.quick ? ' | QUICK' : ''}) ===`
  );
  console.log(`  v3: ${path.relative(ROOT_DIR, opts.v3_path)}`);
  console.log(`  v2: ${path.relative(ROOT_DIR, opts.v2_path)}`);

  const t0 = performance.now();
  let completed = 0;
  const step_print = Math.max(1, Math.floor(jobs.length / 10));

  Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          if (chunk.length === 0) return resolve([]);
          const w = new Worker(__filename, {
            workerData: { jobs: chunk, roster_by_id, max_rounds: opts.max_rounds },
          });
          w.on('message', (msg) => {
            if (msg.type === 'progress') {
              completed += 1;
              if (completed % step_print === 0 || completed === jobs.length) {
                const sec = ((performance.now() - t0) / 1000).toFixed(0);
                console.log(`  [${completed}/${jobs.length} | ${sec}s] ${msg.result.block}: ${msg.result.p1} vs ${msg.result.p2} -> ${msg.result.winner}`);
              }
            } else if (msg.type === 'done') {
              resolve(msg.results);
            }
          });
          w.on('error', reject);
        })
    )
  ).then((batches) => {
    const all_matches = batches.flat();
    const elapsed_sec = ((performance.now() - t0) / 1000).toFixed(1);
    const ladder_matches = all_matches.filter((m) => m.ladder);
    const ratings = compute_ratings(
      roster.map((r) => r.id),
      ladder_matches,
      { anchor_name: 'legacy-dificil', anchor_rating: 1000 }
    );

    const blocks = [
      summarize_block('1. Rede Pura (0.5ms)', 'as-v3-pure', 'as-v2-pure', all_matches.filter((m) => m.block === 'pure_v3_vs_v2')),
      summarize_block(`2. Busca Rapida (${b_fast}ms)`, id_h2_v3, id_h2_v2, all_matches.filter((m) => m.block === 'h2_v3_vs_v2')),
      summarize_block(`3. Buraco Negro / Cen.2 (${b_fast}ms)`, id_h2_v3, id_h2_v2, all_matches.filter((m) => m.block === 'black_hole_v3_vs_v2')),
      summarize_block(`4. Deep Think (${b_mid}ms)`, id_d2_v3, id_d2_v2, all_matches.filter((m) => m.block === 'deep2s_v3_vs_v2')),
    ];
    if (!opts.no_10s) {
      blocks.push(
        summarize_block(`5. Deep H=3 (${b_deep}ms)`, id_d10_v3, id_d10_v2, all_matches.filter((m) => m.block === 'deep10s_v3_vs_v2'))
      );
    }

    const lines = [];
    lines.push(`# Relatorio de Avaliacao AlphaStar v3 (${all_matches.length} partidas | ${elapsed_sec}s)`);
    lines.push('');
    lines.push('## Confrontos Diretos (v3 vs v2)');
    lines.push('');
    lines.push('| Bloco | Placar v3 (V-E-D) | Winrate | ΔElo direto | Rounds med. | ms/turno (v3 vs v2) |');
    lines.push('| :--- | :---: | ---: | ---: | ---: | :---: |');
    for (const b of blocks) {
      lines.push(
        `| ${b.label} | **${b.w}-${b.d}-${b.l}** | **${(b.wr * 100).toFixed(1)}%** | ${b.delta_elo} | ${b.avg_rounds} | ${b.a_ms} vs ${b.b_ms} |`
      );
    }

    lines.push('');
    lines.push('## Ranking Unificado em Escada Conectada (ancora: legacy-dificil = 1000 Elo)');
    lines.push('');
    lines.push('| # | Agente | Elo | Glicko-2 (±2RD) | V-E-D | Winrate | Rounds med. | ms/turno |');
    lines.push('| :-: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |');
    ratings.leaderboard.forEach((row, idx) => {
      lines.push(
        `| ${idx + 1} | ${row.name} | **${row.elo}** | ${row.glicko_rating} ± ${2 * row.glicko_rd} | ${row.wins}-${row.draws}-${row.losses} | ${(row.winrate * 100).toFixed(1)}% | ${row.avg_rounds.toFixed(2)} | ${row.avg_ms_per_turn.toFixed(1)} ms |`
      );
    });

    const report = lines.join('\n');
    console.log('\n' + report);

    if (opts.save) {
      fs.mkdirSync(path.dirname(opts.save), { recursive: true });
      fs.writeFileSync(opts.save, report + '\n', 'utf8');
      console.log(`\nRelatorio salvo em: ${opts.save}`);
    }
  });
}
