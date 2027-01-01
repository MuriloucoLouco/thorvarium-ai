'use strict';

/**
 * Avaliação completa em escada conectada (~18 min em 16 núcleos) para medir
 * o ganho real do AlphaStar v3 sobre o v2 sem efeito teto e sem ilhas desconectadas:
 *
 *   legacy-dificil <-> hardcore <-> nnue-v4 <-> pure (v2/v3) <-> h2 100ms (v2/v3)
 *       <-> deep 2s (v2/v3) <-> deep 10s H=3 (v2/v3)
 *   + Bloco isolado de Cenário 2 (Buraco Negro) para o 12º token.
 *
 * Executa em 3 etapas com progresso em tempo real (placar parcial, ETA e
 * ranking parcial de Elo/Glicko-2 ao fim de cada etapa):
 *   Etapa 1: Rede Pura + Busca Rápida (100ms) + Buraco Negro + Calibração (~2-3 min)
 *   Etapa 2: Ponte 100ms<->2s + Deep Think 2s (~7 min)
 *   Etapa 3: Ponte 2s<->10s + Deep H=3 10s (~8 min)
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
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');
const { compute_ratings } = require('../../arena/rating.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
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

function fmt_dur(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return m > 0 ? `${m}m${String(r).padStart(2, '0')}s` : `${r}s`;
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

function format_ranking_table(title, roster, matches) {
  const active_ids = new Set();
  for (const m of matches) {
    active_ids.add(m.p1);
    active_ids.add(m.p2);
  }
  const agent_ids = roster.map((r) => r.id).filter((id) => active_ids.has(id));
  const ratings = compute_ratings(agent_ids, matches, {
    anchor_name: 'legacy-dificil',
    anchor_rating: 1000,
  });

  const lines = [];
  lines.push(`## ${title}`);
  lines.push('');
  lines.push('| # | Agente | Elo | Glicko-2 (±2RD) | V-E-D | Winrate | Rounds med. | ms/turno |');
  lines.push('| :-: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |');
  ratings.leaderboard.forEach((row, idx) => {
    lines.push(
      `| ${idx + 1} | ${row.name} | **${row.elo}** | ${row.glicko_rating} ± ${2 * row.glicko_rd} | ${row.wins}-${row.draws}-${row.losses} | ${(row.winrate * 100).toFixed(1)}% | ${row.avg_rounds.toFixed(2)} | ${row.avg_ms_per_turn.toFixed(1)} ms |`
    );
  });
  return lines.join('\n');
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

  const block_meta = {
    pure_v3_vs_v2: { label: '1. Rede Pura (0.5ms)', a: 'as-v3-pure', b: 'as-v2-pure', verbose: false },
    h2_v3_vs_v2: { label: `2. Busca Rapida (${b_fast}ms)`, a: id_h2_v3, b: id_h2_v2, verbose: true },
    black_hole_v3_vs_v2: { label: `3. Buraco Negro / Cen.2 (${b_fast}ms)`, a: id_h2_v3, b: id_h2_v2, verbose: true },
    deep2s_v3_vs_v2: { label: `4. Deep Think (${b_mid}ms)`, a: id_d2_v3, b: id_d2_v2, verbose: true },
    deep10s_v3_vs_v2: { label: `5. Deep H=3 (${b_deep}ms)`, a: id_d10_v3, b: id_d10_v2, verbose: true },
  };

  let seed = 70000;
  const make_pairs = (block, a, b, pairs, { ladder = true, forced_scenario = null } = {}) => {
    const out = [];
    for (let p = 0; p < pairs; p += 1) {
      out.push({ block, ladder, forced_scenario, p1: a, p2: b, seed });
      out.push({ block, ladder, forced_scenario, p1: b, p2: a, seed });
      seed += 1;
    }
    return out;
  };

  // Etapa 1: blocos rapidos + calibracao (sai resultado em segundos/minutos)
  const cal_p = opts.quick ? 2 : 5;
  const stage1_jobs = [
    ...make_pairs('pure_v3_vs_v2', 'as-v3-pure', 'as-v2-pure', opts.quick ? 8 : 100),
    ...make_pairs('h2_v3_vs_v2', id_h2_v3, id_h2_v2, opts.quick ? 4 : 20),
    ...make_pairs('black_hole_v3_vs_v2', id_h2_v3, id_h2_v2, opts.quick ? 4 : 15, {
      ladder: false,
      forced_scenario: 2,
    }),
    ...make_pairs('cal', 'hardcore', 'legacy-dificil', cal_p),
    ...make_pairs('cal', 'as-v2-pure', 'legacy-dificil', cal_p),
    ...make_pairs('cal', 'as-v2-pure', 'hardcore', cal_p),
    ...make_pairs('cal', 'as-v3-pure', 'hardcore', cal_p),
    ...make_pairs('cal', 'nnue-v4-native', 'hardcore', cal_p),
    ...make_pairs('cal', 'nnue-v4-native', 'as-v2-pure', cal_p),
    ...make_pairs('cal', 'nnue-v4-native', 'as-v3-pure', cal_p),
    ...make_pairs('cal', id_h2_v2, 'nnue-v4-native', cal_p),
    ...make_pairs('cal', id_h2_v3, 'nnue-v4-native', cal_p),
    ...make_pairs('cal', id_h2_v2, 'as-v2-pure', opts.quick ? 2 : 4),
    ...make_pairs('cal', id_h2_v3, 'as-v3-pure', opts.quick ? 2 : 4),
  ];

  // Etapa 2: Deep Think 2s + ponte 100ms <-> 2s
  const stage2_jobs = [
    ...make_pairs('deep2s_v3_vs_v2', id_d2_v3, id_d2_v2, opts.quick ? 2 : 10),
    ...make_pairs('bridge_2s_h2', id_d2_v2, id_h2_v3, opts.quick ? 2 : 6),
    ...make_pairs('bridge_2s_h2', id_d2_v2, id_h2_v2, opts.quick ? 2 : 4),
  ];

  // Etapa 3: Deep H=3 10s + ponte 2s <-> 10s
  const stage3_jobs = opts.no_10s
    ? []
    : [
        ...make_pairs('deep10s_v3_vs_v2', id_d10_v3, id_d10_v2, opts.quick ? 1 : 4),
        ...make_pairs('bridge_10s_2s', id_d10_v2, id_d2_v3, opts.quick ? 1 : 3),
        ...make_pairs('bridge_10s_2s', id_d10_v2, id_d2_v2, opts.quick ? 1 : 3),
      ];

  const stages = [
    { name: `Etapa 1/3 — Rapidas (${b_fast}ms) + Buraco Negro + Calibracao`, jobs: stage1_jobs },
    { name: `Etapa 2/${opts.no_10s ? 2 : 3} — Deep Think (${b_mid}ms) + Ponte`, jobs: stage2_jobs },
  ];
  if (stage3_jobs.length > 0) {
    stages.push({ name: `Etapa 3/3 — Deep H=3 (${b_deep}ms) + Ponte`, jobs: stage3_jobs });
  }

  const total_jobs = stages.reduce((acc, s) => acc + s.jobs.length, 0);
  const block_totals = {};
  for (const s of stages) {
    for (const j of s.jobs) {
      block_totals[j.block] = (block_totals[j.block] || 0) + 1;
    }
  }

  console.log(
    `=== Avaliacao AlphaStar v3 (${total_jobs} partidas | ${opts.workers} workers x ${opts.threads} threads${opts.quick ? ' | QUICK' : ''}) ===`
  );
  console.log(`  v3: ${path.relative(ROOT_DIR, opts.v3_path)}`);
  console.log(`  v2: ${path.relative(ROOT_DIR, opts.v2_path)}`);

  const t_global = performance.now();
  const all_matches = [];
  const block_matches = {};

  function run_stage(stage) {
    return new Promise((resolve, reject) => {
      const t_stage = performance.now();
      const buckets = Array.from({ length: opts.workers }, () => []);
      stage.jobs.forEach((job, idx) => buckets[idx % opts.workers].push(job));

      console.log(`\n--- ${stage.name} (${stage.jobs.length} partidas) ---`);

      let stage_done = 0;
      let last_fast_log_ms = 0;

      Promise.all(
        buckets.map(
          (chunk) =>
            new Promise((res_w, rej_w) => {
              if (chunk.length === 0) return res_w([]);
              const w = new Worker(__filename, {
                workerData: { jobs: chunk, roster_by_id, max_rounds: opts.max_rounds },
              });
              w.on('message', (msg) => {
                if (msg.type === 'progress') {
                  const r = msg.result;
                  stage_done += 1;
                  all_matches.push(r);
                  if (!block_matches[r.block]) block_matches[r.block] = [];
                  block_matches[r.block].push(r);

                  const meta = block_meta[r.block];
                  const b_count = block_matches[r.block].length;
                  const b_total = block_totals[r.block];
                  const elapsed_s = (performance.now() - t_stage) / 1000;
                  const eta_s = stage_done > 0 ? (elapsed_s / stage_done) * (stage.jobs.length - stage_done) : 0;
                  const now = performance.now();

                  // Imprime cada jogo nos blocos pesados/principais, ou a cada ~2.5s nos blocos rapidos
                  const should_log =
                    (meta && meta.verbose) ||
                    r.block === 'bridge_2s_h2' ||
                    r.block === 'bridge_10s_2s' ||
                    b_count === b_total ||
                    now - last_fast_log_ms >= 2500;

                  if (should_log) {
                    last_fast_log_ms = now;
                    const winner_name =
                      r.winner === 'team1' ? r.p1 : r.winner === 'team2' ? r.p2 : 'EMPATE';
                    let partial_txt = '';
                    if (meta) {
                      const s = summarize_block(meta.label, meta.a, meta.b, block_matches[r.block]);
                      partial_txt = ` | parcial v3: ${s.w}V-${s.d}E-${s.l}D (${(s.wr * 100).toFixed(1)}%, ΔElo ${s.delta_elo})`;
                    }
                    console.log(
                      `  [${stage_done}/${stage.jobs.length} | ${fmt_dur(elapsed_s)} | ETA ~${fmt_dur(eta_s)}] ${r.p1} vs ${r.p2} -> ${winner_name} (${r.rounds}r)${partial_txt}`
                    );
                  }

                  // Banner imediato assim que um bloco principal fecha 100%
                  if (meta && b_count === b_total) {
                    const s = summarize_block(meta.label, meta.a, meta.b, block_matches[r.block]);
                    console.log(
                      `  >>> [BLOCO CONCLUIDO] ${s.label}: v3 ${s.w}V-${s.d}E-${s.l}D (${(s.wr * 100).toFixed(1)}% | ΔElo ${s.delta_elo} | ${s.a_ms} vs ${s.b_ms} ms/t)`
                    );
                  }
                } else if (msg.type === 'done') {
                  res_w(msg.results);
                }
              });
              w.on('error', rej_w);
            })
        )
      )
        .then(() => resolve())
        .catch(reject);
    });
  }

  (async () => {
    for (let i = 0; i < stages.length; i += 1) {
      await run_stage(stages[i]);
      const is_last = i === stages.length - 1;
      if (!is_last) {
        const ladder_so_far = all_matches.filter((m) => m.ladder);
        console.log(
          '\n' +
            format_ranking_table(
              `Ranking Parcial apos ${stages[i].name.split('—')[0].trim()} (${all_matches.length}/${total_jobs} partidas | ${fmt_dur((performance.now() - t_global) / 1000)})`,
              roster,
              ladder_so_far
            )
        );
      }
    }

    const elapsed_sec = ((performance.now() - t_global) / 1000).toFixed(1);
    const ladder_matches = all_matches.filter((m) => m.ladder);

    const blocks = [
      summarize_block('1. Rede Pura (0.5ms)', 'as-v3-pure', 'as-v2-pure', block_matches.pure_v3_vs_v2 || []),
      summarize_block(`2. Busca Rapida (${b_fast}ms)`, id_h2_v3, id_h2_v2, block_matches.h2_v3_vs_v2 || []),
      summarize_block(`3. Buraco Negro / Cen.2 (${b_fast}ms)`, id_h2_v3, id_h2_v2, block_matches.black_hole_v3_vs_v2 || []),
      summarize_block(`4. Deep Think (${b_mid}ms)`, id_d2_v3, id_d2_v2, block_matches.deep2s_v3_vs_v2 || []),
    ];
    if (!opts.no_10s) {
      blocks.push(
        summarize_block(`5. Deep H=3 (${b_deep}ms)`, id_d10_v3, id_d10_v2, block_matches.deep10s_v3_vs_v2 || [])
      );
    }

    const lines = [];
    lines.push(`# Relatorio Final — Avaliacao AlphaStar v3 (${all_matches.length} partidas | ${elapsed_sec}s)`);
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
    lines.push(format_ranking_table('Ranking Unificado em Escada Conectada (ancora: legacy-dificil = 1000 Elo)', roster, ladder_matches));

    const report = lines.join('\n');
    console.log('\n' + report);

    if (opts.save) {
      fs.mkdirSync(path.dirname(opts.save), { recursive: true });
      fs.writeFileSync(opts.save, report + '\n', 'utf8');
      const json_path = opts.save.replace(/\.md$/i, '') + '.matches.json';
      fs.writeFileSync(json_path, JSON.stringify({ roster, matches: all_matches }, null, 2), 'utf8');
      console.log(`\nRelatorio salvo em: ${opts.save}`);
      console.log(`Partidas brutas salvas em: ${json_path}`);
    }
  })().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
