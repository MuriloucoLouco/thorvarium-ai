'use strict';

const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');
const { list_available_agents } = require('../agents/registry.js');
const { compute_ratings } = require('./rating.js');

function build_round_robin_jobs(agent_ids, pairs_per_matchup = 4, base_seed = 1000) {
  const jobs = [];
  let seed = base_seed;
  for (let i = 0; i < agent_ids.length; i += 1) {
    for (let j = i + 1; j < agent_ids.length; j += 1) {
      for (let p = 0; p < pairs_per_matchup; p += 1) {
        // Partidas espelhadas: mesmo seed trocando equipe 1 <-> equipe 2
        jobs.push({ p1: agent_ids[i], p2: agent_ids[j], seed });
        jobs.push({ p1: agent_ids[j], p2: agent_ids[i], seed });
        seed += 1;
      }
    }
  }
  return jobs;
}

async function run_parallel_tournament({
  agents = list_available_agents(),
  pairs_per_matchup = 4,
  time_budget_ms = 50,
  max_rounds = 45,
  workers = Math.min(os.cpus().length, 16),
  base_seed = 1000,
} = {}) {
  const jobs = build_round_robin_jobs(agents, pairs_per_matchup, base_seed);
  const num_workers = Math.max(1, Math.min(workers, jobs.length));
  const buckets = Array.from({ length: num_workers }, () => []);
  jobs.forEach((job, idx) => buckets[idx % num_workers].push(job));

  const t0 = performance.now();
  const worker_path = path.join(__dirname, 'worker.js');

  const batches = await Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          const w = new Worker(worker_path, {
            workerData: { jobs: chunk, time_budget_ms, max_rounds },
          });
          w.on('message', (msg) => {
            if (msg && msg.error) reject(new Error(msg.error));
            else resolve(msg);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`Worker saiu com código ${code}`));
          });
        })
    )
  );

  const matches = batches.flat();
  const elapsed_sec = (performance.now() - t0) / 1000;
  const ratings = compute_ratings(agents, matches);

  return {
    elapsed_sec: Number(elapsed_sec.toFixed(2)),
    total_matches: matches.length,
    time_budget_ms,
    workers: num_workers,
    ...ratings,
  };
}

function format_markdown_report(result) {
  const lines = [];
  lines.push(`# Torneio Thorvarium-AI (${result.total_matches} partidas | budget=${result.time_budget_ms}ms/turno | ${result.workers} threads | ${result.elapsed_sec}s)\n`);
  lines.push('| # | Agente | Elo | Glicko-2 (±2RD) | Nash% | V-E-D | Winrate | Rounds méd. | ms/turno |');
  lines.push('| :-: | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |');
  result.leaderboard.forEach((row, idx) => {
    lines.push(
      `| ${idx + 1} | \`${row.name}\` | **${row.elo}** | ${row.glicko_rating} ± ${row.glicko_rd * 2} | ${(row.nash_weight * 100).toFixed(1)}% | ${row.wins}-${row.draws}-${row.losses} | ${(row.winrate * 100).toFixed(1)}% | ${row.avg_rounds} | ${row.avg_ms_per_turn} ms |`
    );
  });

  lines.push('\n## Matriz de Winrate (linha vs coluna)\n');
  const names = result.agent_names;
  lines.push(`| Agente | ${names.map((n) => `\`${n}\``).join(' | ')} |`);
  lines.push(`| :--- | ${names.map(() => '---:').join(' | ')} |`);
  names.forEach((name, i) => {
    const cells = names.map((_, j) =>
      i === j ? '—' : `${(result.winrate_matrix[i][j] * 100).toFixed(0)}%`
    );
    lines.push(`| \`${name}\` | ${cells.join(' | ')} |`);
  });

  return lines.join('\n');
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const get_arg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  const pairs = Number.parseInt(get_arg('--pairs', '4'), 10);
  const budget = Number.parseInt(get_arg('--budget', '50'), 10);
  const workers = Number.parseInt(get_arg('--workers', String(Math.min(os.cpus().length, 16))), 10);
  const agents_arg = get_arg('--agents', '');
  const agents = agents_arg ? agents_arg.split(',').map((s) => s.trim()).filter(Boolean) : list_available_agents();

  run_parallel_tournament({ agents, pairs_per_matchup: pairs, time_budget_ms: budget, workers })
    .then((res) => {
      console.log(format_markdown_report(res));
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = {
  build_round_robin_jobs,
  run_parallel_tournament,
  format_markdown_report,
};
