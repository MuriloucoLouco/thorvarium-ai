'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');

const DEFAULT_DATASET_PATH = path.join(__dirname, '..', '..', 'results', 'policy_dataset.jsonl');

async function collect_policy_dataset({
  num_games = 360,
  time_budget_ms = 35,
  workers = Math.min(os.cpus().length, 16),
  base_seed = 120000,
  out_path = DEFAULT_DATASET_PATH,
} = {}) {
  const t0 = performance.now();
  const num_workers = Math.max(1, Math.min(workers, num_games));
  const buckets = Array.from({ length: num_workers }, () => []);
  for (let i = 0; i < num_games; i += 1) buckets[i % num_workers].push(base_seed + i);

  const worker_path = path.join(__dirname, 'collect_policy_worker.js');
  const batches = await Promise.all(
    buckets.map(
      (seeds) =>
        new Promise((resolve, reject) => {
          const w = new Worker(worker_path, { workerData: { seeds, time_budget_ms } });
          w.on('message', (msg) => {
            if (msg && msg.error) reject(new Error(msg.error));
            else resolve(msg);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`Policy collector saiu com código ${code}`));
          });
        })
    )
  );

  const rows = batches.flat();
  fs.mkdirSync(path.dirname(out_path), { recursive: true });
  const fd = fs.openSync(out_path, 'w');
  for (const row of rows) {
    fs.writeSync(fd, `${JSON.stringify(row)}\n`);
  }
  fs.closeSync(fd);

  const sec = Number(((performance.now() - t0) / 1000).toFixed(2));
  console.log(`Coletadas ${rows.length} decisões de nave (${num_games} jogos em ${sec}s) -> ${out_path}`);
  return { count: rows.length, sec, out_path };
}

if (require.main === module) {
  const games = Number.parseInt(process.argv[2] || '360', 10);
  const budget = Number.parseInt(process.argv[3] || '35', 10);
  collect_policy_dataset({ num_games: games, time_budget_ms: budget }).catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

module.exports = { collect_policy_dataset, DEFAULT_DATASET_PATH };
