'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');
const { mulberry32 } = require('../../engine/js/index.js');
const { FEATURE_DIM, CompactMLP } = require('./nn_core.js');
const { DEFAULT_WEIGHTS } = require('../search/tactical_eval.js');

const DEFAULT_NNUE_MODEL_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'nnue_v1.json');
const DEFAULT_NNUE_ARCH = [FEATURE_DIM, 48, 24, 1];

async function collect_selfplay_data({
  num_games = 160,
  time_budget_ms = 22,
  workers = Math.min(os.cpus().length, 16),
  base_seed = 30000,
  weights = DEFAULT_WEIGHTS,
}) {
  const num_workers = Math.max(1, Math.min(workers, num_games));
  const buckets = Array.from({ length: num_workers }, () => []);
  for (let i = 0; i < num_games; i += 1) {
    buckets[i % num_workers].push(base_seed + i);
  }

  const worker_path = path.join(__dirname, 'nnue_worker.js');
  const batches = await Promise.all(
    buckets.map(
      (seeds) =>
        new Promise((resolve, reject) => {
          const w = new Worker(worker_path, {
            workerData: { seeds, time_budget_ms, weights },
          });
          w.on('message', (msg) => {
            if (msg && msg.error) reject(new Error(msg.error));
            else resolve(msg);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`NNUE worker saiu com código ${code}`));
          });
        })
    )
  );
  return batches.flat();
}

/**
 * Família D1: Treinador NNUE via Self-Play paralelo + Adam em JS puro.
 * Gera posições jogadas pelos agentes fortes, rotula com blend (resultado + eval)
 * e treina uma rede de avaliação compacta (< 60 KB) pronta para busca e Northflank.
 */
async function train_nnue({
  num_games = 160,
  epochs = 22,
  batch_size = 64,
  lr = 0.003,
  sizes = DEFAULT_NNUE_ARCH,
  time_budget_ms = 22,
  workers = Math.min(os.cpus().length, 16),
  seed = 2026,
  weights = DEFAULT_WEIGHTS,
  out_path = DEFAULT_NNUE_MODEL_PATH,
  quiet = false,
} = {}) {
  const t0 = performance.now();
  const raw_samples = await collect_selfplay_data({
    num_games,
    time_budget_ms,
    workers,
    base_seed: 30000 + seed,
    weights,
  });

  const rng = mulberry32(seed);
  // Embaralha dataset
  for (let i = raw_samples.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = raw_samples[i];
    raw_samples[i] = raw_samples[j];
    raw_samples[j] = tmp;
  }

  const samples = raw_samples.map((s) => ({
    x: Float32Array.from(s.x),
    y: s.y,
  }));

  const val_count = Math.max(20, Math.floor(samples.length * 0.1));
  const val_set = samples.slice(0, val_count);
  const train_set = samples.slice(val_count);

  const mlp = new CompactMLP(sizes, seed);
  let adam_state = null;
  let best_val_mse = Infinity;
  let best_params = mlp.get_flat_params();

  const eval_val = () => {
    let mse = 0;
    let sign_ok = 0;
    for (const s of val_set) {
      const p = mlp.forward(s.x);
      const err = p - s.y;
      mse += err * err;
      if ((p >= 0 && s.y >= 0) || (p < 0 && s.y < 0)) sign_ok += 1;
    }
    return {
      mse: mse / Math.max(1, val_set.length),
      sign_acc: sign_ok / Math.max(1, val_set.length),
    };
  };

  for (let ep = 1; ep <= epochs; ep += 1) {
    for (let i = train_set.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = train_set[i];
      train_set[i] = train_set[j];
      train_set[j] = tmp;
    }

    let train_mse = 0;
    let batches = 0;
    for (let i = 0; i < train_set.length; i += batch_size) {
      const slice = train_set.slice(i, i + batch_size);
      const res = mlp.train_batch(
        slice.map((s) => s.x),
        slice.map((s) => s.y),
        { lr, weight_decay: 1e-4, adam_state }
      );
      adam_state = res.adam_state;
      train_mse += res.mse;
      batches += 1;
    }

    const val = eval_val();
    if (val.mse < best_val_mse) {
      best_val_mse = val.mse;
      best_params = mlp.get_flat_params();
    }
    if (!quiet && (ep === 1 || ep % 5 === 0 || ep === epochs)) {
      console.log(
        `[NNUE epoch ${ep}/${epochs}] train_mse=${(train_mse / Math.max(1, batches)).toFixed(4)} ` +
          `val_mse=${val.mse.toFixed(4)} sign_acc=${(val.sign_acc * 100).toFixed(1)}% (samples=${samples.length})`
      );
    }
  }

  mlp.set_flat_params(best_params);
  const final_val = eval_val();
  const elapsed_sec = Number(((performance.now() - t0) / 1000).toFixed(2));

  const payload = {
    algorithm: 'nnue-selfplay-adam',
    engine_version: 'v2',
    num_games,
    num_samples: samples.length,
    epochs,
    best_val_mse: Number(final_val.mse.toFixed(5)),
    val_sign_acc: Number(final_val.sign_acc.toFixed(4)),
    elapsed_sec,
    network: mlp.toJSON(),
  };

  if (out_path) {
    fs.mkdirSync(path.dirname(out_path), { recursive: true });
    fs.writeFileSync(out_path, `${JSON.stringify(payload)}\n`, 'utf8');
  }
  return payload;
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const get_arg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  train_nnue({
    num_games: Number.parseInt(get_arg('--games', '160'), 10),
    epochs: Number.parseInt(get_arg('--epochs', '22'), 10),
  })
    .then((res) => {
      console.log(
        `Salvo em ${DEFAULT_NNUE_MODEL_PATH} (samples=${res.num_samples}, val_mse=${res.best_val_mse}, sign_acc=${(res.val_sign_acc * 100).toFixed(1)}%, ${res.elapsed_sec}s)`
      );
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = {
  train_nnue,
  DEFAULT_NNUE_MODEL_PATH,
};
