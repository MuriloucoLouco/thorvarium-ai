'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');
const { mulberry32 } = require('../../engine/js/index.js');
const { FEATURE_DIM, CompactMLP } = require('./nn_core.js');
const { DEFAULT_WEIGHTS } = require('../search/tactical_eval.js');
const { DEFAULT_NNUE_V2_MODEL_PATH } = require('../search/rhea_double_oracle.js');

const DEFAULT_NNUE_V2_ARCH = [FEATURE_DIM, 64, 32, 1];

async function collect_generation_data({
  num_games,
  time_budget_ms,
  workers,
  base_seed,
  weights,
  evolved_loadouts,
  prev_nnue_path,
}) {
  const num_workers = Math.max(1, Math.min(workers, num_games));
  const buckets = Array.from({ length: num_workers }, () => []);
  for (let i = 0; i < num_games; i += 1) buckets[i % num_workers].push(base_seed + i);

  const worker_path = path.join(__dirname, 'nnue_v2_worker.js');
  const batches = await Promise.all(
    buckets.map(
      (seeds) =>
        new Promise((resolve, reject) => {
          const w = new Worker(worker_path, {
            workerData: {
              seeds,
              time_budget_ms,
              weights,
              evolved_loadouts,
              prev_nnue_path,
            },
          });
          w.on('message', (msg) => {
            if (msg && msg.error) reject(new Error(msg.error));
            else resolve(msg);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`NNUE-v2 worker saiu com código ${code}`));
          });
        })
    )
  );
  return batches.flat();
}

/**
 * Treinador iterativo NNUE v2 (estilo Stockfish/AlphaZero):
 * Executa múltiplas gerações de self-play em paralelo (usando o motor C++ nativo),
 * acumula o dataset de posições e treina a rede 44->64->32->1 com Adam + Cosine LR.
 */
async function train_nnue_v2({
  iterations = 2,
  games_per_iter = 320,
  epochs = 30,
  batch_size = 64,
  lr_max = 0.004,
  lr_min = 0.0004,
  sizes = DEFAULT_NNUE_V2_ARCH,
  time_budget_ms = 18,
  workers = Math.min(os.cpus().length, 16),
  seed = 7777,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  out_path = DEFAULT_NNUE_V2_MODEL_PATH,
  quiet = false,
} = {}) {
  const t0 = performance.now();
  const rng = mulberry32(seed);
  const all_samples = [];
  let mlp = new CompactMLP(sizes, seed);
  let last_val = { mse: 1, sign_acc: 0 };

  for (let iter = 1; iter <= iterations; iter += 1) {
    const prev_path = iter > 1 && out_path && fs.existsSync(out_path) ? out_path : null;
    const raw = await collect_generation_data({
      num_games: games_per_iter,
      time_budget_ms,
      workers,
      base_seed: 50000 + iter * 5000 + seed,
      weights,
      evolved_loadouts,
      prev_nnue_path: prev_path,
    });
    for (const s of raw) {
      all_samples.push({ x: Float32Array.from(s.x), y: s.y });
    }

    // Embaralha dataset acumulado
    for (let i = all_samples.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = all_samples[i];
      all_samples[i] = all_samples[j];
      all_samples[j] = tmp;
    }

    const val_count = Math.max(100, Math.floor(all_samples.length * 0.1));
    const val_set = all_samples.slice(0, val_count);
    const train_set = all_samples.slice(val_count);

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
      const progress = (ep - 1) / Math.max(1, epochs - 1);
      const lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + Math.cos(Math.PI * progress));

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
      if (!quiet && (ep === 1 || ep % 10 === 0 || ep === epochs)) {
        console.log(
          `[NNUE-v2 iter ${iter}/${iterations} ep ${ep}/${epochs}] lr=${lr.toFixed(4)} ` +
            `train_mse=${(train_mse / Math.max(1, batches)).toFixed(4)} ` +
            `val_mse=${val.mse.toFixed(4)} sign_acc=${(val.sign_acc * 100).toFixed(1)}% (samples=${all_samples.length})`
        );
      }
    }

    mlp.set_flat_params(best_params);
    last_val = eval_val();

    if (out_path) {
      const snap = {
        algorithm: 'nnue-v2-iterative-selfplay-adam',
        engine_version: 'v2',
        iterations: iter,
        total_games: iter * games_per_iter,
        num_samples: all_samples.length,
        best_val_mse: Number(last_val.mse.toFixed(5)),
        val_sign_acc: Number(last_val.sign_acc.toFixed(4)),
        elapsed_sec: Number(((performance.now() - t0) / 1000).toFixed(2)),
        network: mlp.toJSON(),
      };
      fs.mkdirSync(path.dirname(out_path), { recursive: true });
      fs.writeFileSync(out_path, `${JSON.stringify(snap)}\n`, 'utf8');
    }
  }

  return {
    total_games: iterations * games_per_iter,
    num_samples: all_samples.length,
    best_val_mse: Number(last_val.mse.toFixed(5)),
    val_sign_acc: Number(last_val.sign_acc.toFixed(4)),
    elapsed_sec: Number(((performance.now() - t0) / 1000).toFixed(2)),
  };
}

if (require.main === module) {
  const { load_evolved_weights, load_evolved_loadouts } = require('../registry.js');
  const args = process.argv.slice(2);
  const get_arg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  train_nnue_v2({
    iterations: Number.parseInt(get_arg('--iters', '2'), 10),
    games_per_iter: Number.parseInt(get_arg('--games', '320'), 10),
    epochs: Number.parseInt(get_arg('--epochs', '30'), 10),
    weights: load_evolved_weights(),
    evolved_loadouts: load_evolved_loadouts(),
  })
    .then((res) => {
      console.log(
        `Salvo em ${DEFAULT_NNUE_V2_MODEL_PATH} (games=${res.total_games}, samples=${res.num_samples}, ` +
          `val_mse=${res.best_val_mse}, sign_acc=${(res.val_sign_acc * 100).toFixed(1)}%, ${res.elapsed_sec}s)`
      );
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = { train_nnue_v2, DEFAULT_NNUE_V2_MODEL_PATH };
