'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');
const { mulberry32, clamp } = require('../../engine/js/index.js');
const { DEFAULT_WEIGHTS } = require('../search/tactical_eval.js');
const { DEFAULT_EVOLVED_MODEL_PATH } = require('../registry.js');

const PARAM_SPECS = Object.freeze({
  hp_own: [0.2, 3.0],
  hp_enemy: [0.2, 3.5],
  alive_bonus: [50, 700],
  low_hp_enemy_bonus: [0, 400],
  disabled_enemy_bonus: [0, 450],
  disabled_own_penalty: [0, 450],
  cloak_ready_bonus: [0, 200],
  center_control: [0.0, 0.5],
  aoe_spread_penalty: [0.0, 6.0],
  hazard_penalty: [0.2, 6.0],
  lead_factor: [0.0, 1.1],
  strafe_dist_ratio: [0.25, 0.95],
  kite_dist_ratio: [0.35, 0.95],
  rush_dist_ratio: [0.45, 0.96],
  shield_hp_threshold: [0.2, 0.95],
  autodestruct_hp_threshold: [0.1, 0.6],
});

const PARAM_KEYS = Object.keys(PARAM_SPECS);

function gauss(rng) {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function mutate_weights(mean, sigma, rng) {
  const out = {};
  for (const key of PARAM_KEYS) {
    const [lo, hi] = PARAM_SPECS[key];
    const span = hi - lo;
    out[key] = Number(clamp(mean[key] + gauss(rng) * sigma * span, lo, hi).toFixed(4));
  }
  return out;
}

function average_weights(list) {
  const out = {};
  for (const key of PARAM_KEYS) {
    let sum = 0;
    for (const w of list) sum += w[key];
    out[key] = Number((sum / list.length).toFixed(4));
  }
  return out;
}

async function evaluate_population_parallel(population, opponents, { pairs_per_opp, base_seed, time_budget_ms, workers }) {
  const num_workers = Math.max(1, Math.min(workers, population.length));
  const buckets = Array.from({ length: num_workers }, () => []);
  population.forEach((weights, index) => buckets[index % num_workers].push({ index, weights }));

  const worker_path = path.join(__dirname, 'es_worker.js');
  const batches = await Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          const w = new Worker(worker_path, {
            workerData: { candidates: chunk, opponents, pairs_per_opp, base_seed, time_budget_ms },
          });
          w.on('message', (msg) => {
            if (msg && msg.error) reject(new Error(msg.error));
            else resolve(msg);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`ES worker saiu com código ${code}`));
          });
        })
    )
  );

  const by_idx = new Array(population.length).fill(0);
  for (const item of batches.flat()) {
    by_idx[item.index] = item.fitness;
  }
  return by_idx;
}

/**
 * Otimizador evolutivo (mu, lambda)-ES paralelo via worker_threads.
 * Evolui pesos táticos contra baselines + self-play (Hall of Fame) e exporta JSON compacto.
 */
async function train_evolutionary_weights({
  generations = 6,
  pop_size = 16,
  elite_count = 4,
  pairs_per_opp = 2,
  sigma_init = 0.16,
  sigma_decay = 0.85,
  time_budget_ms = 25,
  workers = Math.min(os.cpus().length, 16),
  seed = 42,
  out_path = DEFAULT_EVOLVED_MODEL_PATH,
  quiet = false,
} = {}) {
  const rng = mulberry32(seed);
  let mean = { ...DEFAULT_WEIGHTS };
  let best_overall = { weights: { ...DEFAULT_WEIGHTS }, fitness: 0, generation: 0 };
  let sigma = sigma_init;

  const t0 = performance.now();

  for (let gen = 1; gen <= generations; gen += 1) {
    // Inclui sempre o mean atual como candidato 0 (elitismo)
    const population = [{ ...mean }];
    for (let i = 1; i < pop_size; i += 1) {
      population.push(mutate_weights(mean, sigma, rng));
    }

    const opponents = [
      { name: 'legacy-dificil' },
      { name: 'nash-default', weights: DEFAULT_WEIGHTS },
      ...(gen > 1 ? [{ name: 'hof-prev', weights: best_overall.weights }] : []),
    ];

    const fitnesses = await evaluate_population_parallel(population, opponents, {
      pairs_per_opp,
      base_seed: 5000 + gen * 100,
      time_budget_ms,
      workers,
    });

    const ranked = population
      .map((weights, i) => ({ weights, fitness: fitnesses[i] }))
      .sort((a, b) => b.fitness - a.fitness);

    const elites = ranked.slice(0, elite_count);
    mean = average_weights(elites.map((e) => e.weights));
    if (ranked[0].fitness >= best_overall.fitness) {
      best_overall = {
        weights: { ...ranked[0].weights },
        fitness: ranked[0].fitness,
        generation: gen,
      };
    }

    if (!quiet) {
      console.log(
        `[ES gen ${gen}/${generations}] best=${(ranked[0].fitness * 100).toFixed(1)}% ` +
          `top${elite_count}_avg=${((elites.reduce((s, e) => s + e.fitness, 0) / elite_count) * 100).toFixed(1)}% ` +
          `sigma=${sigma.toFixed(3)}`
      );
    }
    sigma *= sigma_decay;
  }

  const elapsed_sec = Number(((performance.now() - t0) / 1000).toFixed(2));
  const payload = {
    algorithm: 'mu-lambda-es',
    engine_version: 'v2',
    generations,
    pop_size,
    elite_count,
    best_fitness: Number(best_overall.fitness.toFixed(4)),
    best_generation: best_overall.generation,
    elapsed_sec,
    param_count: PARAM_KEYS.length,
    weights: best_overall.weights,
  };

  if (out_path) {
    fs.mkdirSync(path.dirname(out_path), { recursive: true });
    fs.writeFileSync(out_path, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
  }
  return payload;
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const get_arg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  train_evolutionary_weights({
    generations: Number.parseInt(get_arg('--gens', '6'), 10),
    pop_size: Number.parseInt(get_arg('--pop', '16'), 10),
    pairs_per_opp: Number.parseInt(get_arg('--pairs', '2'), 10),
  })
    .then((res) => {
      console.log(`Salvo em ${DEFAULT_EVOLVED_MODEL_PATH} (best_fitness=${(res.best_fitness * 100).toFixed(1)}%, ${res.elapsed_sec}s)`);
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = { train_evolutionary_weights, PARAM_KEYS };
