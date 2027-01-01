'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');
const { clone_engine, mulberry32 } = require('../../engine/js/index.js');
const { FEATURE_DIM, CompactMLP, extract_state_features } = require('../hybrid/nn_core.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
} = require('../search/tactical_eval.js');
const { pick_evolved_loadout } = require('../search/rhea_nash.js');

const DEFAULT_NEURO_ES_MODEL_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'neuro_es.json');
const DEFAULT_ARCH = [FEATURE_DIM, 32, 16, 1];

/**
 * Agente Neuro-ES: usa rede neural MLP compacta evoluída sem backpropagation (OpenAI-ES)
 * para avaliar estados em inferência ultra-leve (< 5 MB RAM, compatível com Northflank).
 */
function create_neuro_es_agent({
  name = 'neuro-es',
  model_path = DEFAULT_NEURO_ES_MODEL_PATH,
  mlp = null,
  candidates = 5,
  evolved_loadouts = null,
} = {}) {
  let net = mlp;
  if (!net && model_path && fs.existsSync(model_path)) {
    const data = JSON.parse(fs.readFileSync(model_path, 'utf8'));
    net = CompactMLP.fromJSON(data.network || data);
  }
  if (!net) {
    net = new CompactMLP(DEFAULT_ARCH, 42);
  }

  return {
    name,
    paradigm: 'evolution-neuro-es',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return evolved_loadouts
        ? pick_evolved_loadout(evolved_loadouts, equipe, r)
        : choose_competitive_loadout({ equipe, rng: r });
    },
    plan_turn(eng, team, { time_budget_ms = 50, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const t0 = performance.now();
      const deadline = t0 + Math.max(12, time_budget_ms * 0.85);

      const K = time_budget_ms <= 60 ? Math.min(candidates, 4) : candidates;
      const my_plans = generate_candidates(eng, team, K, r, DEFAULT_WEIGHTS);
      const opp_plans = generate_candidates(eng, enemy_team, Math.min(K, 4), r, DEFAULT_WEIGHTS);

      const matrix = Array.from({ length: my_plans.length }, () => new Array(opp_plans.length).fill(0));
      for (let i = 0; i < my_plans.length; i += 1) {
        for (let j = 0; j < opp_plans.length; j += 1) {
          const sim = clone_engine(eng);
          if (team === 1) sim.resolve_turn(my_plans[i], opp_plans[j]);
          else sim.resolve_turn(opp_plans[j], my_plans[i]);
          if (sim.outcome === 'team1_win') matrix[i][j] = team === 1 ? 2.0 : -2.0;
          else if (sim.outcome === 'team2_win') matrix[i][j] = team === 2 ? 2.0 : -2.0;
          else matrix[i][j] = net.forward(extract_state_features(sim, team));
        }
        if (performance.now() > deadline && i >= 1) {
          matrix.length = i + 1;
          my_plans.length = i + 1;
          break;
        }
      }

      const { row_strategy } = solve_nash_regret_matching(matrix, 140);
      return my_plans[sample_distribution(row_strategy, r)];
    },
  };
}

/**
 * Família B2: Treinador OpenAI-ES (antithetic Gaussian perturbations + rank-shaping)
 * totalmente paralelo em worker_threads. Zero GPU, zero gradiente, exporta JSON < 40 KB.
 */
async function train_neuro_es({
  generations = 8,
  pairs_pop = 8, // 8 pares antitéticos = 16 avaliações por geração
  pairs_per_opp = 2,
  sigma = 0.08,
  lr = 0.05,
  weight_decay = 0.002,
  sizes = DEFAULT_ARCH,
  time_budget_ms = 20,
  workers = Math.min(os.cpus().length, 16),
  seed = 123,
  out_path = DEFAULT_NEURO_ES_MODEL_PATH,
  quiet = false,
} = {}) {
  const t0 = performance.now();
  const mlp = new CompactMLP(sizes, seed);
  let params = mlp.get_flat_params();
  let best_params = new Float32Array(params);
  let best_fitness = -1;

  const worker_path = path.join(__dirname, 'neuro_worker.js');

  for (let gen = 1; gen <= generations; gen += 1) {
    const tasks = [];
    for (let p = 0; p < pairs_pop; p += 1) {
      const noise_seed = seed * 1000 + gen * 100 + p;
      tasks.push({ pair_index: p, sign: 1, noise_seed });
      tasks.push({ pair_index: p, sign: -1, noise_seed });
    }

    const num_workers = Math.max(1, Math.min(workers, tasks.length));
    const buckets = Array.from({ length: num_workers }, () => []);
    tasks.forEach((t, idx) => buckets[idx % num_workers].push(t));

    const batches = await Promise.all(
      buckets.map(
        (chunk) =>
          new Promise((resolve, reject) => {
            const w = new Worker(worker_path, {
              workerData: {
                sizes,
                base_params: params,
                sigma,
                tasks: chunk,
                pairs_per_opp,
                base_seed: 20000 + gen * 100,
                time_budget_ms,
              },
            });
            w.on('message', (msg) => {
              if (msg && msg.error) reject(new Error(msg.error));
              else resolve(msg);
            });
            w.on('error', reject);
            w.on('exit', (code) => {
              if (code !== 0) reject(new Error(`Neuro-ES worker saiu com código ${code}`));
            });
          })
      )
    );

    const flat_res = batches.flat();
    // Centered rank shaping para estabilidade do gradiente ES
    const sorted = [...flat_res].sort((a, b) => a.fitness - b.fitness);
    const n = sorted.length;
    const rank_map = new Map();
    sorted.forEach((item, r_idx) => {
      rank_map.set(`${item.pair_index}:${item.sign}`, (r_idx / Math.max(1, n - 1)) - 0.5);
    });

    let gen_best = -1;
    let gen_sum = 0;
    for (const item of flat_res) {
      gen_sum += item.fitness;
      if (item.fitness > gen_best) gen_best = item.fitness;
    }

    // Reconstrói o gradiente estimado a partir das seeds de ruído
    const grad = new Float32Array(params.length);
    for (let p = 0; p < pairs_pop; p += 1) {
      const noise_seed = seed * 1000 + gen * 100 + p;
      const r_pos = rank_map.get(`${p}:1`) || 0;
      const r_neg = rank_map.get(`${p}:-1`) || 0;
      const diff = r_pos - r_neg;
      if (diff === 0) continue;

      const rng = mulberry32(noise_seed);
      for (let i = 0; i < params.length; i += 1) {
        const u1 = Math.max(1e-9, rng());
        const u2 = rng();
        const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        grad[i] += diff * g;
      }
    }

    const step = lr / (2 * pairs_pop * sigma);
    for (let i = 0; i < params.length; i += 1) {
      params[i] = params[i] * (1 - weight_decay) + step * grad[i];
    }

    if (gen_best >= best_fitness) {
      best_fitness = gen_best;
      best_params = new Float32Array(params);
    }

    if (!quiet) {
      console.log(
        `[Neuro-ES gen ${gen}/${generations}] best=${(gen_best * 100).toFixed(1)}% ` +
          `avg=${((gen_sum / n) * 100).toFixed(1)}% params=${params.length}`
      );
    }
  }

  mlp.set_flat_params(best_params);
  const elapsed_sec = Number(((performance.now() - t0) / 1000).toFixed(2));
  const payload = {
    algorithm: 'openai-es-antithetic-rank',
    engine_version: 'v2',
    generations,
    pairs_pop,
    best_fitness: Number(best_fitness.toFixed(4)),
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
  train_neuro_es({
    generations: Number.parseInt(get_arg('--gens', '6'), 10),
    pairs_pop: Number.parseInt(get_arg('--pairs-pop', '8'), 10),
    pairs_per_opp: Number.parseInt(get_arg('--pairs', '2'), 10),
  })
    .then((res) => {
      console.log(`Salvo em ${DEFAULT_NEURO_ES_MODEL_PATH} (best_fitness=${(res.best_fitness * 100).toFixed(1)}%, ${res.elapsed_sec}s)`);
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = {
  create_neuro_es_agent,
  train_neuro_es,
  DEFAULT_NEURO_ES_MODEL_PATH,
};
