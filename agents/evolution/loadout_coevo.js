'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker } = require('node:worker_threads');
const { WEAPONS, OFFENSIVE_WEAPONS, mulberry32 } = require('../../engine/js/index.js');
const { DEFAULT_WEIGHTS, STRONG_LOADOUTS, solve_nash_regret_matching } = require('../search/tactical_eval.js');

const DEFAULT_LOADOUTS_MODEL_PATH = path.join(__dirname, '..', '..', 'models', 'evolved_loadouts.json');
const ALL_WEAPONS = [1, 2, 3, 4, 5, 6, 7, 8];

function normalize_loadout(loadout) {
  const ships = loadout.ships.map((s) => {
    const model = Math.min(5, Math.max(1, Math.round(s.model)));
    let arma1 = ALL_WEAPONS.includes(s.arma1) ? s.arma1 : WEAPONS.TORPEDO;
    let arma2 = ALL_WEAPONS.includes(s.arma2) ? s.arma2 : WEAPONS.GRENADE;
    if (arma2 === arma1) arma2 = arma1 === WEAPONS.TORPEDO ? WEAPONS.GRENADE : WEAPONS.TORPEDO;
    return { model, arma1, arma2 };
  });
  // Garante pelo menos 2 armas ofensivas na frota para evitar empates infinitos
  let off_count = 0;
  for (const s of ships) {
    if (OFFENSIVE_WEAPONS.includes(s.arma1)) off_count += 1;
    if (OFFENSIVE_WEAPONS.includes(s.arma2)) off_count += 1;
  }
  if (off_count < 2) {
    ships[0].arma1 = WEAPONS.TORPEDO;
    ships[1].arma1 = WEAPONS.GRENADE;
  }
  const cenario = [0, 1].includes(loadout.cenario) ? loadout.cenario : 0;
  return { cenario, ships };
}

function loadout_key(l) {
  const s = l.ships
    .map((x) => `${x.model}:${Math.min(x.arma1, x.arma2)}-${Math.max(x.arma1, x.arma2)}`)
    .sort()
    .join('|');
  return `${l.cenario}#${s}`;
}

function random_loadout(rng) {
  const cenario = rng() < 0.65 ? 0 : 1;
  const ships = [0, 1, 2].map(() => {
    const model = 1 + Math.floor(rng() * 5);
    const arma1 = ALL_WEAPONS[Math.floor(rng() * ALL_WEAPONS.length)];
    let arma2 = ALL_WEAPONS[Math.floor(rng() * ALL_WEAPONS.length)];
    if (arma2 === arma1) arma2 = arma1 === 2 ? 8 : 2;
    return { model, arma1, arma2 };
  });
  return normalize_loadout({ cenario, ships });
}

function mutate_loadout(base, rng) {
  const copy = {
    cenario: rng() < 0.2 ? (rng() < 0.65 ? 0 : 1) : base.cenario,
    ships: base.ships.map((s) => ({ ...s })),
  };
  const mutations = 1 + (rng() < 0.45 ? 1 : 0);
  for (let m = 0; m < mutations; m += 1) {
    const idx = Math.floor(rng() * 3);
    const field = rng();
    if (field < 0.35) {
      copy.ships[idx].model = 1 + Math.floor(rng() * 5);
    } else if (field < 0.68) {
      copy.ships[idx].arma1 = ALL_WEAPONS[Math.floor(rng() * ALL_WEAPONS.length)];
    } else {
      copy.ships[idx].arma2 = ALL_WEAPONS[Math.floor(rng() * ALL_WEAPONS.length)];
    }
  }
  return normalize_loadout(copy);
}

function crossover_loadout(a, b, rng) {
  return normalize_loadout({
    cenario: rng() < 0.5 ? a.cenario : b.cenario,
    ships: [0, 1, 2].map((i) => ({ ...(rng() < 0.5 ? a.ships[i] : b.ships[i]) })),
  });
}

async function run_worker_pool(mode, tasks, extra, workers) {
  const num_workers = Math.max(1, Math.min(workers, tasks.length));
  const buckets = Array.from({ length: num_workers }, () => []);
  tasks.forEach((t, idx) => buckets[idx % num_workers].push(t));

  const worker_path = path.join(__dirname, 'loadout_worker.js');
  const batches = await Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          const w = new Worker(worker_path, {
            workerData: { mode, tasks: chunk, ...extra },
          });
          w.on('message', (msg) => {
            if (msg && msg.error) reject(new Error(msg.error));
            else resolve(msg);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`Loadout worker saiu com código ${code}`));
          });
        })
    )
  );
  return batches.flat();
}

/**
 * Família B3: Co-evolução Competitiva de Loadouts (GA + Equilíbrio de Nash sobre o Hall of Fame).
 * Descobre composições de naves/armas/cenários dominantes e exporta distribuição mista de Nash.
 */
async function train_evolved_loadouts({
  generations = 5,
  pop_size = 16,
  elite_count = 4,
  pairs_per_opp = 2,
  top_k_nash = 5,
  time_budget_ms = 20,
  workers = Math.min(os.cpus().length, 16),
  seed = 77,
  weights = DEFAULT_WEIGHTS,
  out_path = DEFAULT_LOADOUTS_MODEL_PATH,
  quiet = false,
} = {}) {
  const rng = mulberry32(seed);
  const t0 = performance.now();

  // Inclui composições tanque com Laser/Granada (incluindo o meta humano 3x Model 5 = 3600 HP) no seed e Hall of Fame
  const HUMAN_LASER_SEEDS = [
    normalize_loadout({
      cenario: 1,
      ships: [
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      ],
    }),
    normalize_loadout({
      cenario: 0,
      ships: [
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      ],
    }),
    normalize_loadout({
      cenario: 0,
      ships: [
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
        { model: 3, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO },
        { model: 3, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO },
      ],
    }),
    normalize_loadout({
      cenario: 0,
      ships: [
        { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.SHIELD },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.LASER },
        { model: 3, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
      ],
    }),
  ];

  let population = [
    ...HUMAN_LASER_SEEDS,
    ...STRONG_LOADOUTS.map((ships, idx) => normalize_loadout({ cenario: idx % 3, ships })),
  ];
  while (population.length < pop_size) {
    population.push(random_loadout(rng));
  }

  const hof = [...HUMAN_LASER_SEEDS, population[2]].map((l) => normalize_loadout(l));

  for (let gen = 1; gen <= generations; gen += 1) {
    const tasks = population.map((loadout, index) => ({ index, loadout }));
    const res = await run_worker_pool(
      'fitness',
      tasks,
      {
        opponents: hof,
        pairs_per_opp,
        base_seed: 9000 + gen * 200,
        time_budget_ms,
        weights,
      },
      workers
    );

    const fitnesses = new Array(population.length).fill(0);
    for (const r of res) fitnesses[r.index] = r.fitness;

    const ranked = population
      .map((loadout, i) => ({ loadout, fitness: fitnesses[i] }))
      .sort((a, b) => b.fitness - a.fitness);

    if (!quiet) {
      const top_avg = ranked.slice(0, elite_count).reduce((s, e) => s + e.fitness, 0) / elite_count;
      console.log(
        `[Loadout-Coevo gen ${gen}/${generations}] best=${(ranked[0].fitness * 100).toFixed(1)}% ` +
          `top${elite_count}_avg=${(top_avg * 100).toFixed(1)}%`
      );
    }

    // Atualiza Hall of Fame com o campeão da geração se for distinto
    const champ_key = loadout_key(ranked[0].loadout);
    if (!hof.some((h) => loadout_key(h) === champ_key)) {
      hof.push(ranked[0].loadout);
      if (hof.length > 5) hof.shift();
    }

    if (gen < generations) {
      const elites = ranked.slice(0, elite_count).map((e) => e.loadout);
      const next_pop = [...elites];
      while (next_pop.length < pop_size) {
        const p1 = elites[Math.floor(rng() * elites.length)];
        const p2 = elites[Math.floor(rng() * elites.length)];
        const child = rng() < 0.15 ? random_loadout(rng) : mutate_loadout(crossover_loadout(p1, p2, rng), rng);
        next_pop.push(child);
      }
      population = next_pop;
    } else {
      population = ranked.map((r) => r.loadout);
    }
  }

  // Deduplica top-K loadouts e calcula matriz de confronto + Equilíbrio de Nash
  const pool = [];
  const seen = new Set();
  for (const l of [...population, ...hof]) {
    const k = loadout_key(l);
    if (!seen.has(k)) {
      seen.add(k);
      pool.push(l);
    }
    if (pool.length >= top_k_nash) break;
  }

  const M = pool.length;
  const matrix = Array.from({ length: M }, () => new Array(M).fill(0.5));
  const pair_tasks = [];
  for (let i = 0; i < M; i += 1) {
    for (let j = i + 1; j < M; j += 1) {
      pair_tasks.push({ i, j, loadout_a: pool[i], loadout_b: pool[j] });
    }
  }

  if (pair_tasks.length > 0) {
    const mres = await run_worker_pool(
      'matrix',
      pair_tasks,
      {
        pairs_per_opp: Math.max(2, pairs_per_opp),
        base_seed: 15000,
        time_budget_ms,
        weights,
      },
      workers
    );
    for (const r of mres) {
      matrix[r.i][r.j] = Number(r.score_a.toFixed(4));
      matrix[r.j][r.i] = Number((1 - r.score_a).toFixed(4));
    }
  }

  const { row_strategy } = solve_nash_regret_matching(matrix, 400);
  const nash_probs = row_strategy.map((p) => Number(p.toFixed(4)));
  const elapsed_sec = Number(((performance.now() - t0) / 1000).toFixed(2));

  const payload = {
    algorithm: 'loadout-coevolution-ga+nash',
    engine_version: 'v2',
    generations,
    pop_size,
    elapsed_sec,
    pool,
    nash_probs,
    winrate_matrix: matrix,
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
  train_evolved_loadouts({
    generations: Number.parseInt(get_arg('--gens', '4'), 10),
    pop_size: Number.parseInt(get_arg('--pop', '12'), 10),
    pairs_per_opp: Number.parseInt(get_arg('--pairs', '2'), 10),
  })
    .then((res) => {
      console.log(`Salvo em ${DEFAULT_LOADOUTS_MODEL_PATH} (${res.pool.length} loadouts, ${res.elapsed_sec}s)`);
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = {
  train_evolved_loadouts,
  DEFAULT_LOADOUTS_MODEL_PATH,
  normalize_loadout,
};
