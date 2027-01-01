'use strict';

/**
 * NNUE v6 — Expert Iteration (Busca H=2 + Ensemble v3/v4):
 * - Coleta estados de partidas reais jogadas por `alphastar-h2` (busca 2000+ Elo)
 *   + partidas diversificadas `v3-pure` vs `v4-pure` nos 3 cenários (Espaço, Asteroides, Buraco Negro).
 * - Rotula cada estado com o Ensemble `v3 + v4` (0.55 * V_v3 + 0.45 * V_v4) + resultado real da partida.
 * - Mantém a arquitetura rápida 80->128->64->1 (~5 µs/eval em C++17).
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { is_native_available, alphastar_forward_native } = require('../../engine/native/index.js');
const { load_alphastar_net, encode_obs, decode_alphastar_plan } = require('../rl/alphastar_net.js');
const { create_alphastar_h2_agent } = require('../rl/alphastar_agent.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');
const { FEATURE_DIM_V3, extract_state_features_v3, CompactMLP } = require('./nn_core.js');
const { DEFAULT_LOADOUTS_MODEL_PATH } = require('../evolution/loadout_coevo.js');
const { DEFAULT_NNUE_V5_MODEL_PATH } = require('./nnue_v5_distill.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const DEFAULT_NNUE_V6_MODEL_PATH = path.join(ROOT_DIR, 'models', 'legacy', 'nnue_v6.json');
const DEFAULT_NNUE_V6_ARCH = [FEATURE_DIM_V3, 128, 64, 1];
const V3_PATH = path.join(ROOT_DIR, 'models', 'legacy', 'alphastar_v3.json');
const V4_PATH = path.join(ROOT_DIR, 'models', 'legacy', 'alphastar_v4.json');

const DIVERSE_LOADOUTS = [
  {
    cenario: 2,
    ships: [
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    cenario: 1,
    ships: [
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    ],
  },
  {
    cenario: 0,
    ships: [
      { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    cenario: 2,
    ships: [
      { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    cenario: 1,
    ships: [
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
];

function choose_distill_loadout(equipe, rng, evolved) {
  if (evolved && rng() < 0.7) {
    const out = pick_evolved_loadout(evolved, equipe, rng);
    const r = rng();
    const cen = r < 0.42 ? 0 : r < 0.76 ? 1 : 2;
    out.scenario = generate_scenario(cen, rng);
    return out;
  }
  const tpl = DIVERSE_LOADOUTS[Math.floor(rng() * DIVERSE_LOADOUTS.length)];
  return {
    equipe,
    raca: rng() < 0.5 ? 1 : 2,
    scenario: generate_scenario(tpl.cenario, rng),
    ships: tpl.ships.map((s) => ({ ...s })),
  };
}

if (!isMainThread && require.main === module) {
  const { jobs, evolved_loadouts, search_budget_ms } = workerData;
  const net3 = load_alphastar_net(V3_PATH);
  const net4 = fs.existsSync(V4_PATH) ? load_alphastar_net(V4_PATH) : null;
  const use_cpp = is_native_available() && net3 && net3.raw_weights;
  const h2_agent = create_alphastar_h2_agent({
    model_path: V3_PATH,
    nnue_model_path: DEFAULT_NNUE_V5_MODEL_PATH,
    nn_blend: 0.45,
    as_value_blend: 0.35,
    h2_weight: 0.32,
    pop_size: 24,
    top_k: 7,
    threads: 1,
    evolved_loadouts,
  });

  const eval_ensemble_v1 = (eng) => {
    const o3_1 = use_cpp ? alphastar_forward_native(eng, net3.raw_weights, 1) : net3.forward(encode_obs(eng, 1, 20));
    const o3_2 = use_cpp ? alphastar_forward_native(eng, net3.raw_weights, 2) : net3.forward(encode_obs(eng, 2, 20));
    const v3 = 0.5 * (o3_1.value - o3_2.value);
    if (!net4) return { v_ens: v3, o3_1, o3_2, o4_1: null, o4_2: null };
    const o4_1 = use_cpp ? alphastar_forward_native(eng, net4.raw_weights, 1) : net4.forward(encode_obs(eng, 1, 20));
    const o4_2 = use_cpp ? alphastar_forward_native(eng, net4.raw_weights, 2) : net4.forward(encode_obs(eng, 2, 20));
    const v4 = 0.5 * (o4_1.value - o4_2.value);
    return { v_ens: 0.55 * v3 + 0.45 * v4, o3_1, o3_2, o4_1, o4_2 };
  };

  const samples = [];
  for (const job of jobs) {
    const rng = mulberry32(job.seed);
    const c1 = choose_distill_loadout(1, rng, evolved_loadouts);
    const c2 = choose_distill_loadout(2, rng, evolved_loadouts);
    c2.scenario = c1.scenario;
    const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });

    const traj = [];
    const temp = rng() < 0.35 ? 0.2 : rng() < 0.75 ? 0.55 : 0.9;
    const is_search = job.mode === 'search';

    for (let t = 0; t < 28 && !eng.outcome; t += 1) {
      const { v_ens, o3_1, o3_2, o4_1, o4_2 } = eval_ensemble_v1(eng);
      if (t >= 1) {
        traj.push({
          f1: Array.from(extract_state_features_v3(eng, 1)),
          f2: Array.from(extract_state_features_v3(eng, 2)),
          v_ens,
        });
      }

      let m1;
      let m2;
      if (is_search) {
        m1 = h2_agent.plan_turn(eng, 1, { time_budget_ms: search_budget_ms, seed: job.seed * 31 + t * 2, rng });
        m2 = h2_agent.plan_turn(eng, 2, { time_budget_ms: search_budget_ms, seed: job.seed * 31 + t * 2 + 1, rng });
      } else {
        const use4_1 = Boolean(net4 && (job.seed % 2 === 0));
        const use4_2 = Boolean(net4 && (job.seed % 2 === 1));
        m1 = decode_alphastar_plan(eng, 1, use4_1 ? o4_1 : o3_1, { temp, rng, net: use4_1 ? net4 : net3 });
        m2 = decode_alphastar_plan(eng, 2, use4_2 ? o4_2 : o3_2, { temp, rng, net: use4_2 ? net4 : net3 });
      }
      eng.resolve_turn(m1, m2);
    }

    const z1 = eng.outcome === 'team1' ? 1.0 : eng.outcome === 'team2' ? -1.0 : 0.0;
    // Em partidas de busca H=2 (2000+ Elo), o resultado real z1 tem muito mais sinal tático!
    const z_w = is_search ? 0.55 : 0.38;
    const v_w = 1.0 - z_w;
    // Peso 2x para estados de busca H=2 (duplicação leve no dataset)
    const reps = is_search ? 2 : 1;
    for (const step of traj) {
      const y1 = z_w * z1 + v_w * Math.tanh(step.v_ens * 0.72);
      for (let r = 0; r < reps; r += 1) {
        samples.push({ x: step.f1, y: y1 });
        samples.push({ x: step.f2, y: -y1 });
      }
    }
  }
  parentPort.postMessage(samples);
} else {
  async function distill_nnue_v6({
    search_games = 360,
    pure_games = 1600,
    search_budget_ms = 55,
    epochs = 36,
    batch_size = 128,
    lr_max = 0.003,
    lr_min = 0.00015,
    sizes = DEFAULT_NNUE_V6_ARCH,
    workers = Math.min(os.cpus().length, 8),
    seed = 66001,
    out_path = DEFAULT_NNUE_V6_MODEL_PATH,
  } = {}) {
    const t0 = performance.now();
    const evolved_loadouts = fs.existsSync(DEFAULT_LOADOUTS_MODEL_PATH)
      ? JSON.parse(fs.readFileSync(DEFAULT_LOADOUTS_MODEL_PATH, 'utf8'))
      : null;

    const all_jobs = [];
    for (let i = 0; i < search_games; i += 1) all_jobs.push({ mode: 'search', seed: seed + i * 19 });
    for (let i = 0; i < pure_games; i += 1) all_jobs.push({ mode: 'pure', seed: seed + 100000 + i * 17 });

    const buckets = Array.from({ length: workers }, () => []);
    all_jobs.forEach((j, idx) => buckets[idx % workers].push(j));

    console.log(`[NNUE-v6 Expert Iteration] Coletando ${search_games} jogos H=2 (${search_budget_ms}ms) + ${pure_games} jogos v3/v4 em ${workers} workers...`);
    const batches = await Promise.all(
      buckets.map(
        (jobs) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, { workerData: { jobs, evolved_loadouts, search_budget_ms } });
            w.on('message', resolve);
            w.on('error', reject);
          })
      )
    );

    const raw = batches.flat();
    const t_col = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(`[NNUE-v6] Coletados ${raw.length} amostras ponderadas em ${t_col}s`);

    const rng = mulberry32(seed + 11);
    const samples = raw.map((s) => ({ x: Float32Array.from(s.x), y: s.y }));
    for (let i = samples.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = samples[i];
      samples[i] = samples[j];
      samples[j] = tmp;
    }

    const split = Math.floor(samples.length * 0.9);
    const train_set = samples.slice(0, split);
    const val_set = samples.slice(split);

    const mlp = new CompactMLP(sizes, seed);
    let adam_state = null;
    let best_val_mse = Infinity;
    let best_params = mlp.get_flat_params();

    const eval_set = (set) => {
      let mse = 0, sign_ok = 0, sign_tot = 0;
      for (const s of set) {
        const pred = mlp.forward(s.x);
        const err = pred - s.y;
        mse += err * err;
        if (Math.abs(s.y) > 0.1) {
          sign_tot += 1;
          if ((pred >= 0 && s.y >= 0) || (pred < 0 && s.y < 0)) sign_ok += 1;
        }
      }
      return { mse: mse / Math.max(1, set.length), sign_acc: sign_tot > 0 ? sign_ok / sign_tot : 0 };
    };

    for (let ep = 1; ep <= epochs; ep += 1) {
      const cos = 0.5 * (1 + Math.cos((Math.PI * (ep - 1)) / Math.max(1, epochs - 1)));
      const lr = lr_min + (lr_max - lr_min) * cos;
      for (let i = train_set.length - 1; i > 0; i -= 1) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = train_set[i];
        train_set[i] = train_set[j];
        train_set[j] = tmp;
      }
      for (let b = 0; b < train_set.length; b += batch_size) {
        const batch = train_set.slice(b, b + batch_size);
        const res = mlp.train_batch(
          batch.map((s) => s.x),
          batch.map((s) => s.y),
          { lr, weight_decay: 1e-4, adam_state }
        );
        adam_state = res.adam_state;
      }
      const val = eval_set(val_set);
      if (val.mse < best_val_mse) {
        best_val_mse = val.mse;
        best_params = mlp.get_flat_params();
      }
      if (ep === 1 || ep % 6 === 0 || ep === epochs) {
        console.log(`  ep ${ep}/${epochs} | lr=${lr.toFixed(4)} | val_mse=${val.mse.toFixed(4)} | sign_acc=${(val.sign_acc * 100).toFixed(1)}%`);
      }
    }

    mlp.set_flat_params(best_params);
    const final_val = eval_set(val_set);
    const payload = {
      version: 6,
      source: 'expert_iteration_h2_ensemble_v3_v4',
      feature_dim: FEATURE_DIM_V3,
      arch: sizes,
      samples: samples.length,
      val_mse: Number(final_val.mse.toFixed(5)),
      val_sign_acc: Number((final_val.sign_acc * 100).toFixed(2)),
      network: mlp.toJSON(),
    };
    fs.mkdirSync(path.dirname(out_path), { recursive: true });
    fs.writeFileSync(out_path, JSON.stringify(payload), 'utf8');
    const total_s = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(`[NNUE-v6] Salvo em ${out_path} (${mlp.get_flat_params().length} params, val_mse=${payload.val_mse}, sign_acc=${payload.val_sign_acc}%) em ${total_s}s`);
  }

  module.exports = {
    DEFAULT_NNUE_V6_MODEL_PATH,
    distill_nnue_v6,
  };

  if (require.main === module) {
    distill_nnue_v6().catch((err) => {
      console.error(err);
      process.exit(1);
    });
  }
}
