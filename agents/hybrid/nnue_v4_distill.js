'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { is_native_available, alphastar_forward_native } = require('../../engine/native/index.js');
const { load_alphastar_net, encode_obs_12x16, decode_alphastar_plan } = require('../rl/alphastar_net.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');
const { FEATURE_DIM_V3, extract_state_features_v3, CompactMLP } = require('./nn_core.js');
const { DEFAULT_LOADOUTS_MODEL_PATH } = require('../evolution/loadout_coevo.js');

const DEFAULT_NNUE_V4_MODEL_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'nnue_v4.json');
const DEFAULT_NNUE_V4_ARCH = [FEATURE_DIM_V3, 128, 64, 1];

const DIVERSE_LOADOUTS = [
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
      { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
  {
    cenario: 0,
    ships: [
      { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    ],
  },
  {
    cenario: 1,
    ships: [
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
];

function choose_distill_loadout(equipe, rng, evolved) {
  if (evolved && rng() < 0.72) {
    return pick_evolved_loadout(evolved, equipe, rng);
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
  const { seeds, evolved_loadouts } = workerData;
  const net = load_alphastar_net();
  const use_cpp = is_native_available() && net && net.raw_weights;
  const samples = [];

  for (const seed of seeds) {
    const rng = mulberry32(seed);
    const eng = new BattleEngine();
    eng.set_choices(1, choose_distill_loadout(1, rng, evolved_loadouts));
    eng.set_choices(2, choose_distill_loadout(2, rng, evolved_loadouts));

    // Vary temperature per game so we cover both sharp meta lines and off-policy tactical states
    const temp = rng() < 0.4 ? 0.25 : rng() < 0.8 ? 0.55 : 0.9;
    const traj = [];

    for (let t = 0; t < 26 && !eng.outcome; t += 1) {
      const f1 = use_cpp ? alphastar_forward_native(eng, net.raw_weights, 1) : net.forward(encode_obs_12x16(eng, 1));
      const f2 = use_cpp ? alphastar_forward_native(eng, net.raw_weights, 2) : net.forward(encode_obs_12x16(eng, 2));

      if (t >= 1) {
        const v_as_1 = 0.5 * (f1.value - f2.value);
        traj.push({
          f1: Array.from(extract_state_features_v3(eng, 1)),
          f2: Array.from(extract_state_features_v3(eng, 2)),
          v_as_1,
        });
      }

      const m1 = decode_alphastar_plan(eng, 1, f1, { temp, rng });
      const m2 = decode_alphastar_plan(eng, 2, f2, { temp, rng });
      eng.resolve_turn(m1, m2);
    }

    const z1 = eng.outcome === 'team1' ? 1.0 : eng.outcome === 'team2' ? -1.0 : 0.0;
    for (const step of traj) {
      const y1 = 0.45 * z1 + 0.55 * Math.tanh(step.v_as_1 * 0.65);
      samples.push({ x: step.f1, y: y1 });
      samples.push({ x: step.f2, y: -y1 });
    }
  }
  parentPort.postMessage(samples);
} else {
  async function distill_nnue_v4({
    num_games = 2400,
    epochs = 28,
    batch_size = 128,
    lr_max = 0.003,
    lr_min = 0.0002,
    sizes = DEFAULT_NNUE_V4_ARCH,
    workers = Math.min(os.cpus().length, 16),
    seed = 42001,
    out_path = DEFAULT_NNUE_V4_MODEL_PATH,
  } = {}) {
    const t0 = performance.now();
    const evolved_loadouts = fs.existsSync(DEFAULT_LOADOUTS_MODEL_PATH)
      ? JSON.parse(fs.readFileSync(DEFAULT_LOADOUTS_MODEL_PATH, 'utf8'))
      : null;

    const buckets = Array.from({ length: workers }, () => []);
    for (let i = 0; i < num_games; i += 1) buckets[i % workers].push(seed + i * 13);

    const batches = await Promise.all(
      buckets.map(
        (seeds) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, { workerData: { seeds, evolved_loadouts } });
            w.on('message', resolve);
            w.on('error', reject);
          })
      )
    );

    const raw = batches.flat();
    const t_col = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(`[NNUE-v4 Distill] Collected ${raw.length} AlphaStar-labeled states from ${num_games} games in ${t_col}s`);

    const rng = mulberry32(seed + 7);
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
    let last_val = { mse: 1, sign_acc: 0 };

    for (let ep = 1; ep <= epochs; ep += 1) {
      const prog = (ep - 1) / Math.max(1, epochs - 1);
      const lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + Math.cos(Math.PI * prog));

      for (let i = train_set.length - 1; i > 0; i -= 1) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = train_set[i];
        train_set[i] = train_set[j];
        train_set[j] = tmp;
      }

      let loss_sum = 0;
      let batches_n = 0;
      for (let start = 0; start < train_set.length; start += batch_size) {
        const batch = train_set.slice(start, start + batch_size);
        const res = mlp.train_batch(
          batch.map((s) => s.x),
          batch.map((s) => s.y),
          { lr, weight_decay: 1e-4, adam_state }
        );
        adam_state = res.adam_state;
        loss_sum += res.mse;
        batches_n += 1;
      }

      let v_mse = 0;
      let v_sign = 0;
      for (const s of val_set) {
        const pred = mlp.forward(s.x);
        const err = pred - s.y;
        v_mse += err * err;
        if ((pred >= 0 && s.y >= 0) || (pred < 0 && s.y < 0)) v_sign += 1;
      }
      last_val = {
        mse: v_mse / Math.max(1, val_set.length),
        sign_acc: v_sign / Math.max(1, val_set.length),
      };
      if (last_val.mse < best_val_mse) {
        best_val_mse = last_val.mse;
        best_params = mlp.get_flat_params();
      }

      if (ep === 1 || ep % 7 === 0 || ep === epochs) {
        console.log(
          `  [ep ${String(ep).padStart(2)}/${epochs}] lr=${lr.toFixed(5)} train_mse=${(loss_sum / Math.max(1, batches_n)).toFixed(5)} ` +
            `val_mse=${last_val.mse.toFixed(5)} sign_acc=${(last_val.sign_acc * 100).toFixed(1)}%`
        );
      }
    }
    mlp.set_flat_params(best_params);

    const elapsed_sec = Number(((performance.now() - t0) / 1000).toFixed(2));
    const payload = {
      algorithm: 'nnue-v4-alphastar-distilled',
      feature_dim: FEATURE_DIM_V3,
      arch: sizes,
      params: mlp.param_count(),
      games: num_games,
      samples: samples.length,
      val_mse: Number(last_val.mse.toFixed(6)),
      val_sign_acc: Number(last_val.sign_acc.toFixed(4)),
      elapsed_sec,
      network: mlp.toJSON(),
    };
    fs.mkdirSync(path.dirname(out_path), { recursive: true });
    fs.writeFileSync(out_path, JSON.stringify(payload));
    console.log(`[NNUE-v4 Distill] Saved ${out_path} (${mlp.param_count()} params, val_mse=${payload.val_mse}, sign_acc=${(payload.val_sign_acc * 100).toFixed(1)}%, total=${elapsed_sec}s)`);
    return payload;
  }

  if (require.main === module) {
    distill_nnue_v4().catch((err) => {
      console.error(err);
      process.exit(1);
    });
  }
}

module.exports = { DEFAULT_NNUE_V4_MODEL_PATH };
