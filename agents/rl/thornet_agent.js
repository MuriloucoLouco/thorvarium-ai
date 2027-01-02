'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const {
  is_native_available,
  v7_sample_k_native,
  run_super_hybrid_v7_native,
} = require('../../engine/native/index.js');
const {
  DEFAULT_WEIGHTS,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
} = require('../search/tactical_eval.js');
const { generate_surgical_tactical_seeds } = require('../search/surgical_seeds.js');
const { classify_regime, allocate_turn_budget } = require('../search/regime_classifier.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');
const { CompactMLP } = require('../hybrid/nn_core.js');

const DEFAULT_V7_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'thornet_v7.json');
const DEFAULT_V7_BC_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'thornet_v7_bc.json');
const DEFAULT_V8_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'thornet_v8_fast.json');
const DEFAULT_V9_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'thornet_v9_medium.json');
const DEFAULT_V10_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'thornet_v10_fast.json');

const THORNET_DEFAULT_LOADOUTS = Object.freeze([
  [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
  ],
]);

function choose_thornet_loadout(equipe, rng, evolved_loadouts = null) {
  if (evolved_loadouts && Array.isArray(evolved_loadouts.pool) && evolved_loadouts.pool.length > 0) {
    return pick_evolved_loadout(evolved_loadouts, equipe, rng);
  }
  const cenario = rng() < 0.55 ? 0 : 1;
  const ships = THORNET_DEFAULT_LOADOUTS[Math.floor(rng() * THORNET_DEFAULT_LOADOUTS.length)].map((s) => ({ ...s }));
  return {
    equipe,
    raca: rng() < 0.5 ? 1 : 2,
    scenario: generate_scenario(cenario, rng),
    ships,
  };
}

const _thornet_cache = new Map();

function load_thornet(json_path = null) {
  const target = json_path || process.env.THORVARIUM_V7_MODEL || DEFAULT_V7_JSON_PATH;
  if (!target || !fs.existsSync(target)) return null;
  const abs = path.resolve(target);
  const st = fs.statSync(abs);
  const cached = _thornet_cache.get(abs);
  if (cached && cached.mtimeMs === st.mtimeMs) return cached.net;

  const meta = JSON.parse(fs.readFileSync(abs, 'utf8'));
  const bin_path = path.join(path.dirname(abs), meta.bin_file);
  if (!fs.existsSync(bin_path)) return null;
  const buf = fs.readFileSync(bin_path);
  const raw_weights = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const c = meta.cfg || {};
  const cfg = Int32Array.from([
    c.d_model || 96,
    c.n_heads || 4,
    c.n_layers || 2,
    c.ff_dim || 256,
    c.coord_dim || 64,
    c.value_bins || 1,
    (meta.version && meta.version >= 10) ? 3 : ((meta.version && meta.version >= 9) ? 2 : ((meta.version && meta.version >= 8) ? 1 : 0)),
  ]);
  const net = { meta, raw_weights, cfg, path: abs };
  _thornet_cache.set(abs, { mtimeMs: st.mtimeMs, net });
  return net;
}

function create_thornet_pure_agent({
  name = 'thornet-v7-pure',
  model_path = null,
  evolved_loadouts = null,
  temp = 0.0,
} = {}) {
  const net = load_thornet(model_path);
  return {
    name,
    paradigm: 'dl-thornet-multimodal-ar-pure',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_thornet_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { seed = 1 } = {}) {
      if (!net || !is_native_available()) return [];
      const k = temp > 1e-4 ? 2 : 1;
      const res = v7_sample_k_native(eng, net.raw_weights, net.cfg, team, k, temp > 1e-4 ? temp : 1.0, seed | 0);
      return res.plans[k - 1] || res.plans[0];
    },
  };
}

function create_thornet_h2_agent({
  name = 'thornet-v7-h2',
  model_path = null,
  weights = DEFAULT_WEIGHTS,
  nnue_payload = null,
  nnue_blend = 0.70,
  v7_value_blend = 0.55,
  h2_weight = 0.35,
  time_budget_ms = 500,
  my_neural_seeds = 8,
  opp_neural_seeds = 6,
  pop_size = 28,
  top_k = 10,
  threads = 1,
  flags = 25, // SH_FLAG_AR_TURN2 | SH_FLAG_COORD_POLISH | SH_FLAG_NASH_COUNTER
  grandmaster_seeds = false,
  formations = false,
  evolved_loadouts = null,
  evolved_weights = null,
} = {}) {
  const net = load_thornet(model_path);
  const nnue_mlp = nnue_payload ? CompactMLP.fromJSON(nnue_payload.network || nnue_payload) : null;
  const nnue_sizes = nnue_mlp ? Int32Array.from(nnue_mlp.sizes) : null;
  const nnue_params = nnue_mlp ? nnue_mlp.get_flat_params() : null;
  const w_eff = evolved_weights || weights;

  return {
    name,
    paradigm: 'super-hybrid-thornet-h2-nash',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_thornet_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { seed = 1, rng, time_budget_ms: turn_budget } = {}) {
      if (!net || !is_native_available()) return [];
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const base_budget = turn_budget || time_budget_ms;
      const regime = classify_regime(eng, team);
      const budget_ms = allocate_turn_budget(base_budget, regime);

      const no_net = my_neural_seeds === 0; const k_my = Math.max(2, my_neural_seeds);
      const k_opp = Math.max(2, opp_neural_seeds);
      const my_net = v7_sample_k_native(eng, net.raw_weights, net.cfg, team, k_my, 1.0, (seed * 31 + 7) | 0);
      const opp_net = v7_sample_k_native(eng, net.raw_weights, net.cfg, enemy_team, k_opp, 1.0, (seed * 37 + 13) | 0);

      const my_heur = generate_candidates(eng, team, 12, r);
      const opp_heur = generate_candidates(eng, enemy_team, 10, r);
      const my_surg = generate_surgical_tactical_seeds(eng, team, { grandmaster: grandmaster_seeds, formations });
      const opp_surg = generate_surgical_tactical_seeds(eng, enemy_team, { grandmaster: grandmaster_seeds, formations });

      const my_seeds = [...(no_net ? [] : my_net.plans), ...my_surg, ...my_heur];
      const opp_seeds = [...(no_net ? [] : opp_net.plans), ...opp_surg, ...opp_heur];

      const res = run_super_hybrid_v7_native({
        eng,
        my_seeds,
        opp_seeds,
        weights: w_eff,
        nn_sizes: nnue_sizes,
        nn_params: nnue_params,
        nn_blend: nnue_mlp ? nnue_blend : 0,
        v7_weights: net.raw_weights,
        v7_cfg: net.cfg,
        as_value_blend: v7_value_blend,
        h2_weight,
        team,
        time_budget_ms: budget_ms,
        seed: (seed * 131 + eng.round * 17) | 0,
        pop_size,
        top_k,
        threads,
        flags,
      });

      const { row_strategy } = solve_nash_regret_matching(res.matrix, 400);
      const chosen_idx = sample_distribution(row_strategy, r);
      return res.plans[chosen_idx] || res.plans[0];
    },
  };
}

module.exports = {
  DEFAULT_V7_JSON_PATH,
  DEFAULT_V7_BC_JSON_PATH,
  DEFAULT_V8_JSON_PATH,
  DEFAULT_V9_JSON_PATH,
  DEFAULT_V10_JSON_PATH,
  load_thornet,
  load_v7_net: load_thornet,
  create_thornet_pure_agent,
  create_thornet_h2_agent,
  create_v7_pure_agent: create_thornet_pure_agent,
  create_v7_h2_agent: create_thornet_h2_agent,
};
