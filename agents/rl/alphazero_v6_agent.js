'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const {
  is_native_available,
  v6_sample_k_native,
  v6_predict_q_matrix_native,
  run_super_hybrid_v6_native,
  run_super_hybrid_alphastar_native,
  alphastar_forward_native,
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
const { load_alphastar_net, decode_alphastar_plan, DEFAULT_ALPHASTAR_JSON_PATH } = require('./alphastar_net.js');

const DEFAULT_V6_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'alphazero_v6.json');
const DEFAULT_V6_FAST_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'alphazero_v6_fast.json');

const V6_DEFAULT_LOADOUTS = Object.freeze([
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

function choose_v6_loadout(equipe, rng, evolved_loadouts = null) {
  if (evolved_loadouts && Array.isArray(evolved_loadouts.pool) && evolved_loadouts.pool.length > 0) {
    return pick_evolved_loadout(evolved_loadouts, equipe, rng);
  }
  const cenario = rng() < 0.55 ? 0 : 1;
  const ships = V6_DEFAULT_LOADOUTS[Math.floor(rng() * V6_DEFAULT_LOADOUTS.length)].map((s) => ({ ...s }));
  return {
    equipe,
    raca: rng() < 0.5 ? 1 : 2,
    scenario: generate_scenario(cenario, rng),
    ships,
  };
}

const _v6_cache = new Map();

function load_v6_net(json_path = null) {
  const target = json_path || process.env.THORVARIUM_V6_MODEL || DEFAULT_V6_JSON_PATH;
  if (!target || !fs.existsSync(target)) return null;
  const abs = path.resolve(target);
  const st = fs.statSync(abs);
  const cached = _v6_cache.get(abs);
  if (cached && cached.mtimeMs === st.mtimeMs) return cached.net;

  const meta = JSON.parse(fs.readFileSync(abs, 'utf8'));
  const bin_path = path.join(path.dirname(abs), meta.bin_file);
  if (!fs.existsSync(bin_path)) return null;
  const buf = fs.readFileSync(bin_path);
  const raw_weights = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const ff_hidden = meta.tensors && meta.tensors['blocks.0.w_gate.weight']
    ? meta.tensors['blocks.0.w_gate.weight'].shape[0]
    : Math.round((meta.d_model * 2.5) / 32) * 32;
  const cfg = Int32Array.from([
    meta.d_model || 224,
    meta.n_heads || 7,
    meta.n_layers || 6,
    ff_hidden,
    meta.value_bins || 51,
    meta.q_dim || 96,
  ]);
  const net = { meta, raw_weights, cfg, path: abs };
  _v6_cache.set(abs, { mtimeMs: st.mtimeMs, net });
  return net;
}

/**
 * AlphaZero v6 Pure: executa ThorvariumV6Net (Pre-RMSNorm + SwiGLU + Coordinação AR)
 * diretamente em C++ AVX2 (~0.8 ms/turno, sem busca).
 */
function create_v6_pure_agent({
  name = 'alphazero-v6-pure',
  model_path = null,
  evolved_loadouts = null,
  temp = 0.0,
} = {}) {
  const net = load_v6_net(model_path);
  return {
    name,
    paradigm: 'dl-alphazero-v6-transformer-pure',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_v6_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { seed = 1, rng } = {}) {
      if (!net || !is_native_available()) return [];
      const k = temp > 1e-4 ? 2 : 1;
      const res = v6_sample_k_native(eng, net.raw_weights, net.cfg, team, k, temp > 1e-4 ? temp : 1.0, seed | 0);
      return res.plans[k - 1] || res.plans[0];
    },
  };
}

/**
 * AlphaZero v6 Q-Search: amostra K planos próprios e M planos do oponente via política AR,
 * avalia toda a matriz K x M em 1 único forward do Crítico Bilinear Q(s, a_my, a_opp),
 * e escolhe via equilíbrio de Nash (Regret Matching) em ~2 ms/turno.
 */
function create_v6_qsearch_agent({
  name = 'alphazero-v6-qsearch',
  model_path = null,
  evolved_loadouts = null,
  k_my = 8,
  m_opp = 8,
  temp = 1.0,
  regret_iters = 250,
} = {}) {
  const net = load_v6_net(model_path);
  return {
    name,
    paradigm: 'alphazero-v6-bilinear-q-nash',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_v6_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      if (!net || !is_native_available()) return [];
      const enemy_team = team === 1 ? 2 : 1;
      const my_res = v6_sample_k_native(eng, net.raw_weights, net.cfg, team, k_my, temp, seed | 0);
      const opp_res = v6_sample_k_native(eng, net.raw_weights, net.cfg, enemy_team, m_opp, temp, ((seed | 0) * 31 + 17) | 0);
      const q_mat = v6_predict_q_matrix_native(
        net.raw_weights,
        net.cfg,
        my_res.pooled,
        my_res.actions,
        k_my,
        opp_res.actions,
        m_opp
      );
      const { row_strategy } = solve_nash_regret_matching(q_mat, regret_iters);
      const idx = sample_distribution(row_strategy, r);
      return my_res.plans[idx] || my_res.plans[0];
    },
  };
}

/**
 * AlphaZero v6 Super-Hybrid: motor C++ SuperHybrid (Stage-1 Coord Polish + Exact Nash Counter +
 * Surgical Seeds + Stage-2 H=2 Nash Pruned Search) alimentado pela ThorvariumV6Net (HL-Gauss Value + AR Policy).
 */
function create_v6_super_hybrid_agent({
  name = 'alphazero-v6-super',
  model_path = null,
  model_path_2 = null,
  ens_blend = 0.0,
  nnue_model_path = null,
  nn_blend = 0.35,
  as_value_blend = 0.50,
  h2_weight = 0.35,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  my_neural_seeds = 8,
  opp_neural_seeds = 6,
  pop_size = 28,
  top_k = 8,
  regret_iters = 300,
  threads = 1,
  flags = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4),
  use_tactical_seeds = true,
  use_regime = true,
  adaptive_time = true,
} = {}) {
  const net = load_v6_net(model_path);
  const net2 = model_path_2 && ens_blend > 0 ? load_alphastar_net(model_path_2) : null;
  let nn_sizes = null;
  let nn_params = null;
  if (nn_blend > 0 && nnue_model_path && fs.existsSync(nnue_model_path)) {
    const data = JSON.parse(fs.readFileSync(nnue_model_path, 'utf8'));
    const mlp = CompactMLP.fromJSON(data.network || data);
    nn_sizes = mlp.sizes;
    nn_params = mlp.get_flat_params();
  }

  return {
    name,
    paradigm: 'alphazero-v6-super-hybrid-cpp',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_v6_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { time_budget_ms = 500, match_budget_remaining_ms = null, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      if (!net || !is_native_available()) {
        return generate_candidates(eng, team, 1, r, weights)[0];
      }

      const regime_info = use_regime
        ? classify_regime(eng, team, weights)
        : { weights, h2_mult: 1.0, criticality: 1.0, obvious_blowout: false };
      const eff_budget = adaptive_time
        ? allocate_turn_budget(time_budget_ms, eng, regime_info, match_budget_remaining_ms)
        : time_budget_ms;

      const t0 = performance.now();
      const my_res = v6_sample_k_native(eng, net.raw_weights, net.cfg, team, my_neural_seeds, 1.0, seed | 0);
      const opp_res = v6_sample_k_native(
        eng,
        net.raw_weights,
        net.cfg,
        enemy_team,
        opp_neural_seeds,
        1.0,
        ((seed | 0) * 31 + 17) | 0
      );

      const my_heur = generate_candidates(eng, team, 4, r, regime_info.weights);
      const opp_heur = generate_candidates(eng, enemy_team, 3, r, DEFAULT_WEIGHTS);
      const my_surg = use_tactical_seeds ? generate_surgical_tactical_seeds(eng, team, r) : [];
      const opp_surg = use_tactical_seeds ? generate_surgical_tactical_seeds(eng, enemy_team, r).slice(0, 2) : [];

      const my_seeds = [...my_res.plans, ...my_surg, ...my_heur];
      const opp_seeds = [...opp_res.plans, ...opp_surg, ...opp_heur];

      const elapsed = performance.now() - t0;
      const search_budget = Math.max(20, eff_budget - elapsed);
      const eff_h2 = Math.min(0.60, h2_weight * (regime_info.h2_mult || 1.0));

      const res = run_super_hybrid_v6_native({
        eng,
        my_seeds,
        opp_seeds,
        weights: regime_info.weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        v6_weights: net.raw_weights,
        v6_cfg: net.cfg,
        as_weights_2: net2 ? net2.raw_weights : null,
        ens_blend: net2 ? ens_blend : 0.0,
        as_value_blend,
        h2_weight: eff_h2,
        team,
        time_budget_ms: search_budget,
        seed,
        pop_size,
        top_k,
        threads,
        flags,
      });

      if (!res.plans || res.plans.length === 0) return my_seeds[0];
      if (res.plans.length === 1) return res.plans[0];
      const { row_strategy } = solve_nash_regret_matching(res.matrix, regret_iters);
      const chosen_idx = sample_distribution(row_strategy, r);
      return res.plans[chosen_idx] || res.plans[0];
    },
  };
}

/**
 * AlphaZero v6 Dual-Brain:
 *   - Raiz (1 eval = ~1 ms): usa o Professor grande (`alphazero_v6.json`, 3.73M) para seeds neurais fortes.
 *   - Árvore de 500ms+: usa um modelo rápido (`alphazero_v6_fast.json` se existir, ou `v5` 0.165 ms/eval)
 *     para rodar busca H=2/H=3 profunda em CPU sem penalidade de latência.
 */
function create_v6_dual_brain_agent({
  name = 'alphazero-v6-dual',
  root_model_path = null,
  tree_model_path = null,
  nnue_model_path = null,
  nn_blend = 0.45,
  as_value_blend = 0.35,
  h2_weight = 0.32,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  my_neural_seeds = 8,
  opp_neural_seeds = 6,
  pop_size = 28,
  top_k = 8,
  regret_iters = 300,
  threads = 1,
  flags = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4),
  use_tactical_seeds = true,
  use_regime = true,
  adaptive_time = true,
} = {}) {
  const resolved_root_path = root_model_path || process.env.THORVARIUM_V6_MODEL || DEFAULT_V6_JSON_PATH;
  let root_is_v6 = true;
  let root_net = null;
  let root_as = null;
  if (resolved_root_path && fs.existsSync(resolved_root_path)) {
    const rmeta = JSON.parse(fs.readFileSync(resolved_root_path, 'utf8'));
    if (Number(rmeta.version) === 6) {
      root_is_v6 = true;
      root_net = load_v6_net(resolved_root_path);
    } else {
      root_is_v6 = false;
      root_as = load_alphastar_net(resolved_root_path);
    }
  }
  const resolved_tree_path =
    tree_model_path ||
    (fs.existsSync(DEFAULT_V6_FAST_JSON_PATH) ? DEFAULT_V6_FAST_JSON_PATH : DEFAULT_ALPHASTAR_JSON_PATH);
  let tree_is_v6 = false;
  let tree_v6 = null;
  let tree_as = null;
  if (resolved_tree_path && fs.existsSync(resolved_tree_path)) {
    const meta = JSON.parse(fs.readFileSync(resolved_tree_path, 'utf8'));
    if (Number(meta.version) === 6) {
      tree_is_v6 = true;
      tree_v6 = load_v6_net(resolved_tree_path);
    } else {
      tree_as = load_alphastar_net(resolved_tree_path);
    }
  }

  let nn_sizes = null;
  let nn_params = null;
  if (nn_blend > 0 && nnue_model_path && fs.existsSync(nnue_model_path)) {
    const data = JSON.parse(fs.readFileSync(nnue_model_path, 'utf8'));
    const mlp = CompactMLP.fromJSON(data.network || data);
    nn_sizes = mlp.sizes;
    nn_params = mlp.get_flat_params();
  }

  return {
    name,
    paradigm: tree_is_v6 ? 'alphazero-v6-dual-v6fast' : 'alphazero-v6-dual-v5tree',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_v6_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { time_budget_ms = 500, match_budget_remaining_ms = null, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      if ((!root_net && !root_as) || !is_native_available()) {
        return generate_candidates(eng, team, 1, r, weights)[0];
      }

      const regime_info = use_regime
        ? classify_regime(eng, team, weights)
        : { weights, h2_mult: 1.0, criticality: 1.0, obvious_blowout: false };
      const eff_budget = adaptive_time
        ? allocate_turn_budget(time_budget_ms, eng, regime_info, match_budget_remaining_ms)
        : time_budget_ms;

      const t0 = performance.now();
      let my_neural_plans;
      let opp_neural_plans;
      if (root_is_v6 && root_net) {
        const my_res = v6_sample_k_native(eng, root_net.raw_weights, root_net.cfg, team, my_neural_seeds, 1.0, seed | 0);
        const opp_res = v6_sample_k_native(
          eng,
          root_net.raw_weights,
          root_net.cfg,
          enemy_team,
          opp_neural_seeds,
          1.0,
          ((seed | 0) * 31 + 17) | 0
        );
        my_neural_plans = my_res.plans;
        opp_neural_plans = opp_res.plans;
      } else {
        const sample_as = (tm, cnt) => {
          const fwd = alphastar_forward_native(eng, root_as.raw_weights, tm);
          const out = [decode_alphastar_plan(eng, tm, fwd, { temp: 0.0, rng: null, net: root_as })];
          for (let i = 1; i < cnt; i += 1) {
            out.push(decode_alphastar_plan(eng, tm, fwd, { temp: i <= 3 ? 0.65 : 1.0, rng: r, net: root_as }));
          }
          return out;
        };
        my_neural_plans = sample_as(team, my_neural_seeds);
        opp_neural_plans = sample_as(enemy_team, opp_neural_seeds);
      }

      const my_heur = generate_candidates(eng, team, 4, r, regime_info.weights);
      const opp_heur = generate_candidates(eng, enemy_team, 3, r, DEFAULT_WEIGHTS);
      const my_surg = use_tactical_seeds ? generate_surgical_tactical_seeds(eng, team, r) : [];
      const opp_surg = use_tactical_seeds ? generate_surgical_tactical_seeds(eng, enemy_team, r).slice(0, 2) : [];

      const my_seeds = [...my_neural_plans, ...my_surg, ...my_heur];
      const opp_seeds = [...opp_neural_plans, ...opp_surg, ...opp_heur];

      const elapsed = performance.now() - t0;
      const search_budget = Math.max(20, eff_budget - elapsed);
      const eff_h2 = Math.min(0.60, h2_weight * (regime_info.h2_mult || 1.0));

      const common = {
        eng,
        my_seeds,
        opp_seeds,
        weights: regime_info.weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        as_value_blend,
        h2_weight: eff_h2,
        team,
        time_budget_ms: search_budget,
        seed,
        pop_size,
        top_k,
        threads,
        flags,
      };

      const res = tree_is_v6 && tree_v6
        ? run_super_hybrid_v6_native({ ...common, v6_weights: tree_v6.raw_weights, v6_cfg: tree_v6.cfg })
        : run_super_hybrid_alphastar_native({ ...common, as_weights: tree_as.raw_weights });

      if (!res.plans || res.plans.length === 0) return my_seeds[0];
      if (res.plans.length === 1) return res.plans[0];
      const { row_strategy } = solve_nash_regret_matching(res.matrix, regret_iters);
      const chosen_idx = sample_distribution(row_strategy, r);
      return res.plans[chosen_idx] || res.plans[0];
    },
  };
}

module.exports = {
  DEFAULT_V6_JSON_PATH,
  DEFAULT_V6_FAST_JSON_PATH,
  load_v6_net,
  create_v6_pure_agent,
  create_v6_qsearch_agent,
  create_v6_super_hybrid_agent,
  create_v6_dual_brain_agent,
};
