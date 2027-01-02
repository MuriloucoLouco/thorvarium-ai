'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { mulberry32 } = require('../../engine/js/index.js');
const {
  is_native_available,
  v7_sample_k_native,
  run_super_hybrid_v7_native,
} = require('../../engine/native/index.js');
const {
  DEFAULT_WEIGHTS,
  generate_candidates,
  solve_nash_regret_matching,
  solve_pikl_hedge,
  sample_distribution,
} = require('../search/tactical_eval.js');
const { generate_surgical_tactical_seeds } = require('../search/surgical_seeds.js');
const { classify_regime, allocate_turn_budget } = require('../search/regime_classifier.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');
const { CompactMLP } = require('../hybrid/nn_core.js');

const DEFAULT_THORSTRAT_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'thorstrat.json');
const DEFAULT_THORSTRAT_NNUE_PATH = path.join(__dirname, '..', '..', 'models', 'nnue_thorstrat.json');
const _cache = new Map();

function load_thorstrat(json_path = null) {
  const target = json_path || process.env.THORVARIUM_THORSTRAT_MODEL || DEFAULT_THORSTRAT_JSON_PATH;
  if (!target || !fs.existsSync(target)) return null;
  const abs = path.resolve(target);
  const st = fs.statSync(abs);
  const cached = _cache.get(abs);
  if (cached && cached.mtimeMs === st.mtimeMs) return cached.net;

  const meta = JSON.parse(fs.readFileSync(abs, 'utf8'));
  const bin_path = path.join(path.dirname(abs), meta.bin_file);
  if (!fs.existsSync(bin_path)) return null;
  const buf = fs.readFileSync(bin_path);
  const raw_weights = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const c = meta.cfg || {};
  // cfg[6] = 4 enables strat_mode (12x28 + 12-ch edge + key-padding + plan head + GRUCell h_strat)
  const cfg = Int32Array.from([
    c.d_model || 96,
    c.n_heads || 4,
    c.n_layers || 2,
    c.ff_dim || 256,
    c.coord_dim || 64,
    c.value_bins || 51,
    4,
  ]);
  const net = { meta, raw_weights, cfg, path: abs, d_model: cfg[0] };
  _cache.set(abs, { mtimeMs: st.mtimeMs, net });
  return net;
}

/**
 * Pure ThorStrat agent (~0.5 ms/turn, zero search).
 * Maintains cross-turn recurrent strategic memory h_strat per team, auto-resetting on new games.
 */
function create_thorstrat_pure_agent({
  name = 'thorstrat-pure',
  model_path = null,
  evolved_loadouts = null,
  temp = 0.0,
} = {}) {
  const net = load_thorstrat(model_path);
  const stateByTeam = { 1: { h: null, lastRound: -1 }, 2: { h: null, lastRound: -1 } };

  return {
    name,
    paradigm: 'dl-thorstrat-recurrent-ppo-pure',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      if (evolved_loadouts && Array.isArray(evolved_loadouts.pool) && evolved_loadouts.pool.length > 0) {
        return pick_evolved_loadout(evolved_loadouts, equipe, r);
      }
      return { equipe, raca: 1, ships: [] };
    },
    plan_turn(eng, team, { seed = 1 } = {}) {
      if (!net || !is_native_available()) return [];
      const st = stateByTeam[team] || (stateByTeam[team] = { h: null, lastRound: -1 });
      const rnd = eng.round || 1;
      if (rnd <= 1 || rnd <= st.lastRound) {
        st.h = new Float32Array(net.d_model);
      }
      const k = temp > 1e-4 ? 2 : 1;
      const res = v7_sample_k_native(
        eng, net.raw_weights, net.cfg, team, k, temp > 1e-4 ? temp : 1.0, seed | 0, st.h,
      );
      if (res.h_next) st.h = res.h_next;
      st.lastRound = rnd;
      return res.plans[k - 1] || res.plans[0];
    },
  };
}

/**
 * Aligned ThorStrat + Double Oracle Search agent (X ms budget).
 * Uses ThorStrat (with recurrent h_strat) for root strategic proposals,
 * fast Stage-1 + Double Oracle + nnue_thorstrat/nnue_v10 (skipping slow Stage-2A transformer calls),
 * and KL-prior-regularized Nash equilibrium (prior_tau) so search fixes tactical blunders
 * without overriding ThorStrat's long-term strategic plans.
 */
function create_thorstrat_do_agent({
  name = 'thorstrat-do',
  model_path = null,
  weights = DEFAULT_WEIGHTS,
  nnue_payload = null,
  nnue_blend = 0.70,
  prior_lambda = 0.08,
  time_budget_ms = 100,
  pop_size = 24,
  top_k = 10,
  my_neural_seeds = 8,
  opp_neural_seeds = 6,
  threads = 1,
  evolved_loadouts = null,
  evolved_weights = null,
} = {}) {
  const net = load_thorstrat(model_path);
  const nnue_mlp = nnue_payload ? CompactMLP.fromJSON(nnue_payload.network || nnue_payload) : null;
  const nnue_sizes = nnue_mlp ? Int32Array.from(nnue_mlp.sizes) : null;
  const nnue_params = nnue_mlp ? nnue_mlp.get_flat_params() : null;
  const w_eff = evolved_weights || weights;
  const stateByTeam = { 1: { h: null, lastRound: -1 }, 2: { h: null, lastRound: -1 } };

  return {
    name,
    paradigm: 'thorstrat-aligned-do-kl-nash',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return pick_evolved_loadout(evolved_loadouts, equipe, r);
    },
    plan_turn(eng, team, { seed = 1, rng, time_budget_ms: turn_budget } = {}) {
      if (!net || !is_native_available()) return [];
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const base_budget = turn_budget || time_budget_ms;
      const regime = classify_regime(eng, team);
      const budget_ms = allocate_turn_budget(base_budget, regime);

      const st = stateByTeam[team] || (stateByTeam[team] = { h: null, lastRound: -1 });
      const rnd = eng.round || 1;
      if (rnd <= 1 || rnd <= st.lastRound) {
        st.h = new Float32Array(net.d_model);
      }

      const my_res = v7_sample_k_native(eng, net.raw_weights, net.cfg, team, my_neural_seeds, 1.0, (seed * 31 + 7) | 0, st.h);
      if (my_res.h_next) st.h = my_res.h_next;
      st.lastRound = rnd;

      const opp_res = v7_sample_k_native(eng, net.raw_weights, net.cfg, enemy_team, opp_neural_seeds, 1.0, (seed * 37 + 13) | 0, null);
      const my_seeds = [...my_res.plans, ...generate_surgical_tactical_seeds(eng, team, { grandmaster: true, formations: true })];
      const opp_seeds = [...opp_res.plans, ...generate_candidates(eng, enemy_team, { seed: seed + 19, max_candidates: 6 })];

      const sh = run_super_hybrid_v7_native({
        eng,
        my_seeds,
        opp_seeds,
        weights: w_eff,
        nn_sizes: nnue_sizes,
        nn_params: nnue_params,
        nn_blend: nnue_sizes ? nnue_blend : 0,
        v7_weights: net.raw_weights,
        v7_cfg: net.cfg,
        as_value_blend: 0.0,
        h2_weight: 0.0,
        budget_ms,
        seed: seed | 0,
        pop_size,
        top_k,
        threads,
        flags: 25,
        team,
      });

      if (!sh.plans.length) return my_res.plans[0];
      let strat;
      if (prior_lambda > 1e-6 && typeof solve_pikl_hedge === 'function') {
        const K = sh.plans.length;
        const prior = new Array(K).fill(0.5 / K);
        prior[0] += 0.30;
        if (K > 1) prior[1] += 0.20;
        const sumP = prior.reduce((a, b) => a + b, 0);
        for (let i = 0; i < K; i += 1) prior[i] /= sumP;
        const nash = solve_pikl_hedge(sh.matrix, prior, null, { lambda: prior_lambda, iterations: 300 });
        strat = nash.row_strategy;
      } else {
        strat = solve_nash_regret_matching(sh.matrix, 300).row_strategy;
      }
      const chosen = sample_distribution(strat, r);
      return sh.plans[chosen] || sh.plans[0];
    },
  };
}

module.exports = {
  DEFAULT_THORSTRAT_JSON_PATH,
  DEFAULT_THORSTRAT_NNUE_PATH,
  load_thorstrat,
  create_thorstrat_pure_agent,
  create_thorstrat_do_agent,
};
