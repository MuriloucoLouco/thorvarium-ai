'use strict';

const fs = require('node:fs');
const { WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const {
  is_native_available,
  run_double_oracle_native,
  run_double_oracle_alphastar_native,
  run_super_hybrid_alphastar_native,
  run_sm_mcts_alphastar_native,
  alphastar_forward_native,
  set_fast_rollout_policy_native,
  set_stage2_nnue_native,
} = require('../../engine/native/index.js');
const {
  DEFAULT_WEIGHTS,
  generate_candidates,
  solve_nash_regret_matching,
  solve_pikl_hedge,
  sample_distribution,
} = require('../search/tactical_eval.js');
const { classify_regime, allocate_turn_budget } = require('../search/regime_classifier.js');
const { OnlineOpponentModel } = require('../search/opponent_model.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');
const { CompactMLP } = require('../hybrid/nn_core.js');

// Composições de alto DPS nas quais ThorvariumAlphaStarNet v2 foi treinado (1,18M jogos)
const ALPHASTAR_LOADOUTS = Object.freeze([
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

function choose_alphastar_loadout(equipe, rng, evolved_loadouts = null) {
  if (evolved_loadouts && Array.isArray(evolved_loadouts.pool) && evolved_loadouts.pool.length > 0) {
    return pick_evolved_loadout(evolved_loadouts, equipe, rng);
  }
  const cenario = rng() < 0.55 ? 0 : 1;
  const ships = ALPHASTAR_LOADOUTS[Math.floor(rng() * ALPHASTAR_LOADOUTS.length)].map((s) => ({ ...s }));
  return {
    equipe,
    raca: rng() < 0.5 ? 1 : 2,
    scenario: generate_scenario(cenario, rng),
    ships,
  };
}
const {
  DEFAULT_ALPHASTAR_JSON_PATH,
  load_alphastar_net,
  encode_obs,
  decode_alphastar_plan,
} = require('./alphastar_net.js');

function fast_alphastar_forward(eng, team, net) {
  if (is_native_available() && net && net.raw_weights) {
    const out = alphastar_forward_native(eng, net.raw_weights, team);
    if (out) return out;
  }
  return net.forward(encode_obs(eng, team, net.in_dim || 16));
}

function sample_alphastar_seeds(eng, team, net, count, rng) {
  if (!net || count <= 0) return [];
  const fwd = fast_alphastar_forward(eng, team, net);
  const plans = [];
  // Semente 0: saída greedy (argmax) da rede AlphaStar (já coordenada em v4)
  plans.push(decode_alphastar_plan(eng, team, fwd, { temp: 0.0, rng: null, net }));
  for (let i = 1; i < count; i += 1) {
    const temp = i <= 3 ? 0.65 : 1.0;
    plans.push(decode_alphastar_plan(eng, team, fwd, { temp, rng, net }));
  }
  return plans;
}

/**
 * Agente AlphaStar-Pure: executa o Transformer Entity Self-Attention v2 (treinado em GPU via Self-Play League)
 * diretamente (~0.28 ms/turno em C++ ou ~8 ms em JS puro, sem busca).
 */
function create_alphastar_pure_agent({
  name = 'alphastar-pure',
  model_path = DEFAULT_ALPHASTAR_JSON_PATH,
  evolved_loadouts = null,
  temp = 0.0,
} = {}) {
  const net = load_alphastar_net(model_path);
  return {
    name,
    paradigm: 'dl-alphastar-transformer-pure',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_alphastar_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      if (!net) return [];
      const fwd = fast_alphastar_forward(eng, team, net);
      return decode_alphastar_plan(eng, team, fwd, { temp, rng: temp > 0 ? r : null, net });
    },
  };
}

/**
 * Agente AlphaStar-Search (Híbrido AlphaZero):
 * Usa o Transformer Self-Play v2 (424k params) como prior para gerar sementes próprias e do oponente
 * (com os 9 modos de mira preditiva) + busca exata Double Oracle C++17 + NNUE v3 + Nash!
 */
function create_alphastar_search_agent({
  name = 'alphastar-search',
  model_path = DEFAULT_ALPHASTAR_JSON_PATH,
  nnue_model_path = null,
  nn_blend = 0.45,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  my_neural_seeds = 8,
  opp_neural_seeds = 5,
  pop_size = 22,
  top_k = 6,
  regret_iters = 200,
  threads = 1,
} = {}) {
  const net = load_alphastar_net(model_path);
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
    paradigm: 'hybrid-alphastar-transformer-cpp-double-oracle',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_alphastar_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { time_budget_ms = 80, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;

      const t0 = performance.now();
      const my_neural = sample_alphastar_seeds(eng, team, net, my_neural_seeds, r);
      const opp_neural = sample_alphastar_seeds(eng, enemy_team, net, opp_neural_seeds, r);

      if (!is_native_available()) {
        return my_neural[0] || generate_candidates(eng, team, 1, r, weights)[0];
      }

      const my_heur = generate_candidates(eng, team, 4, r, weights);
      const opp_heur = generate_candidates(eng, enemy_team, 3, r, DEFAULT_WEIGHTS);
      const my_seeds = [...my_neural, ...my_heur];
      const opp_seeds = [...opp_neural, ...opp_heur];

      const elapsed = performance.now() - t0;
      const search_budget = Math.max(15, time_budget_ms - elapsed);

      const res = run_double_oracle_native({
        eng,
        my_seeds,
        opp_seeds,
        weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        team,
        time_budget_ms: search_budget,
        seed,
        pop_size,
        top_k,
        horizon: 1,
        threads,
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
 * Agente AlphaStar-H2 (AlphaZero-style):
 * Stage 1: Double Oracle contínuo em C++17 com sementes neurais (AlphaStar Policy) + heurísticas.
 * Stage 2: Avalia a matriz final K x M com o Value Head V(s) da própria AlphaStar em C++ (0.28ms/eval)
 *          + Lookahead H=2 onde a própria Policy da AlphaStar joga o Turno 2 pelos dois lados!
 */
function create_alphastar_h2_agent({
  name = 'alphastar-h2',
  model_path = DEFAULT_ALPHASTAR_JSON_PATH,
  nnue_model_path = null,
  nn_blend = 0.35,
  as_value_blend = 0.65,
  h2_weight = 0.45,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  my_neural_seeds = 8,
  opp_neural_seeds = 5,
  pop_size = 24,
  top_k = 7,
  regret_iters = 250,
  threads = 1,
  use_regime = true,
  use_pikl = false,
  use_opponent_model = false,
  adaptive_time = true,
} = {}) {
  const net = load_alphastar_net(model_path);
  let nn_sizes = null;
  let nn_params = null;
  if (nn_blend > 0 && nnue_model_path && fs.existsSync(nnue_model_path)) {
    const data = JSON.parse(fs.readFileSync(nnue_model_path, 'utf8'));
    const mlp = CompactMLP.fromJSON(data.network || data);
    nn_sizes = mlp.sizes;
    nn_params = mlp.get_flat_params();
  }
  const opp_model = new OnlineOpponentModel();

  return {
    name,
    paradigm: 'alphazero-alphastar-cpp-value-h2',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_alphastar_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { time_budget_ms = 100, match_budget_remaining_ms = null, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;

      if (use_opponent_model) {
        opp_model.observe(eng, team);
      }

      const regime_info = use_regime
        ? classify_regime(eng, team, weights)
        : { weights, h2_mult: 1.0, pikl_lambda: 0.05, criticality: 1.0, obvious_blowout: false, my_alive: 3, opp_alive: 3 };

      const eff_budget_ms = allocate_turn_budget(time_budget_ms, regime_info, {
        match_budget_remaining_ms,
        adaptive_time: adaptive_time && use_regime,
      });
      const eff_weights = regime_info.weights;
      const eff_h2_weight = Math.min(0.65, h2_weight * regime_info.h2_mult);

      // Escala automaticamente sementes, população e topK conforme qualquer budget (100ms até 42s+)
      const dyn_my_seeds =
        eff_budget_ms >= 8000 ? Math.max(my_neural_seeds, 20)
          : eff_budget_ms >= 4000 ? Math.max(my_neural_seeds, 16)
            : eff_budget_ms >= 1100 ? Math.max(my_neural_seeds, 14)
              : eff_budget_ms >= 350 ? Math.max(my_neural_seeds, 10) : my_neural_seeds;
      const dyn_opp_seeds =
        eff_budget_ms >= 8000 ? Math.max(opp_neural_seeds, 12)
          : eff_budget_ms >= 4000 ? Math.max(opp_neural_seeds, 10)
            : eff_budget_ms >= 1100 ? Math.max(opp_neural_seeds, 8)
              : eff_budget_ms >= 350 ? Math.max(opp_neural_seeds, 6) : opp_neural_seeds;
      const dyn_pop =
        eff_budget_ms >= 15000 ? Math.max(pop_size, 120)
          : eff_budget_ms >= 8000 ? Math.max(pop_size, 96)
            : eff_budget_ms >= 4000 ? Math.max(pop_size, 80)
              : eff_budget_ms >= 1100 ? Math.max(pop_size, 64)
                : eff_budget_ms >= 350 ? Math.max(pop_size, 44) : pop_size;
      const dyn_top_k =
        eff_budget_ms >= 15000 ? Math.max(top_k, 20)
          : eff_budget_ms >= 8000 ? Math.max(top_k, 18)
            : eff_budget_ms >= 4000 ? Math.max(top_k, 16)
              : eff_budget_ms >= 1100 ? Math.max(top_k, 14)
                : eff_budget_ms >= 350 ? Math.max(top_k, 10) : top_k;

      const t0 = performance.now();
      const my_neural = sample_alphastar_seeds(eng, team, net, dyn_my_seeds, r);
      const opp_neural = sample_alphastar_seeds(eng, enemy_team, net, dyn_opp_seeds, r);

      if (!is_native_available() || !net || !net.raw_weights) {
        return my_neural[0] || generate_candidates(eng, team, 1, r, eff_weights)[0];
      }

      const my_heur = generate_candidates(eng, team, 4, r, eff_weights);
      const opp_heur = generate_candidates(eng, enemy_team, 3, r, DEFAULT_WEIGHTS);
      const my_seeds = [...my_neural, ...my_heur];
      const opp_seeds = [...opp_neural, ...opp_heur];
      if (use_opponent_model) {
        const adapted = opp_model.build_adapted_opp_seed(eng, team, r);
        if (adapted) opp_seeds.push(adapted);
      }

      const elapsed = performance.now() - t0;
      const search_budget = Math.max(20, eff_budget_ms - elapsed);

      const res = run_double_oracle_alphastar_native({
        eng,
        my_seeds,
        opp_seeds,
        weights: eff_weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        as_weights: net.raw_weights,
        as_value_blend,
        h2_weight: eff_h2_weight,
        team,
        time_budget_ms: search_budget,
        seed,
        pop_size: dyn_pop,
        top_k: dyn_top_k,
        threads,
      });

      if (!res.plans || res.plans.length === 0) return my_seeds[0];
      if (res.plans.length === 1) return res.plans[0];

      let row_strategy;
      if (use_pikl) {
        const row_prior = res.plans.map((_, idx) => Math.exp(-0.18 * idx));
        const sum_pr = row_prior.reduce((a, b) => a + b, 0);
        for (let i = 0; i < row_prior.length; i += 1) row_prior[i] /= sum_pr;
        row_strategy = solve_pikl_hedge(res.matrix, {
          row_prior,
          lambda: regime_info.pikl_lambda,
          iterations: regret_iters,
        }).row_strategy;
      } else {
        // Com Mini-Nash de Turno 2 (>= 350ms, t2_samples >= 2), a matriz Stage 2 é precisa -> CFR+/RM+ (+49 Elo em 500ms);
        // em 100ms (t2_samples == 1, rollout único), Regret Matching suave preserva entropia defensiva!
        row_strategy = solve_nash_regret_matching(res.matrix, regret_iters, {
          use_cfr_plus: search_budget >= 350,
        }).row_strategy;
      }
      const chosen_idx = sample_distribution(row_strategy, r);
      return res.plans[chosen_idx] || res.plans[0];
    },
  };
}

/**
 * Agente SM-MCTS-v6 (Simultaneous-Move MCTS com Regret Matching+ & Progressive Widening):
 * Árvore crescente real de profundidade variável (H=2..8) guiada pelo Transformer AlphaStar + NNUE.
 */
function create_sm_mcts_agent({
  name = 'sm-mcts-v6',
  model_path = DEFAULT_ALPHASTAR_JSON_PATH,
  nnue_model_path = null,
  nn_blend = 0.45,
  as_value_blend = 0.35,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  my_neural_seeds = 10,
  opp_neural_seeds = 6,
  root_k = 10,
  max_depth = 8,
  threads = 1,
  use_regime = true,
  adaptive_time = true,
} = {}) {
  const net = load_alphastar_net(model_path);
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
    paradigm: 'neural-sm-mcts-rm-plus-progressive-widening',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_alphastar_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { time_budget_ms = 500, match_budget_remaining_ms = null, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;

      const regime_info = use_regime
        ? classify_regime(eng, team, weights)
        : { weights, h2_mult: 1.0, pikl_lambda: 0.05, criticality: 1.0, obvious_blowout: false, my_alive: 3, opp_alive: 3 };

      const eff_budget_ms = allocate_turn_budget(time_budget_ms, regime_info, {
        match_budget_remaining_ms,
        adaptive: adaptive_time,
      });

      const t0 = performance.now();
      const my_neural = sample_alphastar_seeds(eng, team, net, my_neural_seeds, r);
      const opp_neural = sample_alphastar_seeds(eng, enemy_team, net, opp_neural_seeds, r);

      if (!is_native_available() || !net || !net.raw_weights) {
        return my_neural[0] || generate_candidates(eng, team, 1, r, weights)[0];
      }

      const my_heur = generate_candidates(eng, team, 4, r, regime_info.weights);
      const opp_heur = generate_candidates(eng, enemy_team, 3, r, DEFAULT_WEIGHTS);
      const my_seeds = [...my_neural, ...my_heur];
      const opp_seeds = [...opp_neural, ...opp_heur];

      const elapsed = performance.now() - t0;
      const search_budget = Math.max(20, eff_budget_ms - elapsed);
      const dyn_root_k = search_budget >= 2000 ? Math.max(root_k, 12) : search_budget >= 400 ? root_k : Math.min(root_k, 8);

      const res = run_sm_mcts_alphastar_native({
        eng,
        my_seeds,
        opp_seeds,
        weights: regime_info.weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        as_weights: net.raw_weights,
        as_value_blend,
        team,
        time_budget_ms: search_budget,
        seed,
        root_k: dyn_root_k,
        max_depth,
        threads,
      });

      if (!res.plans || res.plans.length === 0) return my_seeds[0];
      if (res.plans.length === 1) return res.plans[0];

      const chosen_idx = sample_distribution(res.strategy, r);
      return res.plans[chosen_idx] || res.plans[0];
    },
  };
}

const SH_FLAG_AR_TURN2 = 1 << 0;
const SH_FLAG_NASH_PRUNE = 1 << 1;
const SH_FLAG_ENS_VALUE = 1 << 2;
const SH_FLAG_COORD_POLISH = 1 << 3;
const SH_FLAG_NASH_COUNTER = 1 << 4;
const SH_FLAG_FAST_H3 = 1 << 5;
const SH_FLAG_NNUE_4X4 = 1 << 6;

/**
 * Agente Super-Hybrid v6 (fork isolado para loop iterativo FunSearch/AlphaEvolve):
 * Mantém `alphastar-h2` e `alphastar-deep` 100% congelados para A/B limpo.
 */
function create_super_hybrid_agent({
  name = 'super-hybrid-v6',
  model_path = DEFAULT_ALPHASTAR_JSON_PATH,
  model_path_2 = null,
  ens_blend = 0.0,
  nnue_model_path = null,
  nn_blend = 0.45,
  as_value_blend = 0.35,
  h2_weight = 0.32,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  my_neural_seeds = 8,
  opp_neural_seeds = 5,
  my_net2_seeds = 0,
  opp_net2_seeds = 0,
  pop_size = 28,
  top_k = 8,
  regret_iters = 250,
  threads = 1,
  use_regime = true,
  adaptive_time = true,
  flags = SH_FLAG_AR_TURN2 | SH_FLAG_NASH_PRUNE,
  use_tactical_seeds = false,
  use_gm_seeds = false,
  fast_policy_path = null,
  stage2_nnue_path = null,
  stage2_blend = 0.0,
} = {}) {
  const net = load_alphastar_net(model_path);
  const net2 = model_path_2 && fs.existsSync(model_path_2) ? load_alphastar_net(model_path_2) : null;
  let nn_sizes = null;
  let nn_params = null;
  if (nn_blend > 0 && nnue_model_path && fs.existsSync(nnue_model_path)) {
    const data = JSON.parse(fs.readFileSync(nnue_model_path, 'utf8'));
    const mlp = CompactMLP.fromJSON(data.network || data);
    nn_sizes = mlp.sizes;
    nn_params = mlp.get_flat_params();
  }
  let fast_pol_params = null;
  if (fast_policy_path && fs.existsSync(fast_policy_path)) {
    const fp = JSON.parse(fs.readFileSync(fast_policy_path, 'utf8'));
    if (Array.isArray(fp.params) && fp.params.length === 9048) {
      fast_pol_params = Float32Array.from(fp.params);
    }
  }
  let s2_sizes = null;
  let s2_params = null;
  if (stage2_blend > 0 && stage2_nnue_path && fs.existsSync(stage2_nnue_path)) {
    const d2 = JSON.parse(fs.readFileSync(stage2_nnue_path, 'utf8'));
    const m2 = CompactMLP.fromJSON(d2.network || d2);
    s2_sizes = Int32Array.from(m2.sizes);
    s2_params = m2.get_flat_params();
  }

  return {
    name,
    paradigm: 'super-hybrid-v6-ar-nash-ensemble',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_alphastar_loadout(equipe, r, evolved_loadouts);
    },
    plan_turn(eng, team, { time_budget_ms = 500, match_budget_remaining_ms = null, seed = 1, rng } = {}) {
      set_fast_rollout_policy_native(fast_pol_params);
      set_stage2_nnue_native(s2_sizes, s2_params, stage2_blend);
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;

      const regime_info = use_regime
        ? classify_regime(eng, team, weights)
        : { weights, h2_mult: 1.0, pikl_lambda: 0.05, criticality: 1.0, obvious_blowout: false, my_alive: 3, opp_alive: 3 };

      const eff_budget_ms = allocate_turn_budget(time_budget_ms, regime_info, {
        match_budget_remaining_ms,
        adaptive_time: adaptive_time && use_regime,
      });
      const eff_weights = regime_info.weights;
      const eff_h2_weight = Math.min(0.65, h2_weight * regime_info.h2_mult);

      const dyn_my_seeds =
        eff_budget_ms >= 8000 ? Math.max(my_neural_seeds, 20)
          : eff_budget_ms >= 4000 ? Math.max(my_neural_seeds, 16)
            : eff_budget_ms >= 1100 ? Math.max(my_neural_seeds, 14)
              : eff_budget_ms >= 350 ? Math.max(my_neural_seeds, 10) : my_neural_seeds;
      const dyn_opp_seeds =
        eff_budget_ms >= 8000 ? Math.max(opp_neural_seeds, 12)
          : eff_budget_ms >= 4000 ? Math.max(opp_neural_seeds, 10)
            : eff_budget_ms >= 1100 ? Math.max(opp_neural_seeds, 8)
              : eff_budget_ms >= 350 ? Math.max(opp_neural_seeds, 6) : opp_neural_seeds;
      const dyn_pop =
        eff_budget_ms >= 15000 ? Math.max(pop_size, 120)
          : eff_budget_ms >= 8000 ? Math.max(pop_size, 96)
            : eff_budget_ms >= 4000 ? Math.max(pop_size, 80)
              : eff_budget_ms >= 1100 ? Math.max(pop_size, 64)
                : eff_budget_ms >= 350 ? Math.max(pop_size, 44) : pop_size;
      const dyn_top_k =
        eff_budget_ms >= 15000 ? Math.max(top_k, 20)
          : eff_budget_ms >= 8000 ? Math.max(top_k, 18)
            : eff_budget_ms >= 4000 ? Math.max(top_k, 16)
              : eff_budget_ms >= 1100 ? Math.max(top_k, 14)
                : eff_budget_ms >= 350 ? Math.max(top_k, 10) : top_k;

      const t0 = performance.now();
      const my_neural = sample_alphastar_seeds(eng, team, net, dyn_my_seeds, r);
      const opp_neural = sample_alphastar_seeds(eng, enemy_team, net, dyn_opp_seeds, r);

      if (!is_native_available() || !net || !net.raw_weights) {
        return my_neural[0] || generate_candidates(eng, team, 1, r, eff_weights)[0];
      }

      const my_extra = [];
      const opp_extra = [];
      if (net2 && my_net2_seeds > 0) {
        my_extra.push(...sample_alphastar_seeds(eng, team, net2, my_net2_seeds, r));
      }
      if (net2 && opp_net2_seeds > 0) {
        opp_extra.push(...sample_alphastar_seeds(eng, enemy_team, net2, opp_net2_seeds, r));
      }
      if (use_tactical_seeds) {
        const { generate_surgical_tactical_seeds } = require('../search/surgical_seeds.js');
        my_extra.push(...generate_surgical_tactical_seeds(eng, team, { grandmaster: use_gm_seeds }));
      }

      const my_heur = generate_candidates(eng, team, 4, r, eff_weights);
      const opp_heur = generate_candidates(eng, enemy_team, 3, r, DEFAULT_WEIGHTS);
      const my_seeds = [...my_neural, ...my_extra, ...my_heur];
      const opp_seeds = [...opp_neural, ...opp_extra, ...opp_heur];

      const elapsed = performance.now() - t0;
      const search_budget = Math.max(20, eff_budget_ms - elapsed);

      const res = run_super_hybrid_alphastar_native({
        eng,
        my_seeds,
        opp_seeds,
        weights: eff_weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        as_weights: net.raw_weights,
        as_weights_2: net2 && net2.raw_weights ? net2.raw_weights : null,
        ens_blend: net2 ? ens_blend : 0.0,
        as_value_blend,
        h2_weight: eff_h2_weight,
        team,
        time_budget_ms: search_budget,
        seed,
        pop_size: dyn_pop,
        top_k: dyn_top_k,
        threads,
        flags,
      });

      if (!res.plans || res.plans.length === 0) return my_seeds[0];
      if (res.plans.length === 1) return res.plans[0];

      const row_strategy = solve_nash_regret_matching(res.matrix, regret_iters, {
        use_cfr_plus: search_budget >= 350,
      }).row_strategy;
      const chosen_idx = sample_distribution(row_strategy, r);
      return res.plans[chosen_idx] || res.plans[0];
    },
  };
}

module.exports = {
  create_alphastar_pure_agent,
  create_alphastar_search_agent,
  create_alphastar_h2_agent,
  create_sm_mcts_agent,
  create_super_hybrid_agent,
  SH_FLAG_AR_TURN2,
  SH_FLAG_NASH_PRUNE,
  SH_FLAG_ENS_VALUE,
  SH_FLAG_COORD_POLISH,
  SH_FLAG_NASH_COUNTER,
  SH_FLAG_FAST_H3,
  SH_FLAG_NNUE_4X4,
};
