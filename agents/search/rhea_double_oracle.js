'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { mulberry32 } = require('../../engine/js/index.js');
const { is_native_available, run_double_oracle_native } = require('../../engine/native/index.js');
const {
  DEFAULT_WEIGHTS,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
} = require('./tactical_eval.js');
const { create_evolved_nash_agent, pick_evolved_loadout } = require('./evolved_nash.js');
const { CompactMLP } = require('../hybrid/nn_core.js');
const { load_policy_net, generate_policy_seeds } = require('../rl/policy_agent.js');

const DEFAULT_NNUE_V2_MODEL_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'nnue_v2.json');

/**
 * Motor Campeão: Double Oracle RHEA-Nash acelerado em C++17 (N-API).
 * - Co-evolui planos contínuos próprios E contra-respostas contínuas do oponente durante o turno;
 * - Suporta avaliador neural NNUE rodando inline dentro do C++ (-O3 -march=native);
 * - Resolve o Equilíbrio de Nash misto sobre a matriz final top-K x top-M;
 * - Fallback transparente para JS puro se o addon nativo não estiver compilado.
 */
function create_rhea_double_oracle_agent({
  name = 'rhea-do-native',
  paradigm = 'native-cpp-double-oracle-rhea-nash',
  pop_size = 20,
  top_k = 6,
  regret_iters = 200,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  nnue_model_path = null,
  nn_blend = 0.0,
  policy_model_path = null,
  policy_seeds_count = 4,
  horizon = 1,
  threads = 1,
} = {}) {
  let nn_sizes = null;
  let nn_params = null;
  if (nn_blend > 0 && nnue_model_path && fs.existsSync(nnue_model_path)) {
    const data = JSON.parse(fs.readFileSync(nnue_model_path, 'utf8'));
    const net = CompactMLP.fromJSON(data.network || data);
    nn_sizes = net.sizes;
    nn_params = net.get_flat_params();
  }
  const policy_net = policy_model_path ? load_policy_net(policy_model_path) : null;

  const fallback = create_evolved_nash_agent({
    name,
    weights,
    evolved_loadouts,
  });

  return {
    name,
    paradigm,
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return pick_evolved_loadout(evolved_loadouts, equipe, r);
    },
    plan_turn(eng, team, { time_budget_ms = 50, seed = 1, rng } = {}) {
      if (!is_native_available()) {
        return fallback.plan_turn(eng, team, { time_budget_ms, seed, rng });
      }
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;

      const my_heur = generate_candidates(eng, team, 6, r, weights);
      const my_neural = policy_net ? generate_policy_seeds(eng, team, policy_seeds_count, r, policy_net) : [];
      const my_seeds = [...my_heur, ...my_neural];

      const opp_heur = generate_candidates(eng, enemy_team, 4, r, DEFAULT_WEIGHTS);
      const opp_neural = policy_net ? generate_policy_seeds(eng, enemy_team, 2, r, policy_net) : [];
      const opp_seeds = [...opp_heur, ...opp_neural];

      const res = run_double_oracle_native({
        eng,
        my_seeds,
        opp_seeds,
        weights,
        nn_sizes,
        nn_params,
        nn_blend: nn_params ? nn_blend : 0.0,
        team,
        time_budget_ms,
        seed,
        pop_size,
        top_k,
        horizon,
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

module.exports = {
  create_rhea_double_oracle_agent,
  DEFAULT_NNUE_V2_MODEL_PATH,
};
