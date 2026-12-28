'use strict';

const { clone_engine, mulberry32 } = require('../../engine/js/index.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  evaluate_state,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
} = require('./tactical_eval.js');

/**
 * Família A1: Matriz de Payoff KxK simulada no BattleEngine exato + Equilíbrio de Nash misto.
 * Rápido, taticamente preciso e não-explorável por estratégias fixas.
 */
function create_nash_matrix_agent({
  name = 'nash-matrix',
  candidates = 6,
  weights = DEFAULT_WEIGHTS,
  regret_iters = 200,
} = {}) {
  return {
    name,
    paradigm: 'search-nash-matrix',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_competitive_loadout({ equipe, rng: r });
    },
    plan_turn(eng, team, { time_budget_ms = 250, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const t0 = performance.now();
      const enemy_team = team === 1 ? 2 : 1;

      const K = time_budget_ms <= 60 ? Math.min(candidates, 5) : candidates;
      const my_plans = generate_candidates(eng, team, K, r, weights);
      const opp_plans = generate_candidates(eng, enemy_team, K, r, DEFAULT_WEIGHTS);

      const matrix = Array.from({ length: my_plans.length }, () => new Array(opp_plans.length).fill(0));
      const deadline = t0 + Math.max(15, time_budget_ms * 0.88);

      for (let i = 0; i < my_plans.length; i += 1) {
        for (let j = 0; j < opp_plans.length; j += 1) {
          const sim = clone_engine(eng);
          if (team === 1) {
            sim.resolve_turn(my_plans[i], opp_plans[j]);
          } else {
            sim.resolve_turn(opp_plans[j], my_plans[i]);
          }
          matrix[i][j] = evaluate_state(sim, team, weights);
        }
        if (performance.now() > deadline && i >= 1) {
          matrix.length = i + 1;
          my_plans.length = i + 1;
          break;
        }
      }

      const { row_strategy } = solve_nash_regret_matching(matrix, regret_iters);
      const chosen = sample_distribution(row_strategy, r);
      return my_plans[chosen] || my_plans[0];
    },
  };
}

module.exports = { create_nash_matrix_agent };
