'use strict';

const { clone_engine, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { is_native_available, eval_matrix_native } = require('../../engine/native/index.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  evaluate_state,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
} = require('./tactical_eval.js');

function pick_evolved_loadout(evolved_loadouts, equipe, rng) {
  if (!evolved_loadouts || !Array.isArray(evolved_loadouts.pool) || evolved_loadouts.pool.length === 0) {
    return choose_competitive_loadout({ equipe, rng });
  }
  const pool = evolved_loadouts.pool;
  const probs =
    Array.isArray(evolved_loadouts.nash_probs) && evolved_loadouts.nash_probs.length === pool.length
      ? evolved_loadouts.nash_probs
      : pool.map(() => 1 / pool.length);
  const idx = sample_distribution(probs, rng);
  const chosen = pool[idx] || pool[0];
  const raca = rng() < 0.5 ? 1 : 2;
  const cenario =
    equipe === 2 ? (chosen.cenario != null ? chosen.cenario : [0, 0, 1, 2][Math.floor(rng() * 4)]) : 0;
  const scenario = generate_scenario(cenario, rng);
  return {
    equipe,
    raca,
    scenario,
    ships: chosen.ships.map((s) => ({ ...s })),
  };
}

/**
 * Referência ultrarrápida (~1400 Elo em ~5 ms/turno):
 * Gera matriz KxM de planos táticos, avalia em C++17 (com fallback JS) usando pesos evoluídos
 * e resolve o Equilíbrio de Nash misto via Regret Matching.
 */
function create_evolved_nash_agent({
  name = 'evolved-nash',
  candidates = 12,
  opp_candidates = 10,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  regret_iters = 220,
} = {}) {
  return {
    name,
    paradigm: 'reference-evolved-nash',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return pick_evolved_loadout(evolved_loadouts, equipe, r);
    },
    plan_turn(eng, team, { time_budget_ms = 50, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;

      if (is_native_available()) {
        const my_plans = generate_candidates(eng, team, candidates, r, weights);
        const opp_plans = generate_candidates(eng, enemy_team, opp_candidates, r, DEFAULT_WEIGHTS);
        const matrix = eval_matrix_native(eng, my_plans, opp_plans, weights, team);
        const { row_strategy } = solve_nash_regret_matching(matrix, regret_iters);
        return my_plans[sample_distribution(row_strategy, r)];
      }

      // Fallback JS puro
      const t0 = performance.now();
      const deadline = t0 + Math.max(12, time_budget_ms * 0.85);
      const K = Math.min(candidates, 6);
      const my_plans = generate_candidates(eng, team, K, r, weights);
      const opp_plans = generate_candidates(eng, enemy_team, K, r, DEFAULT_WEIGHTS);
      const matrix = Array.from({ length: my_plans.length }, () => new Array(opp_plans.length).fill(0));
      for (let i = 0; i < my_plans.length; i += 1) {
        for (let j = 0; j < opp_plans.length; j += 1) {
          const sim = clone_engine(eng);
          if (team === 1) sim.resolve_turn(my_plans[i], opp_plans[j]);
          else sim.resolve_turn(opp_plans[j], my_plans[i]);
          matrix[i][j] = evaluate_state(sim, team, weights);
        }
        if (performance.now() > deadline && i >= 1) {
          matrix.length = i + 1;
          my_plans.length = i + 1;
          break;
        }
      }
      const { row_strategy } = solve_nash_regret_matching(matrix, regret_iters);
      return my_plans[sample_distribution(row_strategy, r)];
    },
  };
}

module.exports = {
  create_evolved_nash_agent,
  pick_evolved_loadout,
};
