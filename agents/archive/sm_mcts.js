'use strict';

const { clone_engine, mulberry32 } = require('../../engine/js/index.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  evaluate_state,
  generate_candidates,
} = require('./tactical_eval.js');

function normalize_score(raw) {
  return Math.tanh(raw / 1200);
}

class DuctNode {
  constructor(my_plans, opp_plans) {
    this.my_plans = my_plans;
    this.opp_plans = opp_plans;
    this.visits = 0;
    this.my_visits = new Int32Array(my_plans.length);
    this.my_sum = new Float64Array(my_plans.length);
    this.opp_visits = new Int32Array(opp_plans.length);
    this.opp_sum = new Float64Array(opp_plans.length);
    this.children = new Map(); // `${i}:${j}` -> DuctNode
  }

  select_ucb(visits_arr, sum_arr, c_explore, rng) {
    const n = visits_arr.length;
    for (let i = 0; i < n; i += 1) {
      if (visits_arr[i] === 0) return i;
    }
    const log_n = Math.log(this.visits + 1);
    let best = 0;
    let best_val = -Infinity;
    for (let i = 0; i < n; i += 1) {
      const mean = sum_arr[i] / visits_arr[i];
      const ucb = mean + c_explore * Math.sqrt(log_n / visits_arr[i]) + rng() * 1e-6;
      if (ucb > best_val) {
        best_val = ucb;
        best = i;
      }
    }
    return best;
  }
}

/**
 * Família A2: Simultaneous-Move MCTS com DUCT (Decoupled UCT) multi-turno.
 */
function create_sm_mcts_agent({
  name = 'sm-mcts',
  branching = 5,
  max_depth = 3,
  c_explore = 0.85,
  weights = DEFAULT_WEIGHTS,
} = {}) {
  return {
    name,
    paradigm: 'search-sm-mcts',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_competitive_loadout({ equipe, rng: r });
    },
    plan_turn(eng, team, { time_budget_ms = 250, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const t0 = performance.now();
      const deadline = t0 + Math.max(15, time_budget_ms * 0.85);

      const K = time_budget_ms <= 60 ? Math.min(branching, 4) : branching;
      const root = new DuctNode(
        generate_candidates(eng, team, K, r, weights),
        generate_candidates(eng, enemy_team, K, r, DEFAULT_WEIGHTS)
      );

      let sims = 0;
      const min_sims = K * K;
      while (sims < min_sims || performance.now() < deadline) {
        const sim = clone_engine(eng);
        const path = [];
        let node = root;

        for (let depth = 0; depth < max_depth; depth += 1) {
          if (sim.outcome) break;
          const i = node.select_ucb(node.my_visits, node.my_sum, c_explore, r);
          const j = node.select_ucb(node.opp_visits, node.opp_sum, c_explore, r);
          path.push({ node, i, j });

          if (team === 1) {
            sim.resolve_turn(node.my_plans[i], node.opp_plans[j]);
          } else {
            sim.resolve_turn(node.opp_plans[j], node.my_plans[i]);
          }

          if (sim.outcome || depth + 1 >= max_depth) break;

          const key = `${i}:${j}`;
          let child = node.children.get(key);
          if (!child) {
            child = new DuctNode(
              generate_candidates(sim, team, Math.max(3, K - 1), r, weights),
              generate_candidates(sim, enemy_team, Math.max(3, K - 1), r, DEFAULT_WEIGHTS)
            );
            node.children.set(key, child);
            break;
          }
          node = child;
        }

        const val = normalize_score(evaluate_state(sim, team, weights));
        for (const step of path) {
          step.node.visits += 1;
          step.node.my_visits[step.i] += 1;
          step.node.my_sum[step.i] += val;
          step.node.opp_visits[step.j] += 1;
          step.node.opp_sum[step.j] -= val;
        }

        sims += 1;
        if (sims >= 400) break;
      }

      // Escolhe a ação raiz mais visitada (mais robusta em DUCT)
      let best_idx = 0;
      let best_visits = -1;
      for (let i = 0; i < root.my_visits.length; i += 1) {
        if (root.my_visits[i] > best_visits) {
          best_visits = root.my_visits[i];
          best_idx = i;
        }
      }
      return root.my_plans[best_idx] || root.my_plans[0];
    },
  };
}

module.exports = { create_sm_mcts_agent };
