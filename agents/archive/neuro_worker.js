'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { clone_engine, mulberry32 } = require('../../engine/js/index.js');
const { CompactMLP, extract_state_features } = require('../hybrid/nn_core.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
} = require('../search/tactical_eval.js');
const { create_legacy_agent } = require('../baselines/index.js');
const { create_nash_matrix_agent } = require('../search/nash_matrix.js');
const { run_match } = require('../../arena/match.js');

const is_t1 = (w) => w === 'team1' || w === 'team1_win';
const is_t2 = (w) => w === 'team2' || w === 'team2_win';

function build_neural_eval_agent(mlp, candidates = 4) {
  return {
    name: 'neuro-es-candidate',
    paradigm: 'evolution-neuro-es',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_competitive_loadout({ equipe, rng: r });
    },
    plan_turn(eng, team, { time_budget_ms = 20, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const my_plans = generate_candidates(eng, team, candidates, r, DEFAULT_WEIGHTS);
      const opp_plans = generate_candidates(eng, enemy_team, Math.min(3, candidates), r, DEFAULT_WEIGHTS);

      const matrix = Array.from({ length: my_plans.length }, () => new Array(opp_plans.length).fill(0));
      for (let i = 0; i < my_plans.length; i += 1) {
        for (let j = 0; j < opp_plans.length; j += 1) {
          const sim = clone_engine(eng);
          if (team === 1) sim.resolve_turn(my_plans[i], opp_plans[j]);
          else sim.resolve_turn(opp_plans[j], my_plans[i]);
          if (sim.outcome === 'team1_win') matrix[i][j] = team === 1 ? 2.0 : -2.0;
          else if (sim.outcome === 'team2_win') matrix[i][j] = team === 2 ? 2.0 : -2.0;
          else matrix[i][j] = mlp.forward(extract_state_features(sim, team));
        }
      }
      const { row_strategy } = solve_nash_regret_matching(matrix, 100);
      return my_plans[sample_distribution(row_strategy, r)];
    },
  };
}

async function run() {
  const { sizes, base_params, sigma, tasks, pairs_per_opp, base_seed, time_budget_ms } = workerData;
  const opp_dificil = create_legacy_agent('dificil');
  const opp_nash = create_nash_matrix_agent({ name: 'nash-ref', candidates: 4 });
  const opponents = [opp_dificil, opp_nash];

  const results = [];
  for (const task of tasks) {
    const rng = mulberry32(task.noise_seed);
    const params = new Float32Array(base_params.length);
    for (let i = 0; i < params.length; i += 1) {
      const u1 = Math.max(1e-9, rng());
      const u2 = rng();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      params[i] = base_params[i] + task.sign * sigma * g;
    }

    const mlp = new CompactMLP(sizes, 1);
    mlp.set_flat_params(params);
    const agent = build_neural_eval_agent(mlp, 4);

    let points = 0;
    let games = 0;
    for (let oi = 0; oi < opponents.length; oi += 1) {
      for (let p = 0; p < pairs_per_opp; p += 1) {
        const seed = base_seed + oi * 40 + p;
        const m1 = await run_match(agent, opponents[oi], { seed, time_budget_ms, max_rounds: 30 });
        const m2 = await run_match(opponents[oi], agent, { seed, time_budget_ms, max_rounds: 30 });
        if (is_t1(m1.winner)) points += 1;
        else if (m1.winner === 'draw') points += 0.5;
        if (is_t2(m2.winner)) points += 1;
        else if (m2.winner === 'draw') points += 0.5;
        games += 2;
      }
    }
    results.push({
      pair_index: task.pair_index,
      sign: task.sign,
      noise_seed: task.noise_seed,
      fitness: games > 0 ? points / games : 0,
    });
  }

  parentPort.postMessage(results);
}

run().catch((err) => {
  parentPort.postMessage({ error: err.message });
  process.exit(1);
});
