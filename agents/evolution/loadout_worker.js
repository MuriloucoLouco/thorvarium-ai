'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { create_evolved_nash_agent } = require('../search/evolved_nash.js');
const { run_match } = require('../../arena/match.js');

const is_t1 = (w) => w === 'team1' || w === 'team1_win';
const is_t2 = (w) => w === 'team2' || w === 'team2_win';

function wrap_with_loadout(base_agent, loadout_spec) {
  return {
    ...base_agent,
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      const raca = r() < 0.5 ? 1 : 2;
      const cenario = equipe === 2 ? (loadout_spec.cenario ?? 0) : 0;
      const scenario = generate_scenario(cenario, r);
      return {
        equipe,
        raca,
        scenario,
        ships: loadout_spec.ships.map((s) => ({ ...s })),
      };
    },
  };
}

async function run() {
  const { mode, tasks, opponents, pairs_per_opp, base_seed, time_budget_ms, weights } = workerData;
  const base_a = create_evolved_nash_agent({ name: 'eval-a', candidates: 8, opp_candidates: 6, weights });
  const base_b = create_evolved_nash_agent({ name: 'eval-b', candidates: 8, opp_candidates: 6, weights });

  if (mode === 'fitness') {
    const results = [];
    for (const item of tasks) {
      let points = 0;
      let games = 0;
      const agent_a = wrap_with_loadout(base_a, item.loadout);

      for (let oi = 0; oi < opponents.length; oi += 1) {
        const agent_b = wrap_with_loadout(base_b, opponents[oi]);
        for (let p = 0; p < pairs_per_opp; p += 1) {
          const seed = base_seed + oi * 50 + p;
          const m1 = await run_match(agent_a, agent_b, { seed, time_budget_ms, max_rounds: 32 });
          const m2 = await run_match(agent_b, agent_a, { seed, time_budget_ms, max_rounds: 32 });

          if (is_t1(m1.winner)) points += 1;
          else if (m1.winner === 'draw') points += 0.5;
          if (is_t2(m2.winner)) points += 1;
          else if (m2.winner === 'draw') points += 0.5;
          games += 2;
        }
      }
      results.push({ index: item.index, fitness: games > 0 ? points / games : 0 });
    }
    parentPort.postMessage(results);
    return;
  }

  if (mode === 'matrix') {
    const results = [];
    for (const t of tasks) {
      const agent_a = wrap_with_loadout(base_a, t.loadout_a);
      const agent_b = wrap_with_loadout(base_b, t.loadout_b);
      let points_a = 0;
      let games = 0;
      for (let p = 0; p < pairs_per_opp; p += 1) {
        const seed = base_seed + t.i * 100 + t.j * 10 + p;
        const m1 = await run_match(agent_a, agent_b, { seed, time_budget_ms, max_rounds: 32 });
        const m2 = await run_match(agent_b, agent_a, { seed, time_budget_ms, max_rounds: 32 });
        if (is_t1(m1.winner)) points_a += 1;
        else if (m1.winner === 'draw') points_a += 0.5;
        if (is_t2(m2.winner)) points_a += 1;
        else if (m2.winner === 'draw') points_a += 0.5;
        games += 2;
      }
      results.push({ i: t.i, j: t.j, score_a: games > 0 ? points_a / games : 0.5 });
    }
    parentPort.postMessage(results);
  }
}

run().catch((err) => {
  parentPort.postMessage({ error: err.message });
  process.exit(1);
});
