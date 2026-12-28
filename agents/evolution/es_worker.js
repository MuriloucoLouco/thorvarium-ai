'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { create_agent } = require('../registry.js');
const { create_evolved_nash_agent } = require('../search/evolved_nash.js');
const { run_match } = require('../../arena/match.js');

(async () => {
  const { candidates, opponents, pairs_per_opp, base_seed, time_budget_ms } = workerData;
  const opp_agents = opponents.map((o) =>
    o.weights
      ? create_evolved_nash_agent({ name: o.name, candidates: 8, opp_candidates: 6, weights: o.weights })
      : create_agent(o.name)
  );

  const scores = [];
  for (const cand of candidates) {
    const agent = create_evolved_nash_agent({
      name: `cand-${cand.index}`,
      candidates: 8,
      opp_candidates: 6,
      weights: cand.weights,
    });
    let points = 0;
    let total = 0;
    let seed = base_seed;

    for (const opp of opp_agents) {
      for (let p = 0; p < pairs_per_opp; p += 1) {
        const r1 = await run_match(agent, opp, { seed, time_budget_ms, max_rounds: 35 });
        points += r1.winner === 'team1' ? 1 : r1.winner === 'draw' ? 0.5 : 0;
        const r2 = await run_match(opp, agent, { seed, time_budget_ms, max_rounds: 35 });
        points += r2.winner === 'team2' ? 1 : r2.winner === 'draw' ? 0.5 : 0;
        total += 2;
        seed += 1;
      }
    }
    scores.push({ index: cand.index, fitness: total > 0 ? points / total : 0 });
  }

  parentPort.postMessage(scores);
})().catch((err) => {
  parentPort.postMessage({ error: err.stack || err.message });
});
