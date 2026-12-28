'use strict';

const {
  BattleEngine,
  mulberry32,
  sanitize_moves,
  generate_black_hole_destinations,
} = require('../engine/js/index.js');

/**
 * Executa uma partida completa entre agent1 (equipe 1) e agent2 (equipe 2)
 * com seed determinística, sanitização física e medição de latência por turno.
 */
async function run_match(agent1, agent2, { seed = 1, time_budget_ms = 250, max_rounds = 45 } = {}) {
  const rng1 = mulberry32((seed ^ 0x9e3779b9) >>> 0);
  const rng2 = mulberry32((seed ^ 0x85ebca6b) >>> 0);
  const bh_rng = mulberry32((seed ^ 0xc2b2ae35) >>> 0);

  const c1 = await agent1.choose_loadout({ equipe: 1, seed, time_budget_ms, rng: rng1 });
  const c2 = await agent2.choose_loadout({ equipe: 2, seed, time_budget_ms, rng: rng2 });

  const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });

  let p1_ms_sum = 0;
  let p2_ms_sum = 0;
  let p1_turns = 0;
  let p2_turns = 0;

  while (!eng.outcome && eng.round <= max_rounds) {
    const turn_seed1 = (seed + eng.round * 7919) >>> 0;
    const turn_seed2 = (seed + eng.round * 104729) >>> 0;

    const t1_0 = performance.now();
    const raw1 = await agent1.plan_turn(eng, 1, { time_budget_ms, seed: turn_seed1, rng: rng1 });
    p1_ms_sum += performance.now() - t1_0;
    p1_turns += 1;

    const t2_0 = performance.now();
    const raw2 = await agent2.plan_turn(eng, 2, { time_budget_ms, seed: turn_seed2, rng: rng2 });
    p2_ms_sum += performance.now() - t2_0;
    p2_turns += 1;

    const m1 = sanitize_moves(eng, 1, raw1);
    const m2 = sanitize_moves(eng, 2, raw2);
    const bh = eng.scenario && eng.scenario.cenario === 2 ? generate_black_hole_destinations(bh_rng) : null;
    eng.resolve_turn(m1, m2, bh);
  }

  let winner = eng.outcome || 'draw';
  if (!eng.outcome) {
    // Desempate por HP total restante se atingir max_rounds
    const hp1 = eng.get_team_ships(1, true).reduce((s, x) => s + x.hp, 0);
    const hp2 = eng.get_team_ships(2, true).reduce((s, x) => s + x.hp, 0);
    if (hp1 > hp2) winner = 'team1';
    else if (hp2 > hp1) winner = 'team2';
    else winner = 'draw';
  }

  const summary = {
    p1: agent1.name,
    p2: agent2.name,
    seed,
    winner,
    rounds: eng.final_round || eng.round,
    p1_ms_sum,
    p2_ms_sum,
    p1_turns,
    p2_turns,
  };

  if (typeof agent1.on_game_over === 'function') await agent1.on_game_over(summary);
  if (typeof agent2.on_game_over === 'function') await agent2.on_game_over(summary);

  return summary;
}

module.exports = { run_match };
