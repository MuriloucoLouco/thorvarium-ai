'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, generate_scenario, sanitize_moves, mulberry32 } = require('../../engine/js/index.js');
const { extract_state_features_v3 } = require('./nn_core.js');
const { evaluate_state, DEFAULT_WEIGHTS } = require('../search/tactical_eval.js');
const { create_rhea_double_oracle_agent } = require('../search/rhea_double_oracle.js');
const { create_evolved_nash_agent } = require('../search/evolved_nash.js');
const { create_legacy_agent } = require('../baselines/index.js');

function make_tank_grenade_choices(equipe, rng) {
  return {
    equipe,
    raca: 1,
    scenario: generate_scenario(rng() < 0.75 ? 1 : 0, rng),
    ships: [
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    ],
  };
}

async function play_and_collect(agent1, agent2, seed, time_budget_ms, weights, force_tank_team = 0) {
  const rng = mulberry32(seed);
  const c1 =
    force_tank_team === 1
      ? make_tank_grenade_choices(1, rng)
      : await agent1.choose_loadout({ equipe: 1, seed: seed * 31 + 1, time_budget_ms, rng });
  const c2 =
    force_tank_team === 2
      ? make_tank_grenade_choices(2, rng)
      : await agent2.choose_loadout({ equipe: 2, seed: seed * 31 + 2, time_budget_ms, rng });
  c1.equipe = 1;
  c2.equipe = 2;

  const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });
  const trajectory = [];

  for (let r = 1; r <= 35 && !eng.outcome; r += 1) {
    const m1 = sanitize_moves(
      eng,
      1,
      await agent1.plan_turn(eng, 1, { time_budget_ms, seed: seed * 100 + r * 2 })
    );
    const m2 = sanitize_moves(
      eng,
      2,
      await agent2.plan_turn(eng, 2, { time_budget_ms, seed: seed * 100 + r * 2 + 1 })
    );
    eng.resolve_turn(m1, m2);

    if (!eng.outcome) {
      trajectory.push({
        round: r,
        f1: Array.from(extract_state_features_v3(eng, 1)),
        f2: Array.from(extract_state_features_v3(eng, 2)),
        h1: evaluate_state(eng, 1, weights),
      });
    }
  }

  let outcome1 = 0;
  if (eng.outcome === 'team1' || eng.outcome === 'team1_win') outcome1 = 1;
  else if (eng.outcome === 'team2' || eng.outcome === 'team2_win') outcome1 = -1;
  else {
    outcome1 = Math.tanh(evaluate_state(eng, 1, weights) / 1200);
  }

  const total_rounds = Math.max(1, trajectory.length);
  const samples = [];
  for (const step of trajectory) {
    const discount = Math.pow(0.97, Math.max(0, total_rounds - step.round));
    const h_norm = Math.tanh(step.h1 / 1500);
    const target1 = 0.72 * (outcome1 * discount) + 0.28 * h_norm;
    samples.push({ x: step.f1, y: target1 });
    samples.push({ x: step.f2, y: -target1 });
  }
  return samples;
}

async function run() {
  const { seeds, time_budget_ms, weights, evolved_loadouts, prev_nnue_path } = workerData;
  const w = weights || DEFAULT_WEIGHTS;

  const pool = [
    create_rhea_double_oracle_agent({
      name: 'h2-nn',
      horizon: 2,
      pop_size: 18,
      weights: w,
      evolved_loadouts,
      nnue_model_path: prev_nnue_path || null,
      nn_blend: prev_nnue_path ? 0.45 : 0.0,
    }),
    create_rhea_double_oracle_agent({
      name: 'h2-do',
      horizon: 2,
      pop_size: 18,
      weights: w,
      evolved_loadouts,
    }),
    create_evolved_nash_agent({ name: 'en', candidates: 10, opp_candidates: 8, weights: w, evolved_loadouts }),
    create_legacy_agent('dificil'),
  ];

  const all_samples = [];
  for (let i = 0; i < seeds.length; i += 1) {
    const s = seeds[i];
    const a1 = pool[i % 2];
    const a2 = i % 3 === 0 ? pool[2 + (i % 2)] : pool[(i + 1) % 2];
    // 25% das partidas forçam a frota humana meta 3x Model 5 (3600 HP + Granada em Asteroides)
    const force_tank = i % 4 === 0 ? (i % 8 === 0 ? 1 : 2) : 0;
    const samples = await play_and_collect(a1, a2, s, time_budget_ms, w, force_tank);
    for (const item of samples) all_samples.push(item);
  }
  parentPort.postMessage(all_samples);
}

run().catch((err) => {
  parentPort.postMessage({ error: err.message });
  process.exit(1);
});
