'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { BattleEngine, mulberry32 } = require('../engine/js/index.js');
const {
  is_native_available,
  test_rm_plus_matrix_native,
  run_sm_mcts_alphastar_native,
} = require('../engine/native/index.js');
const { create_agent } = require('../agents/registry.js');
const { DEFAULT_ALPHASTAR_JSON_PATH, load_alphastar_net } = require('../agents/rl/alphastar_net.js');
const { DEFAULT_WEIGHTS, generate_candidates } = require('../agents/search/tactical_eval.js');

test('RM+ bandit converges to Nash equilibrium on Rock-Paper-Scissors', () => {
  if (!is_native_available()) return;
  const rps = [
    [0, -1, 1],
    [1, 0, -1],
    [-1, 1, 0],
  ];
  const strat = test_rm_plus_matrix_native(rps, 40000, 123);
  assert.equal(strat.length, 3);
  const sum = strat.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-6, `strategy sum=${sum}`);
  for (let i = 0; i < 3; i += 1) {
    assert.ok(Math.abs(strat[i] - 1 / 3) < 0.05, `RPS strat[${i}]=${strat[i]} expected ~0.333`);
  }
});

test('RM+ bandit converges to Nash equilibrium on Matching Pennies & strictly dominant game', () => {
  if (!is_native_available()) return;
  const pennies = [
    [1, -1],
    [-1, 1],
  ];
  const s1 = test_rm_plus_matrix_native(pennies, 30000, 77);
  assert.ok(Math.abs(s1[0] - 0.5) < 0.05 && Math.abs(s1[1] - 0.5) < 0.05, `Pennies=${s1}`);

  const dom = [
    [0.8, 0.7],
    [-0.5, -0.6],
  ];
  const s2 = test_rm_plus_matrix_native(dom, 10000, 99);
  assert.ok(s2[0] > 0.92, `Dominant strategy weight=${s2[0]} expected > 0.92`);
});

test('SM-MCTS-RM+ builds a growing multi-ply tree on real Thorvarium state', () => {
  if (!is_native_available()) return;
  const net = load_alphastar_net(DEFAULT_ALPHASTAR_JSON_PATH);
  if (!net || !net.raw_weights) return;

  const rng = mulberry32(2026);
  const a1 = create_agent('sm-mcts-v6');
  const a2 = create_agent('alphastar-pure');
  const l1 = a1.choose_loadout({ equipe: 1, seed: 11, rng });
  const l2 = a2.choose_loadout({ equipe: 2, seed: 22, rng });
  const eng = new BattleEngine({
    team1_choices: l1,
    team2_choices: l2,
    version: 'v2',
  });

  const my_seeds = generate_candidates(eng, 1, 6, rng, DEFAULT_WEIGHTS);
  const opp_seeds = generate_candidates(eng, 2, 5, rng, DEFAULT_WEIGHTS);

  const res = run_sm_mcts_alphastar_native({
    eng,
    my_seeds,
    opp_seeds,
    weights: DEFAULT_WEIGHTS,
    as_weights: net.raw_weights,
    as_value_blend: 0.35,
    team: 1,
    time_budget_ms: 150,
    seed: 7,
    root_k: 8,
    max_depth: 6,
    threads: 1,
  });

  assert.ok(res.plans.length >= 2, `plans=${res.plans.length}`);
  assert.ok(res.total_sims >= 30, `total_sims=${res.total_sims}`);
  assert.ok(res.total_nodes >= 10, `total_nodes=${res.total_nodes}`);
  assert.ok(res.max_depth >= 2, `max_depth=${res.max_depth} expected >= 2`);
  const sum = res.strategy.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-6, `strategy sum=${sum}`);

  const chosen = a1.plan_turn(eng, 1, { time_budget_ms: 120, seed: 42, rng });
  assert.ok(Array.isArray(chosen) && chosen.length === 3);

  const sh = create_agent('super-hybrid-v6');
  const sh_move = sh.plan_turn(eng, 1, { time_budget_ms: 120, seed: 42, rng });
  assert.ok(Array.isArray(sh_move) && sh_move.length === 3);
});
