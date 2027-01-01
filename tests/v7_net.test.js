'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { BattleEngine, generate_scenario, mulberry32, WEAPONS } = require('../engine/js/index.js');
const { is_native_available, v7_forward_native, v7_sample_k_native } = require('../engine/native/index.js');
const { DEFAULT_V7_JSON_PATH, load_v7_net } = require('../agents/rl/thornet_v7_agent.js');
const { create_agent } = require('../agents/registry.js');

test('V7NetCPP native forward, sample_k, and pure/h2 agents work end-to-end', () => {
  if (!is_native_available() || !fs.existsSync(DEFAULT_V7_JSON_PATH)) return;
  const net = load_v7_net(DEFAULT_V7_JSON_PATH);
  assert.ok(net && net.raw_weights.length === 219856);

  const rng = mulberry32(4242);
  const scenario = generate_scenario(1, rng);
  const ships1 = [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ];
  const ships2 = [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ];
  const eng = new BattleEngine({
    team1_choices: { equipe: 1, raca: 1, scenario, ships: ships1 },
    team2_choices: { equipe: 2, raca: 2, scenario, ships: ships2 },
    version: 'v2',
  });

  const fwd = v7_forward_native(eng, net.raw_weights, net.cfg, 1);
  assert.equal(fwd.obs.length, 288);
  assert.equal(fwd.move_logits.length, 99);
  assert.equal(fwd.tgt_logits.length, 9);
  assert.equal(fwd.lead_logits.length, 27);
  assert.equal(fwd.wep_logits.length, 6);
  assert.ok(Number.isFinite(fwd.value) && fwd.value >= -1 && fwd.value <= 1);

  const samp = v7_sample_k_native(eng, net.raw_weights, net.cfg, 1, 4, 1.0, 123);
  assert.equal(samp.plans.length, 4);
  assert.equal(samp.actions.length, 48);

  const pure = create_agent('thornet-v7-pure');
  const m1 = pure.plan_turn(eng, 1, { seed: 7 });
  assert.equal(m1.length, 3);

  const h2 = create_agent('thornet-v7-h2', { time_budget_ms: 40 });
  const m2 = h2.plan_turn(eng, 2, { time_budget_ms: 40, seed: 9 });
  assert.equal(m2.length, 3);
});
