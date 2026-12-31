'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { BattleEngine, generate_scenario, mulberry32, WEAPONS } = require('../engine/js/index.js');
const {
  is_native_available,
  v6_forward_native,
  v6_sample_k_native,
  v6_predict_q_matrix_native,
} = require('../engine/native/index.js');
const {
  create_v6_pure_agent,
  create_v6_qsearch_agent,
  create_v6_super_hybrid_agent,
} = require('../agents/rl/alphazero_v6_agent.js');

function build_synthetic_v6_model(dir) {
  const D = 32;
  const H = 2;
  const L = 1;
  const FF = 64;
  const VB = 11;
  const Q = 16;
  const block_stride = D + 3 * D * D + 3 * D + D * D + D + D + FF * D + FF * D + D * FF;
  const total =
    12 * D +
    D * 20 + D + D +
    L * block_stride +
    D +
    64 * 24 + 3 * 8 + 2 * 4 + 9 * 12 + D * 48 + D +
    64 * D + 64 + 3 * D + 3 + 2 * D + 2 + 9 * D + 9 +
    D * D + D + VB * D + VB +
    Q * D + Q + Q * (144 + Q) + Q + Q * Q + Q + Q * (144 + Q) + Q + Q * Q + Q + Q + 1 + Q + 1;

  const weights = new Float32Array(total);
  const rng = mulberry32(77);
  for (let i = 0; i < total; i += 1) {
    weights[i] = (rng() - 0.5) * 0.1;
  }
  const bin_path = path.join(dir, 'tiny_v6.bin');
  const json_path = path.join(dir, 'tiny_v6.json');
  fs.writeFileSync(bin_path, Buffer.from(weights.buffer));
  fs.writeFileSync(
    json_path,
    JSON.stringify({
      version: 6,
      preset: 'tiny-test',
      d_model: D,
      n_heads: H,
      n_layers: L,
      value_bins: VB,
      q_dim: Q,
      params: total,
      bin_file: 'tiny_v6.bin',
      tensors: {
        'blocks.0.w_gate.weight': { offset: 0, shape: [FF, D], len: FF * D },
      },
    })
  );
  return { json_path, weights, cfg: Int32Array.from([D, H, L, FF, VB, Q]) };
}

function make_test_engine() {
  const rng = mulberry32(101);
  const scenario = generate_scenario(0, rng);
  const ships = [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ];
  return new BattleEngine({
    team1_choices: { equipe: 1, raca: 1, scenario, ships },
    team2_choices: { equipe: 2, raca: 2, scenario, ships },
    version: 'v2',
  });
}

test('V6NetCPP native forward, sample_k, bilinear Q matrix, and agents work end-to-end', (t) => {
  if (!is_native_available()) {
    t.skip('Addon nativo C++ não compilado');
    return;
  }
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'thor-v6-test-'));
  try {
    const { json_path, weights, cfg } = build_synthetic_v6_model(tmp);
    const eng = make_test_engine();

    const fwd = v6_forward_native(eng, weights, cfg, 1);
    assert.ok(Number.isFinite(fwd.value));
    assert.ok(fwd.value >= -1.0001 && fwd.value <= 1.0001);
    assert.equal(fwd.move_logits.length, 3 * 64);
    assert.equal(fwd.pooled.length, 32);

    const s1 = v6_sample_k_native(eng, weights, cfg, 1, 4, 1.0, 11);
    const s2 = v6_sample_k_native(eng, weights, cfg, 2, 4, 1.0, 22);
    assert.equal(s1.plans.length, 4);
    assert.equal(s1.actions.length, 4 * 12);

    const qmat = v6_predict_q_matrix_native(weights, cfg, s1.pooled, s1.actions, 4, s2.actions, 4);
    assert.equal(qmat.length, 4);
    assert.equal(qmat[0].length, 4);
    for (const row of qmat) {
      for (const v of row) {
        assert.ok(Number.isFinite(v) && v >= -1.0001 && v <= 1.0001);
      }
    }

    const pure = create_v6_pure_agent({ model_path: json_path });
    const qsearch = create_v6_qsearch_agent({ model_path: json_path, k_my: 4, m_opp: 4 });
    const sup = create_v6_super_hybrid_agent({
      model_path: json_path,
      nn_blend: 0,
      my_neural_seeds: 4,
      opp_neural_seeds: 4,
      pop_size: 10,
      top_k: 4,
    });

    const p1 = pure.plan_turn(eng, 1, { seed: 1 });
    const p2 = qsearch.plan_turn(eng, 1, { seed: 2 });
    const p3 = sup.plan_turn(eng, 1, { time_budget_ms: 40, seed: 3 });
    assert.equal(p1.length, 3);
    assert.equal(p2.length, 3);
    assert.equal(p3.length, 3);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
