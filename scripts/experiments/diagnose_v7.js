'use strict';

/**
 * Diagnóstico científico do ThorNet-v7 vs AlphaStar v5:
 *   1. Throughput real na busca (evals Stage 1 + as_evals Stage 2 @ 100ms e 500ms)
 *   2. Latência isolada do forward (single vs pair)
 *   3. Calibração real do Value Head V(s) (sign accuracy & MSE em partidas reais de v5-100ms vs v7-100ms)
 */

const { performance } = require('node:perf_hooks');
const { BattleEngine, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const {
  alphastar_forward_native,
  v7_forward_native,
  run_super_hybrid_alphastar_native,
  run_super_hybrid_v7_native,
  v7_sample_k_native,
} = require('../../engine/native/index.js');
const { load_alphastar_net, decode_alphastar_plan } = require('../../agents/rl/alphastar_net.js');
const { load_v7_net, DEFAULT_V7_JSON_PATH, DEFAULT_V7_BC_JSON_PATH } = require('../../agents/rl/thornet_v7_agent.js');
const { create_agent, load_evolved_weights } = require('../../agents/registry.js');
const { generate_candidates } = require('../../agents/search/tactical_eval.js');
const { generate_surgical_tactical_seeds } = require('../../agents/search/surgical_seeds.js');
const { CompactMLP } = require('../../agents/hybrid/nn_core.js');
const { DEFAULT_NNUE_V7_MODEL_PATH } = require('../../agents/hybrid/nnue_v7_distill.js');
const fs = require('node:fs');

function main() {
  const v5 = load_alphastar_net();
  const v7 = load_v7_net(DEFAULT_V7_JSON_PATH);
  const v7bc = load_v7_net(DEFAULT_V7_BC_JSON_PATH);
  const weights = load_evolved_weights();
  const nnData = JSON.parse(fs.readFileSync(DEFAULT_NNUE_V7_MODEL_PATH, 'utf8'));
  const mlp = CompactMLP.fromJSON(nnData.network || nnData);
  const nnSizes = Int32Array.from(mlp.sizes);
  const nnParams = mlp.get_flat_params();

  // 1. Compare single-state forward latency & search evals/turn
  const agentV5 = create_agent('alphastar-pure');
  const agentV7 = create_agent('thornet-v7-pure');
  const rng0 = mulberry32(777);
  const scen = generate_scenario(1, rng0);
  const l1 = agentV5.choose_loadout({ equipe: 1, seed: 11, rng: rng0 });
  const l2 = agentV7.choose_loadout({ equipe: 2, seed: 12, rng: rng0 });
  const eng0 = new BattleEngine({
    team1_choices: { ...l1, equipe: 1, scenario: scen },
    team2_choices: { ...l2, equipe: 2, scenario: scen },
    version: 'v2',
  });

  // Warmup
  for (let i = 0; i < 20; i++) {
    alphastar_forward_native(eng0, v5.raw_weights, 1);
    v7_forward_native(eng0, v7.raw_weights, v7.cfg, 1);
  }
  let t0 = performance.now();
  for (let i = 0; i < 300; i++) alphastar_forward_native(eng0, v5.raw_weights, 1);
  const v5_ms = (performance.now() - t0) / 300;
  t0 = performance.now();
  for (let i = 0; i < 300; i++) v7_forward_native(eng0, v7.raw_weights, v7.cfg, 1);
  const v7_ms = (performance.now() - t0) / 300;
  console.log(`[LATENCY] v5_forward=${v5_ms.toFixed(3)}ms | v7_forward=${v7_ms.toFixed(3)}ms | ratio=${(v7_ms / v5_ms).toFixed(2)}x`);

  // Search evals @ 100ms & 500ms
  for (const budget of [100, 500]) {
    const r = mulberry32(123);
    const my_heur = generate_candidates(eng0, 1, 12, r);
    const opp_heur = generate_candidates(eng0, 2, 10, r);
    const my_surg = generate_surgical_tactical_seeds(eng0, 1, 6);
    const opp_surg = generate_surgical_tactical_seeds(eng0, 2, 4);
    const v7s1 = v7_sample_k_native(eng0, v7.raw_weights, v7.cfg, 1, 4, 1.0, 1).plans;
    const v7s2 = v7_sample_k_native(eng0, v7.raw_weights, v7.cfg, 2, 4, 1.0, 2).plans;

    const r5 = run_super_hybrid_alphastar_native({
      eng: eng0, my_seeds: [...my_surg, ...my_heur], opp_seeds: [...opp_surg, ...opp_heur],
      weights, nn_sizes: nnSizes, nn_params: nnParams, nn_blend: 0.70,
      as_weights: v5.raw_weights, as_value_blend: 0.45, h2_weight: 0.32,
      team: 1, time_budget_ms: budget, seed: 42, pop_size: 28, top_k: 10, threads: 1, flags: 1,
    });
    const r7 = run_super_hybrid_v7_native({
      eng: eng0, my_seeds: [...v7s1, ...my_surg, ...my_heur], opp_seeds: [...v7s2, ...opp_surg, ...opp_heur],
      weights, nn_sizes: nnSizes, nn_params: nnParams, nn_blend: 0.70,
      v7_weights: v7.raw_weights, v7_cfg: v7.cfg, as_value_blend: 0.45, h2_weight: 0.32,
      team: 1, time_budget_ms: budget, seed: 42, pop_size: 28, top_k: 10, threads: 1, flags: 1,
    });
    console.log(
      `[SEARCH @${budget}ms] v5: stage1=${r5.evals} stage2_nn=${r5.as_evals} | v7: stage1=${r7.evals} stage2_nn=${r7.as_evals}`
    );
  }

  // 2. Value head calibration across 60 real pure games (20 per scenario)
  const samples = [];
  for (let g = 0; g < 60; g++) {
    const cen = g % 3;
    const rng = mulberry32(5000 + g * 31);
    const scenario = generate_scenario(cen, rng);
    const la = agentV7.choose_loadout({ equipe: 1, seed: g * 7 + 1, rng });
    const lb = agentV5.choose_loadout({ equipe: 2, seed: g * 7 + 2, rng });
    const eng = new BattleEngine({
      team1_choices: { ...la, equipe: 1, scenario },
      team2_choices: { ...lb, equipe: 2, scenario },
      version: 'v2',
    });
    const traj = [];
    for (let turn = 1; turn <= 30 && !eng.outcome; turn++) {
      const f5a = alphastar_forward_native(eng, v5.raw_weights, 1);
      const f5b = alphastar_forward_native(eng, v5.raw_weights, 2);
      const f7a = v7_forward_native(eng, v7.raw_weights, v7.cfg, 1);
      const f7b = v7_forward_native(eng, v7.raw_weights, v7.cfg, 2);
      const f7bca = v7_forward_native(eng, v7bc.raw_weights, v7bc.cfg, 1);
      const f7bcb = v7_forward_native(eng, v7bc.raw_weights, v7bc.cfg, 2);
      traj.push({
        cen,
        turn,
        v5: 0.5 * (f5a.value - f5b.value),
        v7: 0.5 * (f7a.value - f7b.value),
        v7bc: 0.5 * (f7bca.value - f7bcb.value),
      });
      const m1 = agentV7.plan_turn(eng, 1, { seed: g * 100 + turn * 2 + 1 });
      const m2 = agentV5.plan_turn(eng, 2, { seed: g * 100 + turn * 2 + 2 });
      eng.resolve_turn(m1, m2);
    }
    const z = (eng.outcome === 'team1' || eng.outcome === 'team1_win') ? 1 : ((eng.outcome === 'team2' || eng.outcome === 'team2_win') ? -1 : 0);
    if (z !== 0) {
      for (const s of traj) samples.push({ ...s, z });
    }
  }

  function stats(key, subset) {
    let mse = 0, ok = 0, absSum = 0;
    for (const s of subset) {
      const p = s[key];
      mse += (p - s.z) * (p - s.z);
      if ((p > 0 && s.z > 0) || (p < 0 && s.z < 0)) ok += 1;
      absSum += Math.abs(p);
    }
    const n = subset.length || 1;
    return { acc: (ok / n * 100).toFixed(1), mse: (mse / n).toFixed(4), meanAbs: (absSum / n).toFixed(3) };
  }

  console.log(`\n[VALUE CALIBRATION] n=${samples.length} states (decisive games)`);
  for (const [label, pred] of [
    ['ALL', () => true],
    ['C0 (vazio)', (s) => s.cen === 0],
    ['C1 (asteroides)', (s) => s.cen === 1],
    ['C2 (buraco negro)', (s) => s.cen === 2],
    ['Turnos 1-3', (s) => s.turn <= 3],
    ['Turnos 4-7', (s) => s.turn >= 4 && s.turn <= 7],
    ['Turnos 8+', (s) => s.turn >= 8],
  ]) {
    const sub = samples.filter(pred);
    const s5 = stats('v5', sub);
    const s7 = stats('v7', sub);
    const s7b = stats('v7bc', sub);
    console.log(
      `  ${label.padEnd(18)} (n=${String(sub.length).padStart(3)}) | ` +
      `v5: acc=${s5.acc}% mse=${s5.mse} |V|=${s5.meanAbs} | ` +
      `v7-bc: acc=${s7b.acc}% mse=${s7b.mse} | ` +
      `v7: acc=${s7.acc}% mse=${s7.mse} |V|=${s7.meanAbs}`
    );
  }
}

main();
