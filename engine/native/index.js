'use strict';

const fs = require('node:fs');
const path = require('node:path');

const ADDON_PATH = path.join(__dirname, 'thorvarium_native.node');
const STATE_DOUBLES = 187;
const MOVE_DOUBLES = 7;

let native = null;
if (fs.existsSync(ADDON_PATH)) {
  try {
    native = require(ADDON_PATH);
  } catch (_) {
    native = null;
  }
}

function is_native_available() {
  return native !== null;
}

function pack_engine_state(eng) {
  const buf = new Float64Array(STATE_DOUBLES);
  buf[0] = eng.round || 1;
  buf[1] =
    eng.outcome === 'team1' || eng.outcome === 'team1_win'
      ? 1
      : eng.outcome === 'team2' || eng.outcome === 'team2_win'
        ? 2
        : eng.outcome === 'draw'
          ? 3
          : 0;
  const sc = eng.scenario || { cenario: 0, asteroids: [], black_hole: null };
  buf[2] = sc.cenario || 0;
  const asts = Array.isArray(sc.asteroids) ? sc.asteroids : [];
  buf[3] = Math.min(12, asts.length);
  buf[4] = sc.black_hole ? 1 : 0;
  buf[5] = sc.black_hole ? sc.black_hole.x : 0;
  buf[6] = sc.black_hole ? sc.black_hole.y : 0;

  const dests = (sc.black_hole && sc.black_hole.destinations) || {};
  for (let i = 1; i <= 6; i += 1) {
    const px = dests[`pbx${i}`];
    const py = dests[`pby${i}`];
    buf[7 + (i - 1) * 2] = px !== undefined ? px : Number.NaN;
    buf[8 + (i - 1) * 2] = py !== undefined ? py : Number.NaN;
  }

  for (let i = 1; i <= 6; i += 1) {
    const s = eng.ships.get(i);
    if (!s) continue;
    const off = 19 + (i - 1) * 18;
    buf[off] = s.id;
    buf[off + 1] = s.team;
    buf[off + 2] = s.model;
    buf[off + 3] = s.arma1;
    buf[off + 4] = s.arma2;
    buf[off + 5] = s.hp;
    buf[off + 6] = s.max_hp;
    buf[off + 7] = s.speed;
    buf[off + 8] = s.x;
    buf[off + 9] = s.y;
    buf[off + 10] = s.prev_x ?? s.x;
    buf[off + 11] = s.prev_y ?? s.y;
    buf[off + 12] = s.rotation;
    buf[off + 13] = s.alive ? 1 : 0;
    buf[off + 14] = s.shield ? 1 : 0;
    buf[off + 15] = s.cloaked ? 1 : 0;
    buf[off + 16] = s.can_cloak ? 1 : 0;
    buf[off + 17] = s.disabled ? 1 : 0;
  }

  for (let k = 0; k < Math.min(12, asts.length); k += 1) {
    const off = 127 + k * 3;
    buf[off] = asts[k].x;
    buf[off + 1] = asts[k].y;
    buf[off + 2] = asts[k].frame || 1;
  }

  for (let i = 1; i <= 6; i += 1) {
    const s = eng.ships.get(i);
    if (!s) continue;
    const off = 163 + (i - 1) * 4;
    buf[off] = s.prev_dx || 0;
    buf[off + 1] = s.prev_dy || 0;
    buf[off + 2] = s.prev_hp !== undefined ? s.prev_hp : s.hp;
    buf[off + 3] = s.last_arma || 0;
  }

  return buf;
}

function pack_moves_list(moves, team) {
  const buf = new Float64Array(3 * MOVE_DOUBLES);
  const base_id = team === 1 ? 1 : 4;
  const by_id = new Map();
  for (const m of moves || []) by_id.set(m.ship_id, m);
  for (let k = 0; k < 3; k += 1) {
    const m = by_id.get(base_id + k);
    if (!m) continue;
    const off = k * MOVE_DOUBLES;
    buf[off] = m.ship_id;
    buf[off + 1] = m.x;
    buf[off + 2] = m.y;
    buf[off + 3] = m.rotation;
    buf[off + 4] = m.arma;
    buf[off + 5] = m.tx;
    buf[off + 6] = m.ty;
  }
  return buf;
}

function pack_plans_batch(plans, team) {
  const buf = new Float64Array(plans.length * 21);
  for (let i = 0; i < plans.length; i += 1) {
    buf.set(pack_moves_list(plans[i], team), i * 21);
  }
  return buf;
}

function unpack_plan_from_buf(buf, offset) {
  const out = [];
  for (let k = 0; k < 3; k += 1) {
    const o = offset + k * MOVE_DOUBLES;
    const sid = Math.round(buf[o]);
    if (sid <= 0) continue;
    out.push({
      ship_id: sid,
      x: buf[o + 1],
      y: buf[o + 2],
      rotation: buf[o + 3],
      arma: Math.round(buf[o + 4]),
      tx: buf[o + 5],
      ty: buf[o + 6],
    });
  }
  return out;
}

function pack_eval_weights(w) {
  return Float64Array.from([
    w.hp_own,
    w.hp_enemy,
    w.alive_bonus,
    w.low_hp_enemy_bonus,
    w.disabled_enemy_bonus,
    w.disabled_own_penalty,
    w.cloak_ready_bonus,
    w.center_control,
    w.aoe_spread_penalty,
    w.hazard_penalty,
  ]);
}

function simulate_turn_native(eng, team1_moves, team2_moves) {
  if (!native) throw new Error('Addon nativo C++ não compilado');
  const st = pack_engine_state(eng);
  const m1 = pack_moves_list(team1_moves, 1);
  const m2 = pack_moves_list(team2_moves, 2);
  native.simulateTurn(st, m1, m2);

  const ships = [];
  for (let i = 1; i <= 6; i += 1) {
    const off = 19 + (i - 1) * 18;
    ships.push({
      id: Math.round(st[off]),
      team: Math.round(st[off + 1]),
      hp: st[off + 5],
      x: st[off + 8],
      y: st[off + 9],
      alive: st[off + 13] > 0.5,
      disabled: st[off + 17] > 0.5,
      cloaked: st[off + 15] > 0.5,
      can_cloak: st[off + 16] > 0.5,
    });
  }
  const outcome_code = Math.round(st[1]);
  const outcome =
    outcome_code === 1 ? 'team1' : outcome_code === 2 ? 'team2' : outcome_code === 3 ? 'draw' : null;
  return { round: Math.round(st[0]), outcome, ships };
}

function run_double_oracle_native({
  eng,
  my_seeds,
  opp_seeds,
  weights,
  nn_sizes = null,
  nn_params = null,
  nn_blend = 0,
  team = 1,
  time_budget_ms = 50,
  seed = 1,
  pop_size = 16,
  top_k = 6,
  horizon = 1,
  threads = 1,
}) {
  if (!native) throw new Error('Addon nativo C++ não compilado');
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_seeds, team);
  const opp_buf = pack_plans_batch(opp_seeds, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const sizes_buf = nn_sizes ? Int32Array.from(nn_sizes) : new Int32Array(0);
  const params_buf = nn_params instanceof Float32Array ? nn_params : Float32Array.from(nn_params || []);

  const fn = horizon >= 2 && native.runDoubleOracleH2 ? native.runDoubleOracleH2 : native.runDoubleOracle;
  const res = fn(
    st,
    my_buf,
    opp_buf,
    w_buf,
    sizes_buf,
    params_buf,
    nn_blend,
    team,
    time_budget_ms,
    seed | 0,
    pop_size,
    top_k,
    threads
  );

  const plans = [];
  for (let i = 0; i < res.topK; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  const matrix = [];
  for (let i = 0; i < res.topK; i += 1) {
    const row = new Array(res.topM);
    for (let j = 0; j < res.topM; j += 1) {
      row[j] = res.matrix[i * res.topM + j];
    }
    matrix.push(row);
  }

  return { plans, matrix, evals: res.evals };
}

function eval_matrix_native(eng, my_plans, opp_plans, weights, team) {
  if (!native) throw new Error('Addon nativo C++ não compilado');
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_plans, team);
  const opp_buf = pack_plans_batch(opp_plans, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const flat = native.evalMatrix(st, my_buf, opp_buf, w_buf, team);
  const K = my_plans.length;
  const M = opp_plans.length;
  const matrix = [];
  for (let i = 0; i < K; i += 1) {
    const row = new Array(M);
    for (let j = 0; j < M; j += 1) row[j] = flat[i * M + j];
    matrix.push(row);
  }
  return matrix;
}

function run_sm_mcts_native(eng, my_plans, opp_plans, weights, { team = 1, time_budget_ms = 50, seed = 1, max_depth = 3, c_explore = 0.85 } = {}) {
  if (!native) throw new Error('Addon nativo C++ não compilado');
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_plans, team);
  const opp_buf = pack_plans_batch(opp_plans, enemy_team);
  const w_buf = pack_eval_weights(weights);
  return native.runSmMcts(st, my_buf, opp_buf, w_buf, team, time_budget_ms, seed | 0, max_depth, c_explore);
}

function alphastar_forward_native(eng, as_weights, team) {
  if (!native || !native.alphastarForward) return null;
  const st = pack_engine_state(eng);
  return native.alphastarForward(st, as_weights, team);
}

function run_double_oracle_alphastar_native({
  eng,
  my_seeds,
  opp_seeds,
  weights,
  nn_sizes = null,
  nn_params = null,
  nn_blend = 0,
  as_weights,
  as_value_blend = 0.65,
  h2_weight = 0.45,
  team = 1,
  time_budget_ms = 80,
  seed = 1,
  pop_size = 20,
  top_k = 6,
  threads = 1,
}) {
  if (!native || !native.runDoubleOracleAlphaStar) throw new Error('Addon nativo C++ AlphaStar não compilado');
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_seeds, team);
  const opp_buf = pack_plans_batch(opp_seeds, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const sizes_buf = nn_sizes ? Int32Array.from(nn_sizes) : new Int32Array(0);
  const params_buf = nn_params instanceof Float32Array ? nn_params : Float32Array.from(nn_params || []);

  const res = native.runDoubleOracleAlphaStar(
    st,
    my_buf,
    opp_buf,
    w_buf,
    sizes_buf,
    params_buf,
    nn_blend,
    as_weights,
    as_value_blend,
    h2_weight,
    team,
    time_budget_ms,
    seed | 0,
    pop_size,
    top_k,
    threads
  );

  const plans = [];
  for (let i = 0; i < res.topK; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  const matrix = [];
  for (let i = 0; i < res.topK; i += 1) {
    const row = new Array(res.topM);
    for (let j = 0; j < res.topM; j += 1) {
      row[j] = res.matrix[i * res.topM + j];
    }
    matrix.push(row);
  }
  return { plans, matrix, evals: res.evals, as_evals: res.asEvals };
}

function run_sm_mcts_alphastar_native({
  eng,
  my_seeds,
  opp_seeds,
  weights,
  nn_sizes = null,
  nn_params = null,
  nn_blend = 0,
  as_weights,
  as_value_blend = 0.35,
  team = 1,
  time_budget_ms = 500,
  seed = 1,
  root_k = 10,
  max_depth = 8,
  threads = 1,
}) {
  if (!native || !native.runSmMctsAlphaStar) {
    throw new Error('Addon nativo C++ SM-MCTS AlphaStar não compilado');
  }
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_seeds, team);
  const opp_buf = pack_plans_batch(opp_seeds, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const sizes_buf = nn_sizes ? Int32Array.from(nn_sizes) : new Int32Array(0);
  const params_buf = nn_params instanceof Float32Array ? nn_params : Float32Array.from(nn_params || []);

  const res = native.runSmMctsAlphaStar(
    st,
    my_buf,
    opp_buf,
    w_buf,
    sizes_buf,
    params_buf,
    nn_blend,
    as_weights,
    as_value_blend,
    team,
    time_budget_ms,
    seed | 0,
    root_k,
    max_depth,
    threads
  );

  const plans = [];
  for (let i = 0; i < res.topK; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  return {
    plans,
    strategy: Array.from(res.strategy),
    q_values: Array.from(res.qValues),
    visits: Array.from(res.visits),
    total_sims: res.totalSims,
    total_nodes: res.totalNodes,
    max_depth: res.maxDepth,
    as_evals: res.asEvals,
  };
}

function run_super_hybrid_alphastar_native({
  eng,
  my_seeds,
  opp_seeds,
  weights,
  nn_sizes = null,
  nn_params = null,
  nn_blend = 0,
  as_weights,
  as_weights_2 = null,
  ens_blend = 0,
  as_value_blend = 0.35,
  h2_weight = 0.32,
  team = 1,
  time_budget_ms = 500,
  seed = 1,
  pop_size = 28,
  top_k = 8,
  threads = 1,
  flags = 0,
}) {
  if (!native || !native.runSuperHybridAlphaStar) {
    throw new Error('Addon nativo C++ SuperHybrid AlphaStar não compilado');
  }
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_seeds, team);
  const opp_buf = pack_plans_batch(opp_seeds, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const sizes_buf = nn_sizes ? Int32Array.from(nn_sizes) : new Int32Array(0);
  const params_buf = nn_params instanceof Float32Array ? nn_params : Float32Array.from(nn_params || []);
  const w2_buf = as_weights_2 instanceof Float32Array ? as_weights_2 : new Float32Array(0);

  const res = native.runSuperHybridAlphaStar(
    st,
    my_buf,
    opp_buf,
    w_buf,
    sizes_buf,
    params_buf,
    nn_blend,
    as_weights,
    w2_buf,
    ens_blend,
    as_value_blend,
    h2_weight,
    team,
    time_budget_ms,
    seed | 0,
    pop_size,
    top_k,
    threads,
    flags | 0
  );

  const plans = [];
  for (let i = 0; i < res.topK; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  const matrix = [];
  for (let i = 0; i < res.topK; i += 1) {
    const row = new Array(res.topM);
    for (let j = 0; j < res.topM; j += 1) {
      row[j] = res.matrix[i * res.topM + j];
    }
    matrix.push(row);
  }
  return { plans, matrix, evals: res.evals, as_evals: res.asEvals };
}

function test_rm_plus_matrix_native(matrix, iters = 25000, seed = 42) {
  if (!native || !native.testRmPlusMatrix) {
    throw new Error('Addon nativo C++ testRmPlusMatrix não compilado');
  }
  const rows = matrix.length;
  const cols = matrix[0].length;
  const flat = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i += 1) {
    for (let j = 0; j < cols; j += 1) {
      flat[i * cols + j] = matrix[i][j];
    }
  }
  return Array.from(native.testRmPlusMatrix(flat, rows, cols, iters, seed | 0));
}

function v6_forward_native(eng, v6_weights, v6_cfg, team) {
  if (!native || !native.v6Forward) return null;
  const st = pack_engine_state(eng);
  return native.v6Forward(st, v6_weights, v6_cfg, team);
}

function v6_sample_k_native(eng, v6_weights, v6_cfg, team, k = 4, temp = 1.0, seed = 1) {
  if (!native || !native.v6SampleK) throw new Error('Addon nativo C++ v6SampleK não compilado');
  const st = pack_engine_state(eng);
  const res = native.v6SampleK(st, v6_weights, v6_cfg, team, k, temp, seed | 0);
  const plans = [];
  for (let i = 0; i < k; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  return {
    plans,
    actions: res.actions,
    pooled: res.pooled,
    value: res.value,
  };
}

function v6_predict_q_matrix_native(v6_weights, v6_cfg, pooled, my_actions, K, opp_actions, M) {
  if (!native || !native.v6PredictQMatrix) throw new Error('Addon nativo C++ v6PredictQMatrix não compilado');
  const flat = native.v6PredictQMatrix(v6_weights, v6_cfg, pooled, my_actions, K, opp_actions, M);
  const matrix = [];
  for (let i = 0; i < K; i += 1) {
    const row = new Array(M);
    for (let j = 0; j < M; j += 1) row[j] = flat[i * M + j];
    matrix.push(row);
  }
  return matrix;
}

function run_super_hybrid_v6_native({
  eng,
  my_seeds,
  opp_seeds,
  weights,
  nn_sizes = null,
  nn_params = null,
  nn_blend = 0,
  v6_weights,
  v6_cfg,
  as_weights_2 = null,
  ens_blend = 0,
  as_value_blend = 0.45,
  h2_weight = 0.32,
  team = 1,
  time_budget_ms = 500,
  seed = 1,
  pop_size = 28,
  top_k = 8,
  threads = 1,
  flags = 0,
}) {
  if (!native || !native.runSuperHybridV6) {
    throw new Error('Addon nativo C++ runSuperHybridV6 não compilado');
  }
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_seeds, team);
  const opp_buf = pack_plans_batch(opp_seeds, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const sizes_buf = nn_sizes ? Int32Array.from(nn_sizes) : new Int32Array(0);
  const params_buf = nn_params instanceof Float32Array ? nn_params : Float32Array.from(nn_params || []);
  const w2_buf = as_weights_2 instanceof Float32Array ? as_weights_2 : new Float32Array(0);

  const res = native.runSuperHybridV6(
    st,
    my_buf,
    opp_buf,
    w_buf,
    sizes_buf,
    params_buf,
    nn_blend,
    v6_weights,
    v6_cfg,
    w2_buf,
    ens_blend,
    as_value_blend,
    h2_weight,
    team,
    time_budget_ms,
    seed | 0,
    pop_size,
    top_k,
    threads,
    flags | 0
  );

  const plans = [];
  for (let i = 0; i < res.topK; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  const matrix = [];
  for (let i = 0; i < res.topK; i += 1) {
    const row = new Array(res.topM);
    for (let j = 0; j < res.topM; j += 1) {
      row[j] = res.matrix[i * res.topM + j];
    }
    matrix.push(row);
  }
  return { plans, matrix, evals: res.evals, as_evals: res.asEvals };
}

function v7_forward_native(eng, v7_weights, v7_cfg, team, h_prev = null) {
  if (!native || !native.v7Forward) return null;
  const st = pack_engine_state(eng);
  return h_prev ? native.v7Forward(st, v7_weights, v7_cfg, team, h_prev) : native.v7Forward(st, v7_weights, v7_cfg, team);
}

function v7_sample_k_native(eng, v7_weights, v7_cfg, team, k = 4, temp = 1.0, seed = 1, h_prev = null) {
  if (!native || !native.v7SampleK) throw new Error('Addon nativo C++ v7SampleK não compilado');
  const st = pack_engine_state(eng);
  const res = h_prev
    ? native.v7SampleK(st, v7_weights, v7_cfg, team, k, temp, seed | 0, h_prev)
    : native.v7SampleK(st, v7_weights, v7_cfg, team, k, temp, seed | 0);
  const plans = [];
  for (let i = 0; i < k; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  return {
    plans,
    actions: res.actions,
    value: res.value,
    h_next: res.h_next || null,
  };
}

function run_super_hybrid_v7_native({
  eng,
  my_seeds,
  opp_seeds,
  weights,
  nn_sizes = null,
  nn_params = null,
  nn_blend = 0,
  v7_weights,
  v7_cfg,
  as_weights_2 = null,
  ens_blend = 0,
  as_value_blend = 0.45,
  h2_weight = 0.32,
  team = 1,
  time_budget_ms = 500,
  seed = 1,
  pop_size = 28,
  top_k = 8,
  threads = 1,
  flags = 0,
}) {
  if (!native || !native.runSuperHybridV7) {
    throw new Error('Addon nativo C++ runSuperHybridV7 não compilado');
  }
  const enemy_team = team === 1 ? 2 : 1;
  const st = pack_engine_state(eng);
  const my_buf = pack_plans_batch(my_seeds, team);
  const opp_buf = pack_plans_batch(opp_seeds, enemy_team);
  const w_buf = pack_eval_weights(weights);
  const sizes_buf = nn_sizes ? Int32Array.from(nn_sizes) : new Int32Array(0);
  const params_buf = nn_params instanceof Float32Array ? nn_params : Float32Array.from(nn_params || []);
  const w2_buf = as_weights_2 instanceof Float32Array ? as_weights_2 : new Float32Array(0);

  const res = native.runSuperHybridV7(
    st,
    my_buf,
    opp_buf,
    w_buf,
    sizes_buf,
    params_buf,
    nn_blend,
    v7_weights,
    v7_cfg,
    w2_buf,
    ens_blend,
    as_value_blend,
    h2_weight,
    team,
    time_budget_ms,
    seed | 0,
    pop_size,
    top_k,
    threads,
    flags | 0
  );

  const plans = [];
  for (let i = 0; i < res.topK; i += 1) {
    plans.push(unpack_plan_from_buf(res.plans, i * 21));
  }
  const matrix = [];
  for (let i = 0; i < res.topK; i += 1) {
    const row = new Array(res.topM);
    for (let j = 0; j < res.topM; j += 1) {
      row[j] = res.matrix[i * res.topM + j];
    }
    matrix.push(row);
  }
  return { plans, matrix, evals: res.evals, as_evals: res.asEvals };
}

function set_fast_rollout_policy_native(params) {
  if (!native || !native.setFastRolloutPolicy) return false;
  if (!params) return native.setFastRolloutPolicy(null);
  const buf = params instanceof Float32Array ? params : Float32Array.from(params);
  return native.setFastRolloutPolicy(buf);
}

function set_stage2_nnue_native(sizes, params, blend = 0.0) {
  if (!native || !native.setStage2Nnue) return false;
  if (!sizes || !params || !(blend > 0)) return native.setStage2Nnue(null, null, 0.0);
  const sBuf = sizes instanceof Int32Array ? sizes : Int32Array.from(sizes);
  const pBuf = params instanceof Float32Array ? params : Float32Array.from(params);
  return native.setStage2Nnue(sBuf, pBuf, blend);
}

module.exports = {
  lab: (a) => native.lab(a),
  is_native_available,
  simulate_turn_native,
  run_double_oracle_native,
  run_double_oracle_alphastar_native,
  run_super_hybrid_alphastar_native,
  run_super_hybrid_v6_native,
  run_super_hybrid_v7_native,
  run_sm_mcts_alphastar_native,
  test_rm_plus_matrix_native,
  alphastar_forward_native,
  v6_forward_native,
  v6_sample_k_native,
  v6_predict_q_matrix_native,
  v7_forward_native,
  v7_sample_k_native,
  eval_matrix_native,
  run_sm_mcts_native,
  set_fast_rollout_policy_native,
  set_stage2_nnue_native,
  pack_engine_state,
  pack_moves_list,
};
