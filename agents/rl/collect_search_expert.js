'use strict';

/**
 * Coletor CPU -> GPU de Expert Iteration (AlphaZero-style):
 * Roda partidas reais da busca C++17 `alphastar-h2` (Double Oracle + H=2 + NNUE v6 + AVX2)
 * nos 3 cenários e em loadouts diversificados (incluindo M1, Torpedo Triplo, EMP, M5),
 * projeta cada plano contínuo de busca no token discreto exato (move_bin_64, tgt_3, wep_2, aim_9)
 * e calcula o retorno descontado G_t na escala exata do PPO de `thorvarium_py.cpp`.
 *
 * Uso:
 *   node agents/rl/collect_search_expert.js --games 1000 --budget 160 --workers 8
 *   PYTHONPATH=. .venv/bin/python gpu_pack/pack_expert_npz.py
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, ARENA, WEAPONS, generate_scenario, clamp, mulberry32 } = require('../../engine/js/index.js');
const { create_agent, load_evolved_loadouts } = require('../registry.js');
const { encode_obs, load_alphastar_net } = require('./alphastar_net.js');
const { is_native_available, alphastar_forward_native } = require('../../engine/native/index.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const OUT_DIR = path.join(ROOT_DIR, 'gpu_pack');
const RINGS_64 = [0.20, 0.45, 0.72, 0.96];

const DIVERSE_LOADOUTS = [
  [
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
  ],
  [
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
  ],
  [
    { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
  ],
  [
    { model: 1, arma1: WEAPONS.EMP, arma2: WEAPONS.LASER },
    { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
  ],
  [
    { model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.SHIELD },
  ],
];

function choose_expert_loadout(equipe, rng, evolved, forced_cen) {
  let ships;
  if (evolved && rng() < 0.55) {
    ships = pick_evolved_loadout(evolved, equipe, rng).ships;
  } else {
    ships = DIVERSE_LOADOUTS[Math.floor(rng() * DIVERSE_LOADOUTS.length)].map((s) => ({ ...s }));
  }
  return {
    equipe,
    raca: rng() < 0.5 ? 1 : 2,
    scenario: generate_scenario(forced_cen, rng),
    ships,
  };
}

/**
 * Inversão exata: mapeia plano contínuo da busca C++ para os tokens discretos [3, 4]
 * (move_bin 0..63, tgt 0..2, wep 0..1, aim 0..8) compatíveis com ThorvariumAlphaStarNet v4/v5.
 */
function encode_plan_to_discrete(eng, team, moves) {
  const act = new Int32Array(12);
  const flip = team === 2 ? -1.0 : 1.0;
  const base = team === 1 ? 1 : 4;
  const opp_base = team === 1 ? 4 : 1;
  const by_id = new Map();
  for (const m of moves || []) by_id.set(m.ship_id, m);

  const alive_opp = [];
  for (let e = 0; e < 3; e += 1) {
    const es = eng.ships.get(opp_base + e);
    if (es && es.alive) alive_opp.push({ idx: e, ship: es });
  }

  for (let k = 0; k < 3; k += 1) {
    const sid = base + k;
    const s = eng.ships.get(sid);
    const m = by_id.get(sid);
    if (!s || !s.alive || s.disabled || !m || alive_opp.length === 0) {
      continue;
    }

    // 1. Melhor move_bin (0..63) minimizando distância euclidiana após clamp na arena
    let best_bin = 0;
    let best_md = Infinity;
    for (let bin = 0; bin < 64; bin += 1) {
      const rad = RINGS_64[Math.floor(bin / 16)];
      const ang = ((bin % 16) / 16.0) * 2.0 * Math.PI;
      let nx = clamp(s.x + Math.cos(ang) * rad * flip * s.speed, ARENA.min_x, ARENA.max_x);
      let ny = clamp(s.y + Math.sin(ang) * rad * flip * s.speed, ARENA.min_y, ARENA.max_y);
      const d = Math.hypot(nx - s.x, ny - s.y);
      if (d > s.speed && d > 1e-6) {
        nx = clamp(s.x + (nx - s.x) * (s.speed / d), ARENA.min_x, ARENA.max_x);
        ny = clamp(s.y + (ny - s.y) * (s.speed / d), ARENA.min_y, ARENA.max_y);
      }
      const err = (nx - m.x) * (nx - m.x) + (ny - m.y) * (ny - m.y);
      if (err < best_md) {
        best_md = err;
        best_bin = bin;
      }
    }

    // 2. Slot de arma (0 ou 1)
    const ws = m.arma === s.arma2 && m.arma !== s.arma1 ? 1 : 0;

    // 3. Melhor par (tgt_idx, aim_mode 0..8) minimizando distância até (m.tx, m.ty)
    let best_ti = alive_opp[0].idx;
    let best_am = 0;
    let best_ad = Infinity;
    for (const { idx: ti, ship: tgt } of alive_opp) {
      const ex = tgt.cloaked ? tgt.prev_x : tgt.x;
      const ey = tgt.cloaked ? tgt.prev_y : tgt.y;
      const vx = ex - tgt.prev_x;
      const vy = ey - tgt.prev_y;
      const los_x = ex - s.x;
      const los_y = ey - s.y;
      const los_d = Math.max(1.0, Math.hypot(los_x, los_y));
      const ux = los_x / los_d;
      const uy = los_y / los_d;
      const px = -uy;
      const py = ux;

      for (let am = 0; am < 9; am += 1) {
        let ax = ex;
        let ay = ey;
        if (am === 1) { ax = ex + vx * 0.25; ay = ey + vy * 0.25; }
        else if (am === 2) { ax = ex + vx * 0.55; ay = ey + vy * 0.55; }
        else if (am === 3) { ax = ex + vx * 0.90; ay = ey + vy * 0.90; }
        else if (am === 4) { ax = ex + px * 45.0; ay = ey + py * 45.0; }
        else if (am === 5) { ax = ex - px * 45.0; ay = ey - py * 45.0; }
        else if (am === 6) { ax = ex + px * 95.0; ay = ey + py * 95.0; }
        else if (am === 7) { ax = ex - px * 95.0; ay = ey - py * 95.0; }
        else if (am === 8) { ax = ex - ux * 45.0; ay = ey - uy * 45.0; }
        const tx = clamp(Math.round(ax), ARENA.min_x, ARENA.max_x);
        const ty = clamp(Math.round(ay), ARENA.min_y, ARENA.max_y);
        const err = (tx - m.tx) * (tx - m.tx) + (ty - m.ty) * (ty - m.ty);
        if (err < best_ad) {
          best_ad = err;
          best_ti = ti;
          best_am = am;
        }
      }
    }

    act[k * 4 + 0] = best_bin;
    act[k * 4 + 1] = best_ti;
    act[k * 4 + 2] = ws;
    act[k * 4 + 3] = best_am;
  }
  return act;
}

function team_hp(eng, team) {
  let sum = 0;
  for (const s of eng.ships.values()) {
    if (s.alive && s.team === team) sum += Math.max(0, s.hp);
  }
  return sum;
}

if (!isMainThread && require.main === module) {
  const { jobs, budget_ms, evolved_loadouts } = workerData;
  const agent = create_agent('alphastar-h2', { threads: 1, evolved_loadouts });
  const net = load_alphastar_net();
  const use_cpp = is_native_available() && net && net.raw_weights;

  const obs_chunks = [];
  const act_chunks = [];
  const val_chunks = [];
  let games_done = 0;

  for (const job of jobs) {
    const rng = mulberry32(job.seed);
    const cen = job.seed % 10 < 4 ? 0 : job.seed % 10 < 7 ? 1 : 2;
    const c1 = choose_expert_loadout(1, rng, evolved_loadouts, cen);
    const c2 = choose_expert_loadout(2, rng, evolved_loadouts, cen);
    c2.scenario = c1.scenario;
    const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });

    const steps = [];
    for (let t = 0; t < 32 && !eng.outcome; t += 1) {
      const obs1 = encode_obs(eng, 1, 20);
      const obs2 = encode_obs(eng, 2, 20);
      const hp1_0 = team_hp(eng, 1);
      const hp2_0 = team_hp(eng, 2);

      let v1_prior = 0;
      let v2_prior = 0;
      if (use_cpp) {
        v1_prior = alphastar_forward_native(eng, net.raw_weights, 1).value;
        v2_prior = alphastar_forward_native(eng, net.raw_weights, 2).value;
      }

      const m1 = agent.plan_turn(eng, 1, { time_budget_ms: budget_ms, seed: job.seed * 67 + t * 2 + 1, rng });
      const m2 = agent.plan_turn(eng, 2, { time_budget_ms: budget_ms, seed: job.seed * 67 + t * 2 + 2, rng });
      const act1 = encode_plan_to_discrete(eng, 1, m1);
      const act2 = encode_plan_to_discrete(eng, 2, m2);

      eng.resolve_turn(m1, m2);

      const hp1_1 = team_hp(eng, 1);
      const hp2_1 = team_hp(eng, 2);
      const r1 = ((hp2_0 - hp2_1) - (hp1_0 - hp1_1)) / 2400.0;
      steps.push({ obs1, obs2, act1, act2, r1, v1_prior, v2_prior });
    }

    // Retorno descontado exato (gamma = 0.99) na mesma escala do PPO em thorvarium_py.cpp!
    let term1 = 0.0;
    if (eng.outcome === 'team1') term1 = 1.0;
    else if (eng.outcome === 'team2') term1 = -1.0;
    else {
      term1 = clamp((team_hp(eng, 1) - team_hp(eng, 2)) / 2400.0, -0.45, 0.45);
    }

    const g1_arr = new Float32Array(steps.length);
    let g1 = term1;
    for (let i = steps.length - 1; i >= 0; i -= 1) {
      g1 = steps[i].r1 + 0.99 * g1;
      g1_arr[i] = g1;
    }

    // Mantém apenas transições de partidas decisivas ou longas; ambos os lados são experts H=2!
    for (let i = 0; i < steps.length; i += 1) {
      const st = steps[i];
      const v1_tgt = 0.78 * g1_arr[i] + 0.22 * st.v1_prior;
      const v2_tgt = 0.78 * -g1_arr[i] + 0.22 * st.v2_prior;
      obs_chunks.push(st.obs1, st.obs2);
      act_chunks.push(st.act1, st.act2);
      val_chunks.push(v1_tgt, v2_tgt);
    }

    games_done += 1;
    if (games_done % 25 === 0) {
      parentPort.postMessage({ type: 'progress', games: 25 });
    }
  }

  const N = val_chunks.length;
  const obs_flat = new Float32Array(N * 240);
  const act_flat = new Int32Array(N * 12);
  const val_flat = new Float32Array(N);
  for (let i = 0; i < N; i += 1) {
    obs_flat.set(obs_chunks[i], i * 240);
    act_flat.set(act_chunks[i], i * 12);
    val_flat[i] = val_chunks[i];
  }
  parentPort.postMessage(
    { type: 'done', N, obs_buf: obs_flat.buffer, act_buf: act_flat.buffer, val_buf: val_flat.buffer },
    [obs_flat.buffer, act_flat.buffer, val_flat.buffer]
  );
} else if (require.main === module) {
  const args = process.argv.slice(2);
  let games = 800;
  let budget_ms = 160;
  let workers = Math.min(8, os.cpus().length);
  let seed0 = 510001;
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === '--games' && args[i + 1]) games = Math.max(8, Number(args[++i]) || 800);
    else if (args[i] === '--budget' && args[i + 1]) budget_ms = Math.max(40, Number(args[++i]) || 160);
    else if (args[i] === '--workers' && args[i + 1]) workers = Math.max(1, Number(args[++i]) || 8);
    else if (args[i] === '--seed' && args[i + 1]) seed0 = Number(args[++i]) || 510001;
  }

  const evolved_loadouts = load_evolved_loadouts();
  const buckets = Array.from({ length: Math.min(workers, games) }, () => []);
  for (let i = 0; i < games; i += 1) {
    buckets[i % buckets.length].push({ seed: seed0 + i * 13 });
  }

  const t0 = performance.now();
  let completed_games = 0;
  console.log(`[Collect Search Expert] Coletando ${games} partidas alphastar-h2 @ ${budget_ms}ms em ${buckets.length} workers...`);

  Promise.all(
    buckets.map(
      (jobs) =>
        new Promise((resolve, reject) => {
          const w = new Worker(__filename, { workerData: { jobs, budget_ms, evolved_loadouts } });
          w.on('message', (msg) => {
            if (msg.type === 'progress') {
              completed_games += msg.games;
              const sec = (performance.now() - t0) / 1000;
              console.log(`  Progresso: ${completed_games}/${games} partidas (${sec.toFixed(1)}s)`);
            } else if (msg.type === 'done') {
              resolve(msg);
            }
          });
          w.on('error', reject);
        })
    )
  ).then((parts) => {
    const total_n = parts.reduce((a, p) => a + p.N, 0);
    const obs_all = new Float32Array(total_n * 240);
    const act_all = new Int32Array(total_n * 12);
    const val_all = new Float32Array(total_n);
    let off = 0;
    for (const p of parts) {
      obs_all.set(new Float32Array(p.obs_buf), off * 240);
      act_all.set(new Int32Array(p.act_buf), off * 12);
      val_all.set(new Float32Array(p.val_buf), off);
      off += p.N;
    }

    fs.mkdirSync(OUT_DIR, { recursive: true });
    fs.writeFileSync(path.join(OUT_DIR, 'expert_obs.f32'), Buffer.from(obs_all.buffer));
    fs.writeFileSync(path.join(OUT_DIR, 'expert_act.i32'), Buffer.from(act_all.buffer));
    fs.writeFileSync(path.join(OUT_DIR, 'expert_val.f32'), Buffer.from(val_all.buffer));
    fs.writeFileSync(
      path.join(OUT_DIR, 'expert_meta.json'),
      JSON.stringify({ samples: total_n, games, budget_ms, created_at: new Date().toISOString() }, null, 2)
    );
    const sec = (performance.now() - t0) / 1000;
    console.log(`[Collect Search Expert] Concluído! ${total_n.toLocaleString()} transições salvas em gpu_pack/expert_*.bin (${sec.toFixed(1)}s)`);
  });
}
