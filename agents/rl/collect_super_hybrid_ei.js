'use strict';

/**
 * Coleta partidas reais de `super-hybrid-v6` (3x3 Mini-Nash + AR Turn-2 + sementes táticas)
 * em formato binário bruto para Expert Iteration direto no Transformer `v5`.
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, generate_scenario, clamp, mulberry32 } = require('../../engine/js/index.js');
const { create_agent, load_evolved_loadouts } = require('../registry.js');
const { encode_obs, load_alphastar_net } = require('./alphastar_net.js');
const { is_native_available, alphastar_forward_native } = require('../../engine/native/index.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const RINGS_64 = [0.20, 0.45, 0.72, 0.96];

function team_hp(eng, team) {
  let sum = 0;
  for (const s of eng.ships.values()) {
    if (s.alive && s.team === team) sum += Math.max(0, s.hp);
  }
  return sum;
}

function encode_plan_to_discrete(eng, team, moves) {
  const act = new Int32Array(12);
  const flip = team === 2 ? -1.0 : 1.0;
  const base = team === 1 ? 1 : 4;
  const opp_base = team === 1 ? 4 : 1;
  const by_id = new Map();
  for (const m of moves || []) by_id.set(m.ship_id, m);

  for (let k = 0; k < 3; k += 1) {
    const s = eng.ships.get(base + k);
    const m = by_id.get(base + k);
    if (!s || !s.alive || !m) continue;

    // 1. Move bin (0..63)
    const dx = (m.x - s.x) * flip;
    const dy = (m.y - s.y) * flip;
    const r = Math.hypot(dx, dy) / Math.max(1, s.speed);
    let best_ring = 0;
    let best_rd = 1e9;
    for (let ri = 0; ri < 4; ri += 1) {
      const d = Math.abs(r - RINGS_64[ri]);
      if (d < best_rd) { best_rd = d; best_ring = ri; }
    }
    let ang = Math.atan2(dy, dx);
    if (ang < 0) ang += Math.PI * 2;
    const sector = Math.round((ang / (Math.PI * 2)) * 16) % 16;
    const bin = best_ring * 16 + sector;

    // 2. Target (0..2)
    let best_t = 0;
    let best_td = 1e9;
    for (let e = 0; e < 3; e += 1) {
      const es = eng.ships.get(opp_base + e);
      if (!es || !es.alive) continue;
      const d = Math.hypot(m.tx - es.x, m.ty - es.y);
      if (d < best_td) { best_td = d; best_t = e; }
    }
    const tgt_ship = eng.ships.get(opp_base + best_t);

    // 3. Weapon slot (0 or 1)
    const wep = m.arma === s.arma2 ? 1 : 0;

    // 4. Aim offset mode (0..8)
    let aim = 0;
    if (tgt_ship) {
      const odx = (m.tx - tgt_ship.x) * flip;
      const ody = (m.ty - tgt_ship.y) * flip;
      const od = Math.hypot(odx, ody);
      if (od > 14) {
        let oa = Math.atan2(ody, odx);
        if (oa < 0) oa += Math.PI * 2;
        aim = 1 + (Math.round((oa / (Math.PI * 2)) * 8) % 8);
      }
    }

    act[k * 4 + 0] = bin;
    act[k * 4 + 1] = best_t;
    act[k * 4 + 2] = wep;
    act[k * 4 + 3] = aim;
  }
  return act;
}

if (!isMainThread) {
  const { jobs, budget_ms, evolved_loadouts } = workerData;
  const agent = create_agent('super-hybrid-v6', { threads: 1, evolved_loadouts });
  const net = load_alphastar_net();
  const use_cpp = is_native_available() && net && net.raw_weights;

  const obs_chunks = [];
  const act_chunks = [];
  const val_chunks = [];

  for (const job of jobs) {
    const rng = mulberry32(job.seed);
    const cen = job.idx % 3;
    const sc = generate_scenario(cen, rng);
    const c1 = pick_evolved_loadout(evolved_loadouts, 1, rng);
    const c2 = pick_evolved_loadout(evolved_loadouts, 2, rng);
    c1.scenario = sc;
    c2.scenario = sc;
    const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });

    const steps = [];
    for (let t = 0; t < 28 && !eng.outcome; t += 1) {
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

    let term1 = 0.0;
    if (eng.outcome === 'team1') term1 = 1.0;
    else if (eng.outcome === 'team2') term1 = -1.0;
    else term1 = clamp((team_hp(eng, 1) - team_hp(eng, 2)) / 2400.0, -0.45, 0.45);

    const g1_arr = new Float32Array(steps.length);
    let g1 = term1;
    for (let i = steps.length - 1; i >= 0; i -= 1) {
      g1 = steps[i].r1 + 0.99 * g1;
      g1_arr[i] = g1;
    }

    for (let i = 0; i < steps.length; i += 1) {
      const st = steps[i];
      obs_chunks.push(st.obs1, st.obs2);
      act_chunks.push(st.act1, st.act2);
      val_chunks.push(0.70 * g1_arr[i] + 0.30 * st.v1_prior, 0.70 * -g1_arr[i] + 0.30 * st.v2_prior);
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
  parentPort.postMessage({ N, obs: obs_flat, act: act_flat, val: val_flat });
} else {
  const games = Number(process.argv[2]) || 240;
  const budget_ms = Number(process.argv[3]) || 380;
  const workers = Math.min(Number(process.argv[4]) || 8, os.cpus().length);
  const evolved_loadouts = load_evolved_loadouts();
  const out_dir = path.join(ROOT_DIR, 'gpu_pack');
  const t0 = Date.now();

  const jobs = [];
  for (let i = 0; i < games; i += 1) jobs.push({ idx: i, seed: 200000 + i * 131 });
  const buckets = Array.from({ length: workers }, () => []);
  jobs.forEach((j, idx) => buckets[idx % workers].push(j));

  console.log(`[sh_ei] Collecting ${games} games of super-hybrid-v6 @ ${budget_ms}ms on ${workers} workers...`);
  let done = 0;
  const parts = [];
  for (let w = 0; w < workers; w += 1) {
    const worker = new Worker(__filename, { workerData: { jobs: buckets[w], budget_ms, evolved_loadouts } });
    worker.on('message', (msg) => {
      parts.push(msg);
      done += 1;
      if (done === workers) {
        const totalN = parts.reduce((s, p) => s + p.N, 0);
        const obs = new Float32Array(totalN * 240);
        const act = new Int32Array(totalN * 12);
        const val = new Float32Array(totalN);
        let off = 0;
        for (const p of parts) {
          obs.set(p.obs, off * 240);
          act.set(p.act, off * 12);
          val.set(p.val, off);
          off += p.N;
        }
        fs.writeFileSync(path.join(out_dir, 'sh_ei_obs.bin'), Buffer.from(obs.buffer));
        fs.writeFileSync(path.join(out_dir, 'sh_ei_act.bin'), Buffer.from(act.buffer));
        fs.writeFileSync(path.join(out_dir, 'sh_ei_val.bin'), Buffer.from(val.buffer));
        console.log(`[sh_ei] Saved ${totalN} transitions in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
      }
    });
    worker.on('error', (err) => { console.error(err); process.exit(1); });
  }
}
