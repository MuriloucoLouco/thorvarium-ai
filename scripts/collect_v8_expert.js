'use strict';

/**
 * Fase 0 — Coleta de Dataset Nativo ThorNet-v8 (Expert Iteration em CPU, $0)
 *
 * Joga partidas reais de thornet-v7-h2 (flags=25, ~2470+ Elo) nos 3 cenários (C0/C1/C2)
 * e nos 10 loadouts diversificados do simulador CUDA, gravando transições no formato exato
 * do ThorNet-v8 (301 float32/registro):
 *   - [0..287]  obs 12x24 com geometria AABB v8 (half_w, half_h) via C++ v7Forward
 *   - [288..299] act 3x4 (move_33, tgt_3, lead_9 Intercept-Disk v8, wep_2)
 *   - [300]     val_tgt = clamp(0.70 * z_disc + 0.30 * v_est, -1, 1)
 *
 * Uso:
 *   node scripts/collect_v8_expert.js --games 640 --budget 100 --out gpu_pack/v8_expert_dataset.bin
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario, WEAPONS, clamp } = require('../engine/js/index.js');
const { v7_forward_native } = require('../engine/native/index.js');
const { load_v7_net, DEFAULT_V7_JSON_PATH } = require('../agents/rl/thornet_v7_agent.js');
const { create_agent } = require('../agents/registry.js');

const ROOT_DIR = path.join(__dirname, '..');
const RECORD_FLOATS = 12 * 24 + 12 + 1; // 301

const COS16 = [
   1.0,  0.92387953,  0.70710678,  0.38268343,
   0.0, -0.38268343, -0.70710678, -0.92387953,
  -1.0, -0.92387953, -0.70710678, -0.38268343,
   0.0,  0.38268343,  0.70710678,  0.92387953,
];
const SIN16 = [
   0.0,  0.38268343,  0.70710678,  0.92387953,
   1.0,  0.92387953,  0.70710678,  0.38268343,
   0.0, -0.38268343, -0.70710678, -0.92387953,
  -1.0, -0.92387953, -0.70710678, -0.38268343,
];
const LEAD9_X = [0.0, 85.0, 60.104,  0.0, -60.104, -85.0, -60.104,   0.0,  60.104];
const LEAD9_Y = [0.0,  0.0, 60.104, 85.0,  60.104,   0.0, -60.104, -85.0, -60.104];

// 10 diverse loadouts covering all weapons (Torpedo, Grenade, Laser, Triple, EMP, Cloak, Shield)
const DIVERSE_LOADOUTS = [
  [{ model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO }, { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO }, { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }],
  [{ model: 3, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO }, { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.TORPEDO }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.TORPEDO }, { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.SHIELD }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }],
  [{ model: 1, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO }, { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.LASER }, { model: 3, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.LASER }, { model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
  [{ model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE }, { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD }],
];

function quantize_v8_actions(eng, team, moves) {
  const flip = team === 2 ? -1.0 : 1.0;
  const own = [];
  const opp = [];
  for (let id = 1; id <= 6; id += 1) {
    const s = eng.ships.get(id);
    if (s.team === team) own.push(s);
    else opp.push(s);
  }
  const keyHp = (s) => (s.alive ? s.hp : -1);
  own.sort((a, b) => keyHp(b) - keyHp(a));
  opp.sort((a, b) => keyHp(b) - keyHp(a));

  const moveById = new Map();
  for (const m of moves) moveById.set(m.ship_id, m);

  const act12 = new Float32Array(12);
  for (let k = 0; k < 3; k += 1) {
    const s = own[k];
    if (!s.alive) continue;
    const m = moveById.get(s.id);
    if (!m) continue;

    // 1. Move bin (0=stay, 1..16=0.5x speed, 17..32=1.0x speed)
    const dx = m.x - s.x;
    const dy = m.y - s.y;
    const dist = Math.hypot(dx, dy);
    const sp = Math.max(60, s.speed);
    let mv_bin = 0;
    if (dist >= 0.25 * sp) {
      let bestDir = 0;
      let bestDot = -1e9;
      const nx = (dx / dist) * flip;
      const ny = (dy / dist) * flip;
      for (let d = 0; d < 16; d += 1) {
        const dot = nx * COS16[d] + ny * SIN16[d];
        if (dot > bestDot) { bestDot = dot; bestDir = d; }
      }
      mv_bin = (dist >= 0.75 * sp ? 17 : 1) + bestDir;
    }

    // 2. Target bin (0..2 in HP-sorted opp)
    let tg_bin = 0;
    let bestD = 1e9;
    for (let j = 0; j < 3; j += 1) {
      const e = opp[j];
      if (!e.alive) continue;
      const ex = e.cloaked ? e.prev_x : e.x;
      const ey = e.cloaked ? e.prev_y : e.y;
      const d = Math.hypot(m.tx - ex, m.ty - ey);
      if (d < bestD) { bestD = d; tg_bin = j; }
    }

    // 3. Lead bin (0..8 using exact v8 Intercept-Disk scaling!)
    let ld_bin = 0;
    const e = opp[tg_bin];
    if (e && e.alive) {
      const ex = e.cloaked ? e.prev_x : e.x;
      const ey = e.cloaked ? e.prev_y : e.y;
      const dist_e = Math.hypot(ex - m.x, ey - m.y);
      const tof = clamp(dist_e / 420.0, 0.25, 0.85);
      const disk_r = clamp(e.speed * tof * 0.72, 40.0, 210.0);
      const lead_scale = disk_r / 85.0;
      let bestLd = 0;
      let bestLdErr = 1e9;
      for (let li = 0; li < 9; li += 1) {
        const px = ex + LEAD9_X[li] * lead_scale * flip;
        const py = ey + LEAD9_Y[li] * lead_scale * flip;
        const err = Math.hypot(m.tx - px, m.ty - py);
        if (err < bestLdErr) { bestLdErr = err; bestLd = li; }
      }
      ld_bin = bestLd;
    }

    // 4. Weapon bin (0=arma1, 1=arma2)
    const wp_bin = m.arma === s.arma2 && s.arma2 !== s.arma1 ? 1 : 0;

    act12[k * 4 + 0] = mv_bin;
    act12[k * 4 + 1] = tg_bin;
    act12[k * 4 + 2] = ld_bin;
    act12[k * 4 + 3] = wp_bin;
  }
  return act12;
}

if (!isMainThread) {
  const { gameIds, budget } = workerData;
  const agent = create_agent('thornet-v7-h2', { threads: 1, flags: 25 });
  const v7net = load_v7_net(DEFAULT_V7_JSON_PATH);
  // Enable v8_geom=1 (with value_bins=1 for v7 weights) to get exact C++ v8 obs[288]!
  const v8ObsCfg = Int32Array.from([96, 4, 2, 256, 64, 1, 1]);

  const records = [];
  for (const gid of gameIds) {
    const seed = 310000 + gid * 37;
    const cen = gid % 3;
    const rng = mulberry32(seed);
    const scenario = generate_scenario(cen, rng);
    const l1_ships = DIVERSE_LOADOUTS[Math.floor(rng() * DIVERSE_LOADOUTS.length)].map((s) => ({ ...s }));
    const l2_ships = DIVERSE_LOADOUTS[Math.floor(rng() * DIVERSE_LOADOUTS.length)].map((s) => ({ ...s }));

    const eng = new BattleEngine({
      team1_choices: { equipe: 1, raca: 1, scenario, ships: l1_ships },
      team2_choices: { equipe: 2, raca: 2, scenario, ships: l2_ships },
      version: 'v2',
    });

    const ep1 = [];
    const ep2 = [];
    for (let turn = 1; turn <= 30 && !eng.outcome; turn += 1) {
      const f1 = v7_forward_native(eng, v7net.raw_weights, v8ObsCfg, 1);
      const f2 = v7_forward_native(eng, v7net.raw_weights, v8ObsCfg, 2);
      const v_sym = 0.5 * (f1.value - f2.value);

      const m1 = agent.plan_turn(eng, 1, { time_budget_ms: budget, seed: seed * 97 + turn * 2 + 1 });
      const m2 = agent.plan_turn(eng, 2, { time_budget_ms: budget, seed: seed * 97 + turn * 2 + 2 });

      ep1.push({ obs: new Float32Array(f1.obs), act: quantize_v8_actions(eng, 1, m1), v_est: v_sym });
      ep2.push({ obs: new Float32Array(f2.obs), act: quantize_v8_actions(eng, 2, m2), v_est: -v_sym });
      eng.resolve_turn(m1, m2);
    }

    let z1 = 0.0;
    if (eng.outcome === 'team1' || eng.outcome === 'team1_win') z1 = 1.0;
    else if (eng.outcome === 'team2' || eng.outcome === 'team2_win') z1 = -1.0;
    else {
      let hp1 = 0, hp2 = 0;
      for (const s of eng.ships.values()) if (s.alive) { if (s.team === 1) hp1 += s.hp; else hp2 += s.hp; }
      z1 = clamp((hp1 - hp2) / 2400.0, -0.45, 0.45);
    }

    const pushEp = (ep, z) => {
      const L = ep.length;
      for (let t = 0; t < L; t += 1) {
        const z_disc = z * Math.pow(0.99, L - 1 - t);
        const val_tgt = clamp(0.70 * z_disc + 0.30 * ep[t].v_est, -1.0, 1.0);
        const rec = new Float32Array(RECORD_FLOATS);
        rec.set(ep[t].obs, 0);
        rec.set(ep[t].act, 288);
        rec[300] = val_tgt;
        records.push(rec);
      }
    };
    pushEp(ep1, z1);
    pushEp(ep2, -z1);
  }

  const flat = new Float32Array(records.length * RECORD_FLOATS);
  for (let i = 0; i < records.length; i += 1) flat.set(records[i], i * RECORD_FLOATS);
  parentPort.postMessage({ count: records.length, buf: flat.buffer }, [flat.buffer]);
} else {
  (async () => {
    const argv = process.argv.slice(2);
    let games = 640;
    let budget = 100;
    let outPath = path.join(ROOT_DIR, 'gpu_pack', 'v8_expert_dataset.bin');
    for (let i = 0; i < argv.length; i += 1) {
      if (argv[i] === '--games' && argv[i + 1]) games = Number(argv[++i]) || 640;
      else if (argv[i] === '--budget' && argv[i + 1]) budget = Number(argv[++i]) || 100;
      else if (argv[i] === '--out' && argv[i + 1]) outPath = path.resolve(argv[++i]);
    }
    const workers = Math.min(4, os.cpus().length);
    const buckets = Array.from({ length: workers }, () => []);
    for (let g = 0; g < games; g += 1) buckets[g % workers].push(g);

    const t0 = performance.now();
    console.log(`[collect_v8_expert] Collecting ${games} games (v7-h2 flags=25 @ ${budget}ms) across ${workers} workers...`);
    const parts = await Promise.all(
      buckets.map((ids) => new Promise((res, rej) => {
        const w = new Worker(__filename, { workerData: { gameIds: ids, budget } });
        w.on('message', res);
        w.on('error', rej);
      }))
    );

    const totalRecs = parts.reduce((a, p) => a + p.count, 0);
    const merged = new Float32Array(totalRecs * RECORD_FLOATS);
    let off = 0;
    for (const p of parts) {
      const view = new Float32Array(p.buf);
      merged.set(view, off);
      off += view.length;
    }

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, Buffer.from(merged.buffer, merged.byteOffset, merged.byteLength));
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(
      `[collect_v8_expert DONE] Saved ${totalRecs.toLocaleString()} v8 transitions ` +
      `(${(merged.byteLength / 1e6).toFixed(2)} MB) to ${outPath} in ${dt}s`
    );
  })();
}
