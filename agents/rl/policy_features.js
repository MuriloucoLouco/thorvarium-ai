'use strict';

const { ARENA, WEAPONS, clamp, flash_rotation_deg, sanitize_moves } = require('../../engine/js/index.js');

const POLICY_FEATURE_DIM = 56;

function encode_weapon_class(w) {
  // 4-dim compact encoding: [is_laser, is_torpedo_or_triple, is_grenade, is_utility(shield/cloak/emp/ad)]
  return [
    w === WEAPONS.LASER ? 1 : 0,
    w === WEAPONS.TORPEDO || w === WEAPONS.TRIPLE_TORPEDO ? 1 : 0,
    w === WEAPONS.GRENADE ? 1 : 0,
    w === WEAPONS.SHIELD || w === WEAPONS.CLOAK || w === WEAPONS.EMP || w === WEAPONS.AUTODESTRUCT ? 1 : 0,
  ];
}

/**
 * Extrai 56 features simétricas centradas na nave focal `ship` (team=2 espelhado para o referencial de team=1).
 */
function extract_ship_policy_features(eng, ship) {
  const f = new Float32Array(POLICY_FEATURE_DIM);
  const flip = ship.team === 2 ? -1 : 1;
  const cx = ARENA.min_x + ARENA.width * 0.5;
  const cy = ARENA.min_y + ARENA.height * 0.5;
  const hw = ARENA.width * 0.5;
  const hh = ARENA.height * 0.5;

  // [0..13] Nave focal (14 features)
  f[0] = Math.max(0, ship.hp) / Math.max(1, ship.max_hp || 1000);
  f[1] = ((ship.x - cx) / hw) * flip;
  f[2] = ((ship.y - cy) / hh) * flip;
  f[3] = (ship.speed || 240) / 360;
  f[4] = ship.can_cloak ? 1 : 0;
  f[5] = ship.arma1 === WEAPONS.EMP || ship.arma2 === WEAPONS.EMP ? 1 : 0;
  const w1 = encode_weapon_class(ship.arma1);
  const w2 = encode_weapon_class(ship.arma2);
  f[6] = w1[0]; f[7] = w1[1]; f[8] = w1[2]; f[9] = w1[3];
  f[10] = w2[0]; f[11] = w2[1]; f[12] = w2[2]; f[13] = w2[3];

  const allies = [];
  const enemies = [];
  for (const s of eng.ships.values()) {
    if (s.id === ship.id) continue;
    if (s.team === ship.team) allies.push(s);
    else enemies.push(s);
  }
  allies.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));
  enemies.sort((a, b) => {
    if (a.alive !== b.alive) return a.alive ? -1 : 1;
    const da = Math.hypot((a.cloaked ? a.prev_x : a.x) - ship.x, (a.cloaked ? a.prev_y : a.y) - ship.y);
    const db = Math.hypot((b.cloaked ? b.prev_x : b.x) - ship.x, (b.cloaked ? b.prev_y : b.y) - ship.y);
    return da - db;
  });

  // [14..25] 2 aliados (2 x 6 = 12 features)
  for (let i = 0; i < 2; i += 1) {
    const a = allies[i];
    if (!a || !a.alive) continue;
    const off = 14 + i * 6;
    f[off] = 1;
    f[off + 1] = Math.max(0, a.hp) / Math.max(1, a.max_hp || 1000);
    f[off + 2] = ((a.x - ship.x) / ARENA.width) * flip;
    f[off + 3] = ((a.y - ship.y) / ARENA.height) * flip;
    f[off + 4] = a.disabled ? 1 : 0;
    f[off + 5] = (a.speed || 240) / 360;
  }

  // [26..49] 3 inimigos ordenados por distância crescente (3 x 8 = 24 features)
  for (let i = 0; i < 3; i += 1) {
    const e = enemies[i];
    if (!e || !e.alive) continue;
    const off = 26 + i * 8;
    const ex = e.cloaked ? e.prev_x : e.x;
    const ey = e.cloaked ? e.prev_y : e.y;
    f[off] = 1;
    f[off + 1] = Math.max(0, e.hp) / Math.max(1, e.max_hp || 1000);
    f[off + 2] = ((ex - ship.x) / ARENA.width) * flip;
    f[off + 3] = ((ey - ship.y) / ARENA.height) * flip;
    f[off + 4] = (((ex - (e.prev_x ?? ex)) / 360)) * flip;
    f[off + 5] = (((ey - (e.prev_y ?? ey)) / 360)) * flip;
    f[off + 6] = e.disabled ? 1 : 0;
    f[off + 7] = e.cloaked ? 1 : 0;
  }

  // [50..55] Global e asteroide mais próximo (6 features)
  f[50] = Math.min(1, (eng.round || 1) / 30);
  f[51] = eng.scenario && eng.scenario.cenario === 1 ? 1 : 0;
  f[52] = eng.scenario && eng.scenario.cenario === 2 ? 1 : 0;
  if (eng.scenario && eng.scenario.cenario === 1 && Array.isArray(eng.scenario.asteroids) && eng.scenario.asteroids.length > 1) {
    let best_d = 9999;
    let bx = 0;
    let by = 0;
    for (let k = 1; k < eng.scenario.asteroids.length; k += 1) {
      const ast = eng.scenario.asteroids[k];
      const ax = ast.x + 35;
      const ay = ast.y + 30;
      const d = Math.hypot(ax - ship.x, ay - ship.y);
      if (d < best_d) {
        best_d = d;
        bx = ax;
        by = ay;
      }
    }
    f[53] = ((bx - ship.x) / ARENA.width) * flip;
    f[54] = ((by - ship.y) / ARENA.height) * flip;
    f[55] = Math.min(1, best_d / 500);
  } else {
    f[55] = 1;
  }

  return f;
}

function encode_ship_action_target(ship, mv) {
  const flip = ship.team === 2 ? -1 : 1;
  const spd = Math.max(1, ship.speed || 240);
  const mdx = clamp(((mv.x - ship.x) / spd) * flip, -1, 1);
  const mdy = clamp(((mv.y - ship.y) / spd) * flip, -1, 1);
  const adx = clamp(((mv.tx - ship.x) / ARENA.width) * flip, -1, 1);
  const ady = clamp(((mv.ty - ship.y) / ARENA.height) * flip, -1, 1);
  let slot = 0;
  if (mv.arma === ship.arma1 && ship.arma1 > 0) slot = 1;
  else if (mv.arma === ship.arma2 && ship.arma2 > 0) slot = 2;
  return { cont: [mdx, mdy, adx, ady], slot };
}

function decode_ship_policy_output(eng, ship, out7, { noise_std = 0, rng = null } = {}) {
  const flip = ship.team === 2 ? -1 : 1;
  const spd = ship.speed || 240;
  const gauss = () => {
    if (!rng || noise_std <= 0) return 0;
    return Math.sqrt(-2 * Math.log(Math.max(1e-9, rng()))) * Math.cos(2 * Math.PI * rng()) * noise_std;
  };

  const mdx = clamp(Math.tanh(out7[0]) + gauss(), -1, 1) * flip;
  const mdy = clamp(Math.tanh(out7[1]) + gauss(), -1, 1) * flip;
  const adx = clamp(Math.tanh(out7[2]) + gauss() * 0.6, -1, 1) * flip;
  const ady = clamp(Math.tanh(out7[3]) + gauss() * 0.6, -1, 1) * flip;

  const x = clamp(Math.round(ship.x + mdx * spd), ARENA.min_x, ARENA.max_x);
  const y = clamp(Math.round(ship.y + mdy * spd), ARENA.min_y, ARENA.max_y);
  const tx = clamp(Math.round(ship.x + adx * ARENA.width), ARENA.min_x, ARENA.max_x);
  const ty = clamp(Math.round(ship.y + ady * ARENA.height), ARENA.min_y, ARENA.max_y);

  // Softmax / argmax sobre [NONE, arma1, arma2]
  const logits = [out7[4], out7[5], out7[6]];
  let slot = 1;
  if (rng && noise_std > 0) {
    const mx = Math.max(logits[0], logits[1], logits[2]);
    const ex = logits.map((v) => Math.exp((v - mx) / 1.1));
    const sm = ex[0] + ex[1] + ex[2];
    const r = rng() * sm;
    if (r < ex[0]) slot = 0;
    else if (r < ex[0] + ex[1]) slot = 1;
    else slot = 2;
  } else {
    slot = logits[1] >= logits[2] ? (logits[1] >= logits[0] ? 1 : 0) : (logits[2] >= logits[0] ? 2 : 0);
  }

  let arma = slot === 1 ? ship.arma1 : slot === 2 ? ship.arma2 : WEAPONS.NONE;
  if (arma === WEAPONS.CLOAK && !ship.can_cloak) {
    arma = slot === 1 ? ship.arma2 : ship.arma1;
  }

  return sanitize_moves(eng, ship.team, [
    {
      ship_id: ship.id,
      x,
      y,
      rotation: Math.round(flash_rotation_deg(tx - x, ty - y)),
      arma,
      tx,
      ty,
    },
  ])[0];
}

function sample_softmax(logits, start, len, temp, rng) {
  let mx = -Infinity;
  for (let i = 0; i < len; i += 1) if (logits[start + i] > mx) mx = logits[start + i];
  if (!rng || temp <= 0.05) {
    let best = 0;
    for (let i = 1; i < len; i += 1) if (logits[start + i] > logits[start + best]) best = i;
    return best;
  }
  const ex = new Float64Array(len);
  let sm = 0;
  for (let i = 0; i < len; i += 1) {
    ex[i] = Math.exp((logits[start + i] - mx) / temp);
    sm += ex[i];
  }
  const r = rng() * sm;
  let acc = 0;
  for (let i = 0; i < len; i += 1) {
    acc += ex[i];
    if (r <= acc) return i;
  }
  return len - 1;
}

function decode_ship_policy_v2_output(eng, ship, out37, { temp = 0.85, rng = null } = {}) {
  const flip = ship.team === 2 ? -1 : 1;
  const spd = ship.speed || 240;

  const bin = sample_softmax(out37, 0, 32, temp, rng);
  const ring = bin >= 16 ? 1 : 0;
  const sector = bin % 16;
  const ang = (sector / 16) * Math.PI * 2;
  const radius = ring === 0 ? 0.42 : 0.88;

  const mdx = Math.cos(ang) * radius * flip;
  const mdy = Math.sin(ang) * radius * flip;
  const adx = Math.tanh(out37[32]) * flip;
  const ady = Math.tanh(out37[33]) * flip;

  const x = clamp(Math.round(ship.x + mdx * spd), ARENA.min_x, ARENA.max_x);
  const y = clamp(Math.round(ship.y + mdy * spd), ARENA.min_y, ARENA.max_y);
  const tx = clamp(Math.round(ship.x + adx * ARENA.width), ARENA.min_x, ARENA.max_x);
  const ty = clamp(Math.round(ship.y + ady * ARENA.height), ARENA.min_y, ARENA.max_y);

  const slot = sample_softmax(out37, 34, 3, temp > 0 ? Math.min(1.0, temp) : 0, rng);
  let arma = slot === 1 ? ship.arma1 : slot === 2 ? ship.arma2 : WEAPONS.NONE;
  if (arma === WEAPONS.CLOAK && !ship.can_cloak) {
    arma = slot === 1 ? ship.arma2 : ship.arma1;
  }

  return sanitize_moves(eng, ship.team, [
    {
      ship_id: ship.id,
      x,
      y,
      rotation: Math.round(flash_rotation_deg(tx - x, ty - y)),
      arma,
      tx,
      ty,
    },
  ])[0];
}

function decode_ship_policy_v3_output(eng, ship, out40, { temp = 0.85, rng = null } = {}) {
  const flip = ship.team === 2 ? -1 : 1;
  const spd = ship.speed || 240;

  const bin = sample_softmax(out40, 0, 32, temp, rng);
  const ring = bin >= 16 ? 1 : 0;
  const sector = bin % 16;
  const ang = (sector / 16) * Math.PI * 2;
  const radius = ring === 0 ? 0.42 : 0.88;

  const x = clamp(Math.round(ship.x + Math.cos(ang) * radius * flip * spd), ARENA.min_x, ARENA.max_x);
  const y = clamp(Math.round(ship.y + Math.sin(ang) * radius * flip * spd), ARENA.min_y, ARENA.max_y);

  // Inimigos ordenados pela mesma regra do extrator (distância crescente)
  const enemies = [];
  for (const s of eng.ships.values()) {
    if (s.team !== ship.team && s.alive) enemies.push(s);
  }
  enemies.sort((a, b) => {
    const da = Math.hypot((a.cloaked ? a.prev_x : a.x) - ship.x, (a.cloaked ? a.prev_y : a.y) - ship.y);
    const db = Math.hypot((b.cloaked ? b.prev_x : b.x) - ship.x, (b.cloaked ? b.prev_y : b.y) - ship.y);
    return da - db;
  });

  let tx = x;
  let ty = y;
  if (enemies.length > 0) {
    const t_idx = sample_softmax(out40, 32, Math.min(3, enemies.length), temp > 0 ? 0.6 : 0, rng);
    const tgt = enemies[Math.min(t_idx, enemies.length - 1)];
    const ex = tgt.cloaked ? tgt.prev_x : tgt.x;
    const ey = tgt.cloaked ? tgt.prev_y : tgt.y;
    const rx = Math.tanh(out40[35]) * 80.0 * flip;
    const ry = Math.tanh(out40[36]) * 80.0 * flip;
    tx = clamp(Math.round(ex + rx), ARENA.min_x, ARENA.max_x);
    ty = clamp(Math.round(ey + ry), ARENA.min_y, ARENA.max_y);
  }

  const slot = sample_softmax(out40, 37, 3, temp > 0 ? 0.8 : 0, rng);
  let arma = slot === 1 ? ship.arma1 : slot === 2 ? ship.arma2 : WEAPONS.NONE;
  if (arma === WEAPONS.CLOAK && !ship.can_cloak) {
    arma = slot === 1 ? ship.arma2 : ship.arma1;
  }

  return sanitize_moves(eng, ship.team, [
    {
      ship_id: ship.id,
      x,
      y,
      rotation: Math.round(flash_rotation_deg(tx - x, ty - y)),
      arma,
      tx,
      ty,
    },
  ])[0];
}

module.exports = {
  POLICY_FEATURE_DIM,
  extract_ship_policy_features,
  encode_ship_action_target,
  decode_ship_policy_output,
  decode_ship_policy_v2_output,
  decode_ship_policy_v3_output,
};
