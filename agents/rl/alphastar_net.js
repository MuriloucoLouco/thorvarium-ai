'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { ARENA, WEAPONS, clamp, flash_rotation_deg } = require('../../engine/js/index.js');
const { get_asteroid_hit_aabb, get_black_hole_hit_aabb } = require('../../engine/js/geometry.js');

const ALPHASTAR_V5_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'alphastar_v5.json');
const ALPHASTAR_V4_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'alphastar_v4.json');
const ALPHASTAR_V3_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'alphastar_v3.json');
const ALPHASTAR_V1_JSON_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'alphastar_v1.json');
// v5 (42,11M steps + Expert Iteration + Coord + KataGo Aux + R-NaD): +458 Elo pura, +61 @ 100ms, +89 @ 500ms sobre v3!
const DEFAULT_ALPHASTAR_JSON_PATH = fs.existsSync(ALPHASTAR_V5_JSON_PATH)
  ? ALPHASTAR_V5_JSON_PATH
  : fs.existsSync(ALPHASTAR_V3_JSON_PATH)
    ? ALPHASTAR_V3_JSON_PATH
    : fs.existsSync(ALPHASTAR_V4_JSON_PATH)
      ? ALPHASTAR_V4_JSON_PATH
      : ALPHASTAR_V1_JSON_PATH;

const SQRT_2_INV = 1.0 / Math.sqrt(2.0);
function erf_approx(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}
function gelu(x) {
  return 0.5 * x * (1.0 + erf_approx(x * SQRT_2_INV));
}

function layer_norm_inplace(x, rows, dim, w, b) {
  for (let r = 0; r < rows; r += 1) {
    const base = r * dim;
    let mean = 0;
    for (let j = 0; j < dim; j += 1) mean += x[base + j];
    mean /= dim;
    let var_sum = 0;
    for (let j = 0; j < dim; j += 1) {
      const d = x[base + j] - mean;
      var_sum += d * d;
    }
    const inv = 1.0 / Math.sqrt(var_sum / dim + 1e-5);
    for (let j = 0; j < dim; j += 1) {
      x[base + j] = (x[base + j] - mean) * inv * w[j] + b[j];
    }
  }
}

function linear_rows(x, rows, in_dim, w, b, out_dim) {
  const out = new Float32Array(rows * out_dim);
  for (let r = 0; r < rows; r += 1) {
    const xb = r * in_dim;
    const ob = r * out_dim;
    for (let o = 0; o < out_dim; o += 1) {
      let sum = b ? b[o] : 0;
      const wb = o * in_dim;
      for (let i = 0; i < in_dim; i += 1) sum += w[wb + i] * x[xb + i];
      out[ob + o] = sum;
    }
  }
  return out;
}

class AlphaStarNetJS {
  constructor(manifest_path = DEFAULT_ALPHASTAR_JSON_PATH) {
    const meta = JSON.parse(fs.readFileSync(manifest_path, 'utf8'));
    const bin_path = path.join(path.dirname(manifest_path), meta.bin_file);
    const buf = fs.readFileSync(bin_path);
    const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    this.raw_weights = all;
    this.meta = meta;
    this.t = {};
    for (const [k, info] of Object.entries(meta.tensors)) {
      this.t[k] = all.subarray(info.offset, info.offset + info.len);
    }
    this.in_dim = meta.tensors['in_proj.0.weight'].shape[1];
    this.d_model = meta.tensors['slot_emb'].shape[2];
    this.n_heads = 4;
    this.head_dim = this.d_model / this.n_heads;
    this.ff_dim = meta.tensors['encoder.layers.0.linear1.weight'].shape[0];
    this.move_bins = meta.tensors['move_head.weight'].shape[0];
    let n_layers = 0;
    while (this.t[`encoder.layers.${n_layers}.norm1.weight`]) n_layers += 1;
    this.n_layers = n_layers;
    this.use_coord = Boolean(this.t['coord_proj.weight']);
  }

  _ship_logits(hk, enemy_alive) {
    const D = this.d_model;
    const ml = linear_rows(hk, 1, D, this.t['move_head.weight'], this.t['move_head.bias'], this.move_bins);
    const tl = linear_rows(hk, 1, D, this.t['tgt_head.weight'], this.t['tgt_head.bias'], 3);
    const wl = linear_rows(hk, 1, D, this.t['wep_head.weight'], this.t['wep_head.bias'], 2);
    const al = linear_rows(hk, 1, D, this.t['aim_head.weight'], this.t['aim_head.bias'], 9);
    if (enemy_alive[0] || enemy_alive[1] || enemy_alive[2]) {
      for (let e = 0; e < 3; e += 1) {
        if (!enemy_alive[e]) tl[e] = -1e4;
      }
    }
    return { ml, tl, wl, al };
  }

  _add_coord_delta(ctx, am, at, aw, aa) {
    const D = this.d_model;
    const emb = new Float32Array(36);
    const cm = this.t['coord_move_emb.weight'];
    const ct = this.t['coord_tgt_emb.weight'];
    const cw = this.t['coord_wep_emb.weight'];
    const ca = this.t['coord_aim_emb.weight'];
    for (let i = 0; i < 16; i += 1) emb[i] = cm[am * 16 + i];
    for (let i = 0; i < 8; i += 1) emb[16 + i] = ct[at * 8 + i];
    for (let i = 0; i < 4; i += 1) emb[24 + i] = cw[aw * 4 + i];
    for (let i = 0; i < 8; i += 1) emb[28 + i] = ca[aa * 8 + i];
    const delta = linear_rows(emb, 1, 36, this.t['coord_proj.weight'], this.t['coord_proj.bias'], D);
    for (let d = 0; d < D; d += 1) ctx[d] += delta[d];
  }

  autoregressive_logits(own_h, own_alive, enemy_alive, { temp = 0.0, rng = null } = {}) {
    const D = this.d_model;
    const M = this.move_bins;
    const move_logits = new Float32Array(3 * M);
    const tgt_logits = new Float32Array(9);
    const wep_logits = new Float32Array(6);
    const aim_logits = new Float32Array(27);
    const actions = [];
    const ctx = new Float32Array(D);
    const hk = new Float32Array(D);

    for (let k = 0; k < 3; k += 1) {
      const base = k * D;
      for (let d = 0; d < D; d += 1) hk[d] = own_h[base + d] + ctx[d];
      const { ml, tl, wl, al } = this._ship_logits(hk, enemy_alive);
      move_logits.set(ml, k * M);
      tgt_logits.set(tl, k * 3);
      wep_logits.set(wl, k * 2);
      aim_logits.set(al, k * 9);

      const am = sample_logits(ml, 0, M, temp, rng);
      const at = sample_logits(tl, 0, 3, temp, rng);
      const aw = sample_logits(wl, 0, 2, temp, rng);
      const aa = sample_logits(al, 0, 9, temp, rng);
      actions.push([am, at, aw, aa]);
      if (k < 2 && own_alive[k]) {
        this._add_coord_delta(ctx, am, at, aw, aa);
      }
    }
    return { move_logits, tgt_logits, wep_logits, aim_logits, actions };
  }

  forward(obs) {
    const S = 12;
    const IN = this.in_dim;
    const D = this.d_model;
    const pad_mask = new Uint8Array(S);
    let any_active = false;
    for (let s = 0; s < S; s += 1) {
      if (obs[s * IN] < 0.5) pad_mask[s] = 1;
      else any_active = true;
    }
    if (!any_active) pad_mask[0] = 0;

    // in_proj: Linear(IN->D) + LayerNorm + GELU + slot_emb
    let h = linear_rows(obs, S, IN, this.t['in_proj.0.weight'], this.t['in_proj.0.bias'], D);
    layer_norm_inplace(h, S, D, this.t['in_proj.1.weight'], this.t['in_proj.1.bias']);
    const slot = this.t['slot_emb'];
    for (let i = 0; i < S * D; i += 1) h[i] = gelu(h[i]) + slot[i];

    const scale = 1.0 / Math.sqrt(this.head_dim);
    const scores = new Float32Array(S);

    // 3 Pre-LN TransformerEncoderLayers
    for (let L = 0; L < this.n_layers; L += 1) {
      const p = `encoder.layers.${L}`;
      // 1. Pre-LN Self-Attention
      const x1 = new Float32Array(h);
      layer_norm_inplace(x1, S, D, this.t[`${p}.norm1.weight`], this.t[`${p}.norm1.bias`]);
      const qkv = linear_rows(x1, S, D, this.t[`${p}.self_attn.in_proj_weight`], this.t[`${p}.self_attn.in_proj_bias`], 3 * D);
      const attn_out = new Float32Array(S * D);

      for (let hd = 0; hd < this.n_heads; hd += 1) {
        const hoff = hd * this.head_dim;
        for (let i = 0; i < S; i += 1) {
          const qi = i * 3 * D + hoff;
          let max_sc = -1e30;
          for (let j = 0; j < S; j += 1) {
            if (pad_mask[j]) {
              scores[j] = -1e30;
              continue;
            }
            const kj = j * 3 * D + D + hoff;
            let dot = 0;
            for (let d = 0; d < this.head_dim; d += 1) dot += qkv[qi + d] * qkv[kj + d];
            const sc = dot * scale;
            scores[j] = sc;
            if (sc > max_sc) max_sc = sc;
          }
          let sum_exp = 0;
          for (let j = 0; j < S; j += 1) {
            if (pad_mask[j]) {
              scores[j] = 0;
            } else {
              scores[j] = Math.exp(scores[j] - max_sc);
              sum_exp += scores[j];
            }
          }
          const inv_e = sum_exp > 0 ? 1.0 / sum_exp : 0;
          const ob = i * D + hoff;
          for (let j = 0; j < S; j += 1) {
            const wj = scores[j] * inv_e;
            if (wj === 0) continue;
            const vj = j * 3 * D + 2 * D + hoff;
            for (let d = 0; d < this.head_dim; d += 1) attn_out[ob + d] += wj * qkv[vj + d];
          }
        }
      }
      const proj = linear_rows(attn_out, S, D, this.t[`${p}.self_attn.out_proj.weight`], this.t[`${p}.self_attn.out_proj.bias`], D);
      for (let i = 0; i < S * D; i += 1) h[i] += proj[i];

      // 2. Pre-LN FFN
      const x2 = new Float32Array(h);
      layer_norm_inplace(x2, S, D, this.t[`${p}.norm2.weight`], this.t[`${p}.norm2.bias`]);
      const ff1 = linear_rows(x2, S, D, this.t[`${p}.linear1.weight`], this.t[`${p}.linear1.bias`], this.ff_dim);
      for (let i = 0; i < ff1.length; i += 1) ff1[i] = gelu(ff1[i]);
      const ff2 = linear_rows(ff1, S, this.ff_dim, this.t[`${p}.linear2.weight`], this.t[`${p}.linear2.bias`], D);
      for (let i = 0; i < S * D; i += 1) h[i] += ff2[i];
    }

    layer_norm_inplace(h, S, D, this.t['out_norm.weight'], this.t['out_norm.bias']);

    // Actor heads on own 3 ships (tokens 0..2)
    const own_h = new Float32Array(h.subarray(0, 3 * D));
    const own_alive = [obs[0] > 0.5, obs[IN] > 0.5, obs[2 * IN] > 0.5];
    const enemy_alive = [obs[3 * IN] > 0.5, obs[4 * IN] > 0.5, obs[5 * IN] > 0.5];

    let move_logits;
    let tgt_logits;
    let wep_logits;
    let aim_logits;
    if (this.use_coord) {
      const ar = this.autoregressive_logits(own_h, own_alive, enemy_alive, { temp: 0.0, rng: null });
      move_logits = ar.move_logits;
      tgt_logits = ar.tgt_logits;
      wep_logits = ar.wep_logits;
      aim_logits = ar.aim_logits;
    } else {
      move_logits = linear_rows(own_h, 3, D, this.t['move_head.weight'], this.t['move_head.bias'], this.move_bins);
      tgt_logits = linear_rows(own_h, 3, D, this.t['tgt_head.weight'], this.t['tgt_head.bias'], 3);
      wep_logits = linear_rows(own_h, 3, D, this.t['wep_head.weight'], this.t['wep_head.bias'], 2);
      aim_logits = linear_rows(own_h, 3, D, this.t['aim_head.weight'], this.t['aim_head.bias'], 9);
      if (enemy_alive[0] || enemy_alive[1] || enemy_alive[2]) {
        for (let k = 0; k < 3; k += 1) {
          for (let e = 0; e < 3; e += 1) {
            if (!enemy_alive[e]) tgt_logits[k * 3 + e] = -1e4;
          }
        }
      }
    }

    // Critic head: mean pool over active tokens
    const pooled = new Float32Array(D);
    let active_cnt = 0;
    for (let s = 0; s < S; s += 1) {
      if (pad_mask[s]) continue;
      active_cnt += 1;
      const sb = s * D;
      for (let d = 0; d < D; d += 1) pooled[d] += h[sb + d];
    }
    const inv_c = 1.0 / Math.max(1, active_cnt);
    for (let d = 0; d < D; d += 1) pooled[d] *= inv_c;

    const v1 = linear_rows(pooled, 1, D, this.t['value_head.0.weight'], this.t['value_head.0.bias'], D);
    for (let d = 0; d < D; d += 1) v1[d] = gelu(v1[d]);
    const v2 = linear_rows(v1, 1, D, this.t['value_head.2.weight'], this.t['value_head.2.bias'], 1);

    return {
      move_logits,
      tgt_logits,
      wep_logits,
      aim_logits,
      value: v2[0],
      own_h,
      own_alive,
      enemy_alive,
      use_coord: this.use_coord,
    };
  }
}

/**
 * Codifica estado do BattleEngine no tensor exato [12, feat_dim] (16 para v2, 20 para v3).
 */
function encode_obs(eng, team, feat_dim = 16) {
  const out = new Float32Array(12 * feat_dim);
  const flip = team === 2 ? -1.0 : 1.0;
  const cx = ARENA.min_x + ARENA.width * 0.5;
  const cy = ARENA.min_y + ARENA.height * 0.5;
  const hw = ARENA.width * 0.5;
  const hh = ARENA.height * 0.5;
  const own_base = team === 1 ? 1 : 4;
  const opp_base = team === 1 ? 4 : 1;
  const r_norm = Math.min(1.0, eng.round / 30.0);

  const write_ship = (tok, s, is_enemy) => {
    if (!s || !s.alive) return;
    const off = tok * feat_dim;
    const sx = is_enemy && s.cloaked ? s.prev_x : s.x;
    const sy = is_enemy && s.cloaked ? s.prev_y : s.y;
    out[off + 0] = 1.0;
    out[off + 1] = is_enemy ? -1.0 : 1.0;
    out[off + 2] = Math.max(0, s.hp) / Math.max(1, s.max_hp);
    out[off + 3] = ((sx - cx) / hw) * flip;
    out[off + 4] = ((sy - cy) / hh) * flip;
    out[off + 5] = ((sx - s.prev_x) / 360.0) * flip;
    out[off + 6] = ((sy - s.prev_y) / 360.0) * flip;
    out[off + 7] = s.speed / 360.0;
    out[off + 8] = s.disabled ? 1.0 : 0.0;
    out[off + 9] = is_enemy ? (s.cloaked ? 1.0 : 0.0) : (s.can_cloak ? 1.0 : 0.0);
    out[off + 10] = s.arma1 === WEAPONS.LASER || s.arma2 === WEAPONS.LASER ? 1.0 : 0.0;
    out[off + 11] =
      s.arma1 === WEAPONS.TORPEDO ||
      s.arma2 === WEAPONS.TORPEDO ||
      s.arma1 === WEAPONS.TRIPLE_TORPEDO ||
      s.arma2 === WEAPONS.TRIPLE_TORPEDO
        ? 1.0
        : 0.0;
    out[off + 12] = s.arma1 === WEAPONS.GRENADE || s.arma2 === WEAPONS.GRENADE ? 1.0 : 0.0;
    out[off + 13] = s.arma1 === WEAPONS.EMP || s.arma2 === WEAPONS.EMP ? 1.0 : 0.0;
    out[off + 14] = s.arma1 === WEAPONS.SHIELD || s.arma2 === WEAPONS.SHIELD ? 1.0 : 0.0;
    out[off + 15] = r_norm;
    if (feat_dim >= 20) {
      out[off + 16] = ((s.prev_dx || 0) / 360.0) * flip;
      out[off + 17] = ((s.prev_dy || 0) / 360.0) * flip;
      out[off + 18] = (s.last_arma || 0) / 8.0;
      const prev_hp = s.prev_hp !== undefined ? s.prev_hp : s.hp;
      out[off + 19] = (s.hp - prev_hp) / Math.max(1, s.max_hp);
    }
  };

  for (let i = 0; i < 3; i += 1) {
    write_ship(i, eng.ships.get(own_base + i), false);
    write_ship(3 + i, eng.ships.get(opp_base + i), true);
  }
  if (eng.scenario && eng.scenario.cenario === 1 && Array.isArray(eng.scenario.asteroids)) {
    const asts = eng.scenario.asteroids;
    for (let k = 1; k < asts.length && k <= 5; k += 1) {
      const off = (6 + (k - 1)) * feat_dim;
      const ax = asts[k].x + ARENA.cx0 + 48;
      const ay = asts[k].y + ARENA.cy0 + 36;
      out[off + 0] = 1.0;
      out[off + 1] = 0.0;
      out[off + 3] = ((ax - cx) / hw) * flip;
      out[off + 4] = ((ay - cy) / hh) * flip;
      out[off + 15] = r_norm;
    }
  } else if (feat_dim >= 20 && eng.scenario && eng.scenario.cenario === 2 && eng.scenario.black_hole) {
    const off = 11 * feat_dim;
    const bh_aabb = get_black_hole_hit_aabb(eng.scenario.black_hole);
    const bx = (bh_aabb.xmin + bh_aabb.xmax) * 0.5;
    const by = (bh_aabb.ymin + bh_aabb.ymax) * 0.5;
    out[off + 0] = 1.0;
    out[off + 1] = 0.5;
    out[off + 3] = ((bx - cx) / hw) * flip;
    out[off + 4] = ((by - cy) / hh) * flip;
    out[off + 15] = r_norm;
  }
  return out;
}

function encode_obs_12x16(eng, team) {
  return encode_obs(eng, team, 16);
}

function sample_logits(arr, offset, len, temp, rng) {
  if (!rng || temp <= 1e-4) {
    let best = 0;
    let bv = arr[offset];
    for (let i = 1; i < len; i += 1) {
      if (arr[offset + i] > bv) {
        bv = arr[offset + i];
        best = i;
      }
    }
    return best;
  }
  let max_v = -1e30;
  for (let i = 0; i < len; i += 1) {
    const v = arr[offset + i] / temp;
    if (v > max_v) max_v = v;
  }
  let sum = 0;
  const probs = new Float64Array(len);
  for (let i = 0; i < len; i += 1) {
    const p = Math.exp(arr[offset + i] / temp - max_v);
    probs[i] = p;
    sum += p;
  }
  let u = rng() * sum;
  for (let i = 0; i < len; i += 1) {
    u -= probs[i];
    if (u <= 0) return i;
  }
  return len - 1;
}

function decode_alphastar_plan(eng, team, fwd, { temp = 0.0, rng = null, net = null } = {}) {
  const flip = team === 2 ? -1.0 : 1.0;
  const base = team === 1 ? 1 : 4;
  const opp_base = team === 1 ? 4 : 1;

  let fallback_opp = -1;
  for (let e = 0; e < 3; e += 1) {
    const es = eng.ships.get(opp_base + e);
    if (es && es.alive) {
      fallback_opp = opp_base + e;
      break;
    }
  }

  let ar_actions = null;
  if (net && net.use_coord && fwd.own_h && temp > 1e-4 && rng) {
    const own_alive = [
      Boolean(eng.ships.get(base + 0)?.alive),
      Boolean(eng.ships.get(base + 1)?.alive),
      Boolean(eng.ships.get(base + 2)?.alive),
    ];
    const enemy_alive = [
      Boolean(eng.ships.get(opp_base + 0)?.alive),
      Boolean(eng.ships.get(opp_base + 1)?.alive),
      Boolean(eng.ships.get(opp_base + 2)?.alive),
    ];
    ar_actions = net.autoregressive_logits(fwd.own_h, own_alive, enemy_alive, { temp, rng }).actions;
  }

  const moves = [];
  const move_bins = Math.floor(fwd.move_logits.length / 3);
  for (let k = 0; k < 3; k += 1) {
    const sid = base + k;
    const s = eng.ships.get(sid);
    if (!s || !s.alive) continue;
    if (s.disabled || fallback_opp < 0) {
      moves.push({
        ship_id: sid,
        x: Math.round(s.x),
        y: Math.round(s.y),
        rotation: Math.round(s.rotation),
        arma: WEAPONS.NONE,
        tx: Math.round(s.x),
        ty: Math.round(s.y),
      });
      continue;
    }

    let bin;
    let ti;
    let ws;
    let am;
    if (ar_actions) {
      [bin, ti, ws, am] = ar_actions[k];
    } else {
      bin = sample_logits(fwd.move_logits, k * move_bins, move_bins, temp, rng);
      ti = sample_logits(fwd.tgt_logits, k * 3, 3, temp, rng);
      ws = sample_logits(fwd.wep_logits, k * 2, 2, temp, rng);
      am = sample_logits(fwd.aim_logits, k * 9, 9, temp, rng);
    }

    const RINGS_64 = [0.2, 0.45, 0.72, 0.96];
    const rad = move_bins === 64 ? RINGS_64[Math.floor(bin / 16)] : bin >= 16 ? 0.88 : 0.45;
    const ang = ((bin % 16) / 16.0) * 2.0 * Math.PI;
    let nx = clamp(s.x + Math.cos(ang) * rad * flip * s.speed, ARENA.min_x, ARENA.max_x);
    let ny = clamp(s.y + Math.sin(ang) * rad * flip * s.speed, ARENA.min_y, ARENA.max_y);
    const d = Math.hypot(nx - s.x, ny - s.y);
    if (d > s.speed && d > 1e-6) {
      nx = clamp(s.x + (nx - s.x) * (s.speed / d), ARENA.min_x, ARENA.max_x);
      ny = clamp(s.y + (ny - s.y) * (s.speed / d), ARENA.min_y, ARENA.max_y);
    }
    nx = Math.round(nx);
    ny = Math.round(ny);

    const cand = eng.ships.get(opp_base + ti);
    const tgt = cand && cand.alive ? cand : eng.ships.get(fallback_opp);
    const ex = tgt.cloaked ? tgt.prev_x : tgt.x;
    const ey = tgt.cloaked ? tgt.prev_y : tgt.y;
    const vx = ex - tgt.prev_x;
    const vy = ey - tgt.prev_y;

    let aim_x = ex;
    let aim_y = ey;
    if (am === 1) {
      aim_x = ex + vx * 0.25;
      aim_y = ey + vy * 0.25;
    } else if (am === 2) {
      aim_x = ex + vx * 0.55;
      aim_y = ey + vy * 0.55;
    } else if (am === 3) {
      aim_x = ex + vx * 0.9;
      aim_y = ey + vy * 0.9;
    } else if (am >= 4) {
      const los_x = ex - s.x;
      const los_y = ey - s.y;
      const los_d = Math.max(1.0, Math.hypot(los_x, los_y));
      const ux = los_x / los_d;
      const uy = los_y / los_d;
      const px = -uy;
      const py = ux;
      if (am === 4) {
        aim_x = ex + px * 45.0;
        aim_y = ey + py * 45.0;
      } else if (am === 5) {
        aim_x = ex - px * 45.0;
        aim_y = ey - py * 45.0;
      } else if (am === 6) {
        aim_x = ex + px * 95.0;
        aim_y = ey + py * 95.0;
      } else if (am === 7) {
        aim_x = ex - px * 95.0;
        aim_y = ey - py * 95.0;
      } else {
        aim_x = ex - ux * 45.0;
        aim_y = ey - uy * 45.0;
      }
    }

    const tx = clamp(Math.round(aim_x), ARENA.min_x, ARENA.max_x);
    const ty = clamp(Math.round(aim_y), ARENA.min_y, ARENA.max_y);
    let arma = ws === 0 ? s.arma1 : s.arma2;
    if (arma === WEAPONS.CLOAK && !s.can_cloak) arma = ws === 0 ? s.arma2 : s.arma1;

    moves.push({
      ship_id: sid,
      x: nx,
      y: ny,
      rotation: Math.round(flash_rotation_deg(tx - nx, ty - ny)),
      arma,
      tx,
      ty,
    });
  }
  return moves;
}

const _net_cache = new Map();
function load_alphastar_net(manifest_path = DEFAULT_ALPHASTAR_JSON_PATH) {
  if (!manifest_path || !fs.existsSync(manifest_path)) return null;
  if (_net_cache.has(manifest_path)) return _net_cache.get(manifest_path);
  const net = new AlphaStarNetJS(manifest_path);
  _net_cache.set(manifest_path, net);
  return net;
}

module.exports = {
  DEFAULT_ALPHASTAR_JSON_PATH,
  AlphaStarNetJS,
  load_alphastar_net,
  encode_obs,
  encode_obs_12x16,
  decode_alphastar_plan,
};
