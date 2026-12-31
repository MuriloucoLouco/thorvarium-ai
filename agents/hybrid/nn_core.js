'use strict';

const { ARENA, WEAPONS, segment_hits_asteroid, mulberry32 } = require('../../engine/js/index.js');
const { get_black_hole_hit_aabb } = require('../../engine/js/geometry.js');

const FEATURE_DIM = 44;
const FEATURE_DIM_V3 = 80;
const FEATURE_DIM_V4 = 96;

/**
 * Extrai vetor de 44 features normalizadas e simétricas de perspectiva (team=2 é espelhado
 * para o mesmo referencial de team=1), permitindo que redes compactas generalizem entre lados.
 */
function extract_state_features(eng, team) {
  const f = new Float32Array(FEATURE_DIM);
  const flip = team === 2;
  const cx = ARENA.min_x + ARENA.width * 0.5;
  const cy = ARENA.min_y + ARENA.height * 0.5;
  const half_w = ARENA.width * 0.5;
  const half_h = ARENA.height * 0.5;

  const own = [];
  const opp = [];
  for (const s of eng.ships.values()) {
    if (s.team === team) own.push(s);
    else opp.push(s);
  }

  // Ordenação determinística por HP decrescente (invariância à permutação de slots)
  own.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));
  opp.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));

  let own_alive = 0;
  let opp_alive = 0;
  let own_hp = 0;
  let opp_hp = 0;
  for (const s of own) {
    if (s.alive) {
      own_alive += 1;
      own_hp += Math.max(0, s.hp);
    }
  }
  for (const s of opp) {
    if (s.alive) {
      opp_alive += 1;
      opp_hp += Math.max(0, s.hp);
    }
  }

  f[0] = own_alive / 3;
  f[1] = opp_alive / 3;
  f[2] = own_hp / 3600;
  f[3] = opp_hp / 3600;
  f[4] = (own_hp - opp_hp) / 3600;
  f[5] = Math.min(1, (eng.round || 1) / 30);
  f[6] = eng.scenario && eng.scenario.cenario === 1 ? 1 : 0;
  f[7] = eng.scenario && eng.scenario.cenario === 2 ? 1 : 0;

  const write_ship = (offset, s, is_enemy) => {
    if (!s || !s.alive) return;
    const sx = is_enemy && s.cloaked ? s.prev_x : s.x;
    const sy = is_enemy && s.cloaked ? s.prev_y : s.y;
    let nx = (sx - cx) / half_w;
    let ny = (sy - cy) / half_h;
    if (flip) {
      nx = -nx;
      ny = -ny;
    }
    f[offset] = 1;
    f[offset + 1] = Math.max(0, s.hp) / Math.max(1, s.max_hp || 1000);
    f[offset + 2] = nx;
    f[offset + 3] = ny;
    f[offset + 4] = s.disabled ? 1 : 0;
    f[offset + 5] = is_enemy ? (s.cloaked ? 1 : 0) : (s.can_cloak ? 1 : 0);
  };

  for (let i = 0; i < 3; i += 1) {
    write_ship(8 + i * 6, own[i], false);
    write_ship(26 + i * 6, opp[i], true);
  }
  return f;
}

/**
 * Extrator v3 (80 features): adiciona armas equipadas por nave, geometria par-a-par,
 * espalhamento anti-AoE, vantagem de velocidade, alcance de EMP/Granada e bloqueio por asteroides.
 */
function extract_state_features_v3(eng, team) {
  const f = new Float32Array(FEATURE_DIM_V3);
  const flip = team === 2;
  const cx = ARENA.min_x + ARENA.width * 0.5;
  const cy = ARENA.min_y + ARENA.height * 0.5;
  const half_w = ARENA.width * 0.5;
  const half_h = ARENA.height * 0.5;

  const own = [];
  const opp = [];
  for (const s of eng.ships.values()) {
    if (s.team === team) own.push(s);
    else opp.push(s);
  }

  own.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));
  opp.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));

  let own_alive = 0;
  let opp_alive = 0;
  let own_hp = 0;
  let opp_hp = 0;
  let own_spd = 0;
  let opp_spd = 0;
  let low_opp = 0;

  for (const s of own) {
    if (s.alive) {
      own_alive += 1;
      own_hp += Math.max(0, s.hp);
      own_spd += s.speed || 240;
    }
  }
  for (const s of opp) {
    if (s.alive) {
      opp_alive += 1;
      opp_hp += Math.max(0, s.hp);
      opp_spd += s.speed || 240;
      if (s.hp <= (s.max_hp || 1000) * 0.35) low_opp += 1;
    }
  }

  // [0..7] Global
  f[0] = own_alive / 3;
  f[1] = opp_alive / 3;
  f[2] = own_hp / 3600;
  f[3] = opp_hp / 3600;
  f[4] = (own_hp - opp_hp) / 3600;
  f[5] = Math.min(1, (eng.round || 1) / 30);
  f[6] = eng.scenario && eng.scenario.cenario === 1 ? 1 : 0;
  f[7] = eng.scenario && eng.scenario.cenario === 2 ? 1 : 0;

  const has_w = (s, w) => s.arma1 === w || s.arma2 === w;
  const write_ship_v3 = (offset, s, is_enemy) => {
    if (!s || !s.alive) return;
    const sx = is_enemy && s.cloaked ? s.prev_x : s.x;
    const sy = is_enemy && s.cloaked ? s.prev_y : s.y;
    let nx = (sx - cx) / half_w;
    let ny = (sy - cy) / half_h;
    if (flip) {
      nx = -nx;
      ny = -ny;
    }
    f[offset] = 1;
    f[offset + 1] = Math.max(0, s.hp) / Math.max(1, s.max_hp || 1000);
    f[offset + 2] = nx;
    f[offset + 3] = ny;
    f[offset + 4] = s.disabled ? 1 : 0;
    f[offset + 5] = is_enemy ? (s.cloaked ? 1 : 0) : (s.can_cloak ? 1 : 0);
    f[offset + 6] = has_w(s, WEAPONS.LASER) ? 1 : 0;
    f[offset + 7] = has_w(s, WEAPONS.TORPEDO) || has_w(s, WEAPONS.TRIPLE_TORPEDO) ? 1 : 0;
    f[offset + 8] = has_w(s, WEAPONS.GRENADE) ? 1 : 0;
    f[offset + 9] = has_w(s, WEAPONS.EMP) || has_w(s, WEAPONS.SHIELD) ? 1 : 0;
  };

  // [8..37] Own 3 ships (3x10), [38..67] Enemy 3 ships (3x10)
  for (let i = 0; i < 3; i += 1) {
    write_ship_v3(8 + i * 10, own[i], false);
    write_ship_v3(38 + i * 10, opp[i], true);
  }

  // [68..79] Geometria par-a-par e sinais táticos (12 features)
  let min_d = 900;
  let sum_d = 0;
  let pair_cnt = 0;
  let emp_in_range = 0;
  let blocked_los = 0;
  const own_alive_list = own.filter((s) => s.alive);
  const opp_alive_list = opp.filter((s) => s.alive);

  for (const a of own_alive_list) {
    for (const b of opp_alive_list) {
      const bx = b.cloaked ? b.prev_x : b.x;
      const by = b.cloaked ? b.prev_y : b.y;
      const d = Math.hypot(bx - a.x, by - a.y);
      if (d < min_d) min_d = d;
      sum_d += d;
      pair_cnt += 1;
      if (has_w(a, WEAPONS.EMP) && d <= (a.speed || 240) + 55) emp_in_range += 1;
      if (eng.scenario && eng.scenario.cenario === 1 && segment_hits_asteroid(a.x, a.y, bx, by, eng.scenario, 4)) {
        blocked_los += 1;
      }
    }
  }

  let own_spread = 0;
  let own_pairs = 0;
  for (let i = 0; i < own_alive_list.length; i += 1) {
    for (let j = i + 1; j < own_alive_list.length; j += 1) {
      own_spread += Math.hypot(own_alive_list[i].x - own_alive_list[j].x, own_alive_list[i].y - own_alive_list[j].y);
      own_pairs += 1;
    }
  }
  let opp_spread = 0;
  let opp_pairs = 0;
  for (let i = 0; i < opp_alive_list.length; i += 1) {
    for (let j = i + 1; j < opp_alive_list.length; j += 1) {
      opp_spread += Math.hypot(opp_alive_list[i].x - opp_alive_list[j].x, opp_alive_list[i].y - opp_alive_list[j].y);
      opp_pairs += 1;
    }
  }

  f[68] = Math.min(1, min_d / 750);
  f[69] = pair_cnt > 0 ? Math.min(1, sum_d / pair_cnt / 750) : 1;
  f[70] = own_pairs > 0 ? Math.min(1, own_spread / own_pairs / 500) : 0;
  f[71] = opp_pairs > 0 ? Math.min(1, opp_spread / opp_pairs / 500) : 0;
  f[72] = low_opp / 3;
  f[73] = Math.min(1, emp_in_range / 3);
  f[74] = (own_spd - opp_spd) / 1080;
  f[75] = pair_cnt > 0 ? blocked_los / pair_cnt : 0;
  f[76] = own_alive_list.filter((s) => s.disabled).length / 3;
  f[77] = opp_alive_list.filter((s) => s.disabled).length / 3;
  f[78] = own_alive_list.reduce((s, x) => s + Math.hypot(x.x - cx, x.y - cy), 0) / Math.max(1, own_alive_list.length) / 400;
  f[79] = opp_alive_list.reduce((s, x) => s + Math.hypot(x.x - cx, x.y - cy), 0) / Math.max(1, opp_alive_list.length) / 400;

  return f;
}

/**
 * Extrator v4 (96 features — Geometry-NNUE v8):
 * Adiciona às 80 features v3:
 *   80..82: velocidade recente das 3 naves próprias
 *   83..85: velocidade recente das 3 naves inimigas
 *   86..88: fração de linha de visão livre (sem asteroide) de cada nave própria para inimigos vivos
 *   89..91: fração de linha de visão livre de cada nave inimiga para naves próprias vivas
 *   92..93: distância mínima própria / inimiga ao Buraco Negro (1.0 fora do Cenário 2)
 *   94..95: fração de naves próprias / inimigas com HP <= 300 expostas em linha de visão limpa
 */
function extract_state_features_v4(eng, team) {
  const f = new Float32Array(FEATURE_DIM_V4);
  f.set(extract_state_features_v3(eng, team), 0);

  const own = [];
  const opp = [];
  for (const s of eng.ships.values()) {
    if (s.team === team) own.push(s);
    else opp.push(s);
  }
  own.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));
  opp.sort((a, b) => (b.alive ? b.hp : -1) - (a.alive ? a.hp : -1));

  const is_ast = Boolean(eng.scenario && eng.scenario.cenario === 1);
  const los_clear = (a, b, b_enemy) => {
    const bx = b_enemy && b.cloaked ? b.prev_x : b.x;
    const by = b_enemy && b.cloaked ? b.prev_y : b.y;
    if (!is_ast) return true;
    return !segment_hits_asteroid(a.x, a.y, bx, by, eng.scenario, 4);
  };

  for (let i = 0; i < 3; i += 1) {
    const s = own[i];
    if (s && s.alive) {
      f[80 + i] = Math.min(1, Math.hypot(s.prev_dx || 0, s.prev_dy || 0) / 360);
      let cnt = 0;
      let clr = 0;
      for (const e of opp) {
        if (!e || !e.alive) continue;
        cnt += 1;
        if (los_clear(s, e, true)) clr += 1;
      }
      f[86 + i] = cnt > 0 ? clr / cnt : 0;
    }
    const e = opp[i];
    if (e && e.alive) {
      f[83 + i] = Math.min(1, Math.hypot(e.prev_dx || 0, e.prev_dy || 0) / 360);
      let cnt = 0;
      let clr = 0;
      for (const o of own) {
        if (!o || !o.alive) continue;
        cnt += 1;
        if (los_clear(o, e, true)) clr += 1;
      }
      f[89 + i] = cnt > 0 ? clr / cnt : 0;
    }
  }

  let own_bh = 1.0;
  let opp_bh = 1.0;
  if (eng.scenario && eng.scenario.cenario === 2 && eng.scenario.black_hole) {
    const aabb = get_black_hole_hit_aabb(eng.scenario.black_hole);
    const bx = (aabb.xmin + aabb.xmax) * 0.5;
    const by = (aabb.ymin + aabb.ymax) * 0.5;
    for (const s of own) {
      if (s && s.alive) own_bh = Math.min(own_bh, Math.hypot(s.x - bx, s.y - by) / 350);
    }
    for (const e of opp) {
      if (e && e.alive) {
        const ex = e.cloaked ? e.prev_x : e.x;
        const ey = e.cloaked ? e.prev_y : e.y;
        opp_bh = Math.min(opp_bh, Math.hypot(ex - bx, ey - by) / 350);
      }
    }
  }
  f[92] = own_bh;
  f[93] = opp_bh;

  let own_kill = 0;
  let opp_kill = 0;
  for (const s of own) {
    if (!s || !s.alive || s.hp > 300) continue;
    for (const e of opp) {
      if (e && e.alive && !e.disabled && los_clear(s, e, true)) {
        own_kill += 1;
        break;
      }
    }
  }
  for (const e of opp) {
    if (!e || !e.alive || e.hp > 300) continue;
    for (const s of own) {
      if (s && s.alive && !s.disabled && los_clear(s, e, true)) {
        opp_kill += 1;
        break;
      }
    }
  }
  f[94] = own_kill / 3;
  f[95] = opp_kill / 3;

  return f;
}

/**
 * MLP compacto em Float32Array puro (zero dependências externas).
 * Suporta inferência ultrarrápida (< 0.05 ms), flattening para OpenAI-ES e backprop + Adam para NNUE.
 */
class CompactMLP {
  constructor(sizes = [FEATURE_DIM, 32, 16, 1], seed = 42) {
    this.sizes = [...sizes];
    this.layers = [];
    const rng = mulberry32(seed);

    for (let l = 0; l < sizes.length - 1; l += 1) {
      const fan_in = sizes[l];
      const fan_out = sizes[l + 1];
      const scale = Math.sqrt(2 / (fan_in + fan_out));
      const w = new Float32Array(fan_out * fan_in);
      const b = new Float32Array(fan_out);
      for (let i = 0; i < w.length; i += 1) {
        w[i] = (rng() * 2 - 1) * scale;
      }
      this.layers.push({ fan_in, fan_out, w, b });
    }
  }

  param_count() {
    let total = 0;
    for (const layer of this.layers) total += layer.w.length + layer.b.length;
    return total;
  }

  get_flat_params() {
    const out = new Float32Array(this.param_count());
    let offset = 0;
    for (const layer of this.layers) {
      out.set(layer.w, offset);
      offset += layer.w.length;
      out.set(layer.b, offset);
      offset += layer.b.length;
    }
    return out;
  }

  set_flat_params(flat) {
    let offset = 0;
    for (const layer of this.layers) {
      layer.w.set(flat.subarray(offset, offset + layer.w.length));
      offset += layer.w.length;
      layer.b.set(flat.subarray(offset, offset + layer.b.length));
      offset += layer.b.length;
    }
  }

  forward(input) {
    let cur = input;
    for (let l = 0; l < this.layers.length; l += 1) {
      const { fan_in, fan_out, w, b } = this.layers[l];
      const next = new Float32Array(fan_out);
      for (let o = 0; o < fan_out; o += 1) {
        let sum = b[o];
        const row = o * fan_in;
        for (let i = 0; i < fan_in; i += 1) {
          sum += w[row + i] * cur[i];
        }
        next[o] = Math.tanh(sum);
      }
      cur = next;
    }
    return cur[0];
  }

  /**
   * Executa um passo de treino em mini-batch com MSE loss + Adam optimizer (para NNUE).
   */
  train_batch(inputs, targets, { lr = 0.003, weight_decay = 1e-4, adam_state = null } = {}) {
    const n_layers = this.layers.length;
    const grad_w = this.layers.map((L) => new Float32Array(L.w.length));
    const grad_b = this.layers.map((L) => new Float32Array(L.b.length));
    const B = inputs.length;
    let total_loss = 0;

    for (let sample = 0; sample < B; sample += 1) {
      const acts = [inputs[sample]];
      let cur = inputs[sample];
      for (let l = 0; l < n_layers; l += 1) {
        const { fan_in, fan_out, w, b } = this.layers[l];
        const next = new Float32Array(fan_out);
        for (let o = 0; o < fan_out; o += 1) {
          let sum = b[o];
          const row = o * fan_in;
          for (let i = 0; i < fan_in; i += 1) sum += w[row + i] * cur[i];
          next[o] = Math.tanh(sum);
        }
        acts.push(next);
        cur = next;
      }

      const pred = cur[0];
      const err = pred - targets[sample];
      total_loss += err * err;

      // dL/dy * (1 - y^2)
      let delta = new Float32Array(1);
      delta[0] = 2 * err * (1 - pred * pred);

      for (let l = n_layers - 1; l >= 0; l -= 1) {
        const { fan_in, fan_out, w } = this.layers[l];
        const prev_a = acts[l];
        const gw = grad_w[l];
        const gb = grad_b[l];
        const next_delta = l > 0 ? new Float32Array(fan_in) : null;

        for (let o = 0; o < fan_out; o += 1) {
          const d = delta[o];
          gb[o] += d;
          const row = o * fan_in;
          for (let i = 0; i < fan_in; i += 1) {
            gw[row + i] += d * prev_a[i];
            if (next_delta) next_delta[i] += w[row + i] * d;
          }
        }
        if (next_delta) {
          for (let i = 0; i < fan_in; i += 1) {
            const a = prev_a[i];
            next_delta[i] *= 1 - a * a;
          }
          delta = next_delta;
        }
      }
    }

    const state = adam_state || {
      t: 0,
      m_w: this.layers.map((L) => new Float32Array(L.w.length)),
      v_w: this.layers.map((L) => new Float32Array(L.w.length)),
      m_b: this.layers.map((L) => new Float32Array(L.b.length)),
      v_b: this.layers.map((L) => new Float32Array(L.b.length)),
    };
    state.t += 1;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, state.t);
    const bc2 = 1 - Math.pow(b2, state.t);
    const inv_b = 1 / Math.max(1, B);

    for (let l = 0; l < n_layers; l += 1) {
      const L = this.layers[l];
      const gw = grad_w[l];
      const gb = grad_b[l];
      const mw = state.m_w[l];
      const vw = state.v_w[l];
      const mb = state.m_b[l];
      const vb = state.v_b[l];

      for (let i = 0; i < L.w.length; i += 1) {
        const g = gw[i] * inv_b + weight_decay * L.w[i];
        mw[i] = b1 * mw[i] + (1 - b1) * g;
        vw[i] = b2 * vw[i] + (1 - b2) * g * g;
        L.w[i] -= lr * (mw[i] / bc1) / (Math.sqrt(vw[i] / bc2) + eps);
      }
      for (let i = 0; i < L.b.length; i += 1) {
        const g = gb[i] * inv_b;
        mb[i] = b1 * mb[i] + (1 - b1) * g;
        vb[i] = b2 * vb[i] + (1 - b2) * g * g;
        L.b[i] -= lr * (mb[i] / bc1) / (Math.sqrt(vb[i] / bc2) + eps);
      }
    }

    return { mse: total_loss * inv_b, adam_state: state };
  }

  toJSON() {
    const flat = this.get_flat_params();
    const rounded = new Array(flat.length);
    for (let i = 0; i < flat.length; i += 1) {
      rounded[i] = Math.round(flat[i] * 10000) / 10000;
    }
    return {
      sizes: this.sizes,
      param_count: flat.length,
      params: rounded,
    };
  }

  static fromJSON(obj) {
    const mlp = new CompactMLP(obj.sizes, 1);
    mlp.set_flat_params(Float32Array.from(obj.params));
    return mlp;
  }
}

module.exports = {
  FEATURE_DIM,
  FEATURE_DIM_V3,
  FEATURE_DIM_V4,
  extract_state_features,
  extract_state_features_v3,
  extract_state_features_v4,
  CompactMLP,
};
