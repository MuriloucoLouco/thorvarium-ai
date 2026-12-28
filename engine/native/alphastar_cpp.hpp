#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace thor {

// Exact flat Float32 layout of models/alphastar_v1.bin (424,239 floats)
struct AlphaStarNetCPP {
  static constexpr int S = 12;
  static constexpr int IN_DIM = 16;
  static constexpr int D = 128;
  static constexpr int N_HEADS = 4;
  static constexpr int HEAD_DIM = 32;
  static constexpr int FF_DIM = 256;
  static constexpr int N_LAYERS = 3;
  static constexpr int EXPECTED_LEN = 424239;

  // Offsets matching models/alphastar_v1.json
  static constexpr int OFF_SLOT_EMB = 0;
  static constexpr int OFF_IN_W = 1536;
  static constexpr int OFF_IN_B = 3584;
  static constexpr int OFF_IN_LN_W = 3712;
  static constexpr int OFF_IN_LN_B = 3840;
  static constexpr int OFF_LAYERS_BASE = 3968;
  static constexpr int LAYER_STRIDE = 132480;
  static constexpr int OFF_OUT_LN_W = 401408;
  static constexpr int OFF_OUT_LN_B = 401536;
  static constexpr int OFF_MOVE_W = 401664;
  static constexpr int OFF_MOVE_B = 405760;
  static constexpr int OFF_TGT_W = 405792;
  static constexpr int OFF_TGT_B = 406176;
  static constexpr int OFF_WEP_W = 406179;
  static constexpr int OFF_WEP_B = 406435;
  static constexpr int OFF_AIM_W = 406437;
  static constexpr int OFF_AIM_B = 407589;
  static constexpr int OFF_VAL0_W = 407598;
  static constexpr int OFF_VAL0_B = 423982;
  static constexpr int OFF_VAL2_W = 424110;
  static constexpr int OFF_VAL2_B = 424238;

  const float* w = nullptr;
  bool enabled = false;

  struct Output {
    float move_logits[3 * 32];
    float tgt_logits[3 * 3];
    float wep_logits[3 * 2];
    float aim_logits[3 * 9];
    float value = 0.0f;
  };

  static inline float gelu(float x) {
    // Exact GELU using std::erff (matches PyTorch & JS < 1e-6)
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * INV_SQRT2));
  }

  static inline void layer_norm(const float* __restrict__ in, float* __restrict__ out,
                                int rows, int dim,
                                const float* __restrict__ gamma,
                                const float* __restrict__ beta) {
    for (int r = 0; r < rows; ++r) {
      const float* xr = in + r * dim;
      float* yr = out + r * dim;
      float mean = 0.0f;
      for (int j = 0; j < dim; ++j) mean += xr[j];
      mean /= static_cast<float>(dim);
      float var_sum = 0.0f;
      for (int j = 0; j < dim; ++j) {
        const float d = xr[j] - mean;
        var_sum += d * d;
      }
      const float inv = 1.0f / std::sqrt(var_sum / static_cast<float>(dim) + 1e-5f);
      for (int j = 0; j < dim; ++j) {
        yr[j] = (xr[j] - mean) * inv * gamma[j] + beta[j];
      }
    }
  }

  static inline void linear_rows(const float* __restrict__ x, int rows, int in_dim,
                                 const float* __restrict__ wt, const float* __restrict__ bias,
                                 int out_dim, float* __restrict__ out,
                                 const uint8_t* __restrict__ skip_mask = nullptr) {
    // Loop over output weights once so wt stays hot in L1/L2 across all rows
    for (int o = 0; o < out_dim; ++o) {
      const float* __restrict__ wo = wt + o * in_dim;
      const float b = bias ? bias[o] : 0.0f;
      for (int r = 0; r < rows; ++r) {
        if (skip_mask && skip_mask[r]) {
          out[r * out_dim + o] = 0.0f;
          continue;
        }
        const float* __restrict__ xr = x + r * in_dim;
        float sum = b;
        #pragma omp simd reduction(+:sum)
        for (int i = 0; i < in_dim; ++i) {
          sum += wo[i] * xr[i];
        }
        out[r * out_dim + o] = sum;
      }
    }
  }

  static inline void encode_obs(const State& st, int team, float obs[S * IN_DIM]) {
    std::memset(obs, 0, sizeof(float) * S * IN_DIM);
    const double flip = (team == 2) ? -1.0 : 1.0;
    const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
    const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
    const double hw = ARENA_WIDTH * 0.5;
    const double hh = ARENA_HEIGHT * 0.5;
    const int own_base = (team == 1) ? 1 : 4;
    const int opp_base = (team == 1) ? 4 : 1;
    const float r_norm = static_cast<float>(std::min(1.0, st.round / 30.0));

    auto write_ship = [&](int tok, const Ship& s, bool is_enemy) {
      if (!s.alive) return;
      float* p = obs + tok * IN_DIM;
      const double sx = (is_enemy && s.cloaked) ? s.prev_x : s.x;
      const double sy = (is_enemy && s.cloaked) ? s.prev_y : s.y;
      p[0] = 1.0f;
      p[1] = is_enemy ? -1.0f : 1.0f;
      p[2] = static_cast<float>(std::max(0.0, s.hp) / std::max(1.0, s.max_hp));
      p[3] = static_cast<float>(((sx - cx) / hw) * flip);
      p[4] = static_cast<float>(((sy - cy) / hh) * flip);
      p[5] = static_cast<float>(((sx - s.prev_x) / 360.0) * flip);
      p[6] = static_cast<float>(((sy - s.prev_y) / 360.0) * flip);
      p[7] = static_cast<float>(s.speed / 360.0);
      p[8] = s.disabled ? 1.0f : 0.0f;
      p[9] = is_enemy ? (s.cloaked ? 1.0f : 0.0f) : (s.can_cloak ? 1.0f : 0.0f);
      p[10] = (s.arma1 == W_LASER || s.arma2 == W_LASER) ? 1.0f : 0.0f;
      p[11] = (s.arma1 == W_TORPEDO || s.arma2 == W_TORPEDO ||
               s.arma1 == W_TRIPLE_TORPEDO || s.arma2 == W_TRIPLE_TORPEDO) ? 1.0f : 0.0f;
      p[12] = (s.arma1 == W_GRENADE || s.arma2 == W_GRENADE) ? 1.0f : 0.0f;
      p[13] = (s.arma1 == W_EMP || s.arma2 == W_EMP) ? 1.0f : 0.0f;
      p[14] = (s.arma1 == W_SHIELD || s.arma2 == W_SHIELD) ? 1.0f : 0.0f;
      p[15] = r_norm;
    };

    for (int i = 0; i < 3; ++i) {
      write_ship(i, st.ships[own_base + i], false);
      write_ship(3 + i, st.ships[opp_base + i], true);
    }

    if (st.cenario == 1 && st.n_asteroids > 1) {
      for (int k = 1; k < st.n_asteroids && k <= 5; ++k) {
        float* p = obs + (6 + (k - 1)) * IN_DIM;
        const double ax = st.asteroids[k].x + ARENA_MIN_X + 48.0;
        const double ay = st.asteroids[k].y + ARENA_MIN_Y + 36.0;
        p[0] = 1.0f;
        p[1] = 0.0f;
        p[3] = static_cast<float>(((ax - cx) / hw) * flip);
        p[4] = static_cast<float>(((ay - cy) / hh) * flip);
        p[15] = r_norm;
      }
    }
  }

  void forward_obs(const float obs[S * IN_DIM], Output& out, bool compute_policy = true) const {
    uint8_t pad_mask[S];
    uint8_t skip_mask[S];
    bool any_active = false;
    for (int s = 0; s < S; ++s) {
      if (obs[s * IN_DIM] < 0.5f) pad_mask[s] = 1;
      else { pad_mask[s] = 0; any_active = true; }
    }
    if (!any_active) pad_mask[0] = 0;
    // Tokens 0..2 (own ships) are always computed for policy; padded tokens >= 3 never contribute to attention or value
    for (int s = 0; s < S; ++s) skip_mask[s] = (s >= 3 && pad_mask[s]) ? 1 : 0;

    alignas(32) float h[S * D];
    alignas(32) float tmp[S * D];
    alignas(32) float qkv[S * 3 * D];
    alignas(32) float attn_out[S * D];
    alignas(32) float ff1[S * FF_DIM];

    // in_proj: Linear(16->128) + LayerNorm + GELU + slot_emb
    linear_rows(obs, S, IN_DIM, w + OFF_IN_W, w + OFF_IN_B, D, tmp);
    layer_norm(tmp, h, S, D, w + OFF_IN_LN_W, w + OFF_IN_LN_B);
    const float* slot = w + OFF_SLOT_EMB;
    for (int i = 0; i < S * D; ++i) h[i] = gelu(h[i]) + slot[i];

    constexpr float SCALE = 0.17677669529663688110f; // 1 / sqrt(32)
    float scores[S];

    for (int L = 0; L < N_LAYERS; ++L) {
      const float* lb = w + OFF_LAYERS_BASE + L * LAYER_STRIDE;
      const float* in_proj_w = lb + 0;
      const float* in_proj_b = lb + 49152;
      const float* out_proj_w = lb + 49536;
      const float* out_proj_b = lb + 65920;
      const float* lin1_w = lb + 66048;
      const float* lin1_b = lb + 98816;
      const float* lin2_w = lb + 99072;
      const float* lin2_b = lb + 131840;
      const float* n1_w = lb + 131968;
      const float* n1_b = lb + 132096;
      const float* n2_w = lb + 132224;
      const float* n2_b = lb + 132352;

      // 1. Pre-LN Self-Attention
      layer_norm(h, tmp, S, D, n1_w, n1_b);
      linear_rows(tmp, S, D, in_proj_w, in_proj_b, 3 * D, qkv, skip_mask);
      std::memset(attn_out, 0, sizeof(attn_out));

      for (int hd = 0; hd < N_HEADS; ++hd) {
        const int hoff = hd * HEAD_DIM;
        for (int i = 0; i < S; ++i) {
          if (skip_mask[i]) continue;
          const float* qi = qkv + i * 3 * D + hoff;
          float max_sc = -1e30f;
          for (int j = 0; j < S; ++j) {
            if (pad_mask[j]) {
              scores[j] = -1e30f;
              continue;
            }
            const float* kj = qkv + j * 3 * D + D + hoff;
            float dot = 0.0f;
            for (int d = 0; d < HEAD_DIM; ++d) dot += qi[d] * kj[d];
            const float sc = dot * SCALE;
            scores[j] = sc;
            if (sc > max_sc) max_sc = sc;
          }
          float sum_exp = 0.0f;
          for (int j = 0; j < S; ++j) {
            if (pad_mask[j]) {
              scores[j] = 0.0f;
            } else {
              scores[j] = std::exp(scores[j] - max_sc);
              sum_exp += scores[j];
            }
          }
          const float inv_e = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          float* ob = attn_out + i * D + hoff;
          for (int j = 0; j < S; ++j) {
            const float wj = scores[j] * inv_e;
            if (wj == 0.0f) continue;
            const float* vj = qkv + j * 3 * D + 2 * D + hoff;
            for (int d = 0; d < HEAD_DIM; ++d) ob[d] += wj * vj[d];
          }
        }
      }
      linear_rows(attn_out, S, D, out_proj_w, out_proj_b, D, tmp, skip_mask);
      for (int i = 0; i < S * D; ++i) h[i] += tmp[i];

      // 2. Pre-LN FFN
      layer_norm(h, tmp, S, D, n2_w, n2_b);
      linear_rows(tmp, S, D, lin1_w, lin1_b, FF_DIM, ff1, skip_mask);
      for (int s = 0; s < S; ++s) {
        if (skip_mask[s]) continue;
        float* fp = ff1 + s * FF_DIM;
        for (int i = 0; i < FF_DIM; ++i) fp[i] = gelu(fp[i]);
      }
      linear_rows(ff1, S, FF_DIM, lin2_w, lin2_b, D, tmp, skip_mask);
      for (int i = 0; i < S * D; ++i) h[i] += tmp[i];
    }

    layer_norm(h, tmp, S, D, w + OFF_OUT_LN_W, w + OFF_OUT_LN_B);

    if (compute_policy) {
      linear_rows(tmp, 3, D, w + OFF_MOVE_W, w + OFF_MOVE_B, 32, out.move_logits);
      linear_rows(tmp, 3, D, w + OFF_TGT_W, w + OFF_TGT_B, 3, out.tgt_logits);
      linear_rows(tmp, 3, D, w + OFF_WEP_W, w + OFF_WEP_B, 2, out.wep_logits);
      linear_rows(tmp, 3, D, w + OFF_AIM_W, w + OFF_AIM_B, 9, out.aim_logits);

      const bool e0 = obs[3 * IN_DIM] > 0.5f;
      const bool e1 = obs[4 * IN_DIM] > 0.5f;
      const bool e2 = obs[5 * IN_DIM] > 0.5f;
      if (e0 || e1 || e2) {
        const bool ea[3] = {e0, e1, e2};
        for (int k = 0; k < 3; ++k) {
          for (int e = 0; e < 3; ++e) {
            if (!ea[e]) out.tgt_logits[k * 3 + e] = -1e4f;
          }
        }
      }
    }

    // Value head: mean pool over active tokens
    alignas(32) float pooled[D];
    std::memset(pooled, 0, sizeof(pooled));
    int active_cnt = 0;
    for (int s = 0; s < S; ++s) {
      if (pad_mask[s]) continue;
      active_cnt += 1;
      const float* sb = tmp + s * D;
      for (int d = 0; d < D; ++d) pooled[d] += sb[d];
    }
    const float inv_c = 1.0f / static_cast<float>(std::max(1, active_cnt));
    for (int d = 0; d < D; ++d) pooled[d] *= inv_c;

    alignas(32) float v1[D];
    linear_rows(pooled, 1, D, w + OFF_VAL0_W, w + OFF_VAL0_B, D, v1);
    for (int d = 0; d < D; ++d) v1[d] = gelu(v1[d]);
    float v2 = 0.0f;
    linear_rows(v1, 1, D, w + OFF_VAL2_W, w + OFF_VAL2_B, 1, &v2);
    out.value = v2;
  }

  void forward_state(const State& st, int team, Output& out, bool compute_policy = true) const {
    alignas(32) float obs[S * IN_DIM];
    encode_obs(st, team, obs);
    forward_obs(obs, out, compute_policy);
  }

  static inline int argmax(const float* arr, int len) {
    int best = 0;
    float bv = arr[0];
    for (int i = 1; i < len; ++i) {
      if (arr[i] > bv) { bv = arr[i]; best = i; }
    }
    return best;
  }

  static inline int sample_logits(const float* arr, int len, double temp, Rng& rng) {
    if (temp <= 1e-4) return argmax(arr, len);
    double max_v = -1e30;
    for (int i = 0; i < len; ++i) {
      const double v = static_cast<double>(arr[i]) / temp;
      if (v > max_v) max_v = v;
    }
    double probs[32];
    double sum = 0.0;
    for (int i = 0; i < len; ++i) {
      probs[i] = std::exp(static_cast<double>(arr[i]) / temp - max_v);
      sum += probs[i];
    }
    double u = rng.next() * sum;
    for (int i = 0; i < len; ++i) {
      u -= probs[i];
      if (u <= 0.0) return i;
    }
    return len - 1;
  }

  static inline TeamPlan decode_plan(const State& st, int team, const Output& out, double temp, Rng* rng) {
    TeamPlan tp{};
    const double flip = (team == 2) ? -1.0 : 1.0;
    const int base = (team == 1) ? 1 : 4;
    const int opp_base = (team == 1) ? 4 : 1;

    int fallback_opp = -1;
    for (int e = 0; e < 3; ++e) {
      if (st.ships[opp_base + e].alive) {
        fallback_opp = opp_base + e;
        break;
      }
    }

    for (int k = 0; k < 3; ++k) {
      const int sid = base + k;
      const Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) {
        tp.m[k].present = false;
        continue;
      }
      tp.m[k].present = true;
      if (s.disabled || fallback_opp < 0) {
        tp.m[k] = {sid, std::round(s.x), std::round(s.y), std::round(s.rotation), W_NONE, std::round(s.x), std::round(s.y), true};
        continue;
      }

      const int bin = (rng && temp > 1e-4) ? sample_logits(out.move_logits + k * 32, 32, temp, *rng) : argmax(out.move_logits + k * 32, 32);
      const int ti = (rng && temp > 1e-4) ? sample_logits(out.tgt_logits + k * 3, 3, temp, *rng) : argmax(out.tgt_logits + k * 3, 3);
      const int ws = (rng && temp > 1e-4) ? sample_logits(out.wep_logits + k * 2, 2, temp, *rng) : argmax(out.wep_logits + k * 2, 2);
      const int am = (rng && temp > 1e-4) ? sample_logits(out.aim_logits + k * 9, 9, temp, *rng) : argmax(out.aim_logits + k * 9, 9);

      const double rad = (bin >= 16) ? 0.88 : 0.45;
      const double ang = (static_cast<double>(bin % 16) / 16.0) * 2.0 * PI;
      double nx = std::clamp(s.x + std::cos(ang) * rad * flip * s.speed, ARENA_MIN_X, ARENA_MAX_X);
      double ny = std::clamp(s.y + std::sin(ang) * rad * flip * s.speed, ARENA_MIN_Y, ARENA_MAX_Y);
      const double d = std::hypot(nx - s.x, ny - s.y);
      if (d > s.speed && d > 1e-6) {
        nx = std::clamp(s.x + (nx - s.x) * (s.speed / d), ARENA_MIN_X, ARENA_MAX_X);
        ny = std::clamp(s.y + (ny - s.y) * (s.speed / d), ARENA_MIN_Y, ARENA_MAX_Y);
      }
      nx = std::round(nx);
      ny = std::round(ny);

      const int cand_id = opp_base + ti;
      const Ship& tgt = st.ships[cand_id].alive ? st.ships[cand_id] : st.ships[fallback_opp];
      const double ex = tgt.cloaked ? tgt.prev_x : tgt.x;
      const double ey = tgt.cloaked ? tgt.prev_y : tgt.y;
      const double vx = ex - tgt.prev_x;
      const double vy = ey - tgt.prev_y;

      double aim_x = ex, aim_y = ey;
      if (am == 1) { aim_x = ex + vx * 0.25; aim_y = ey + vy * 0.25; }
      else if (am == 2) { aim_x = ex + vx * 0.55; aim_y = ey + vy * 0.55; }
      else if (am == 3) { aim_x = ex + vx * 0.90; aim_y = ey + vy * 0.90; }
      else if (am >= 4) {
        const double los_x = ex - s.x;
        const double los_y = ey - s.y;
        const double los_d = std::max(1.0, std::hypot(los_x, los_y));
        const double ux = los_x / los_d;
        const double uy = los_y / los_d;
        const double px = -uy;
        const double py = ux;
        if (am == 4) { aim_x = ex + px * 45.0; aim_y = ey + py * 45.0; }
        else if (am == 5) { aim_x = ex - px * 45.0; aim_y = ey - py * 45.0; }
        else if (am == 6) { aim_x = ex + px * 95.0; aim_y = ey + py * 95.0; }
        else if (am == 7) { aim_x = ex - px * 95.0; aim_y = ey - py * 95.0; }
        else { aim_x = ex - ux * 45.0; aim_y = ey - uy * 45.0; }
      }

      const double tx = std::clamp(std::round(aim_x), ARENA_MIN_X, ARENA_MAX_X);
      const double ty = std::clamp(std::round(aim_y), ARENA_MIN_Y, ARENA_MAX_Y);
      int arma = (ws == 0) ? s.arma1 : s.arma2;
      if (arma == W_CLOAK && !s.can_cloak) arma = (ws == 0) ? s.arma2 : s.arma1;

      tp.m[k] = {sid, nx, ny, std::round(flash_rotation_deg(tx - nx, ty - ny)), arma, tx, ty, true};
    }
    sanitize_team_plan(st, team, tp);
    return tp;
  }

  static inline TeamPlan decode_greedy(const State& st, int team, const Output& out) {
    return decode_plan(st, team, out, 0.0, nullptr);
  }
};

} // namespace thor
