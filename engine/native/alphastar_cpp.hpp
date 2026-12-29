#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace thor {

// Supports ThorvariumAlphaStarNet v2 (12x16, d=128, L=3, 32 move bins, 424,239 floats),
// v3 (12x20 + Black Hole + temporal features, d=160, L=4, 64 move bins, 870,639 floats),
// and v4 (v3 + Autoregressive 3-ship coordination coord_proj, 877,687 floats).
struct AlphaStarNetCPP {
  static constexpr int S = 12;
  static constexpr int MAX_IN_DIM = 20;
  static constexpr int MAX_D = 160;
  static constexpr int MAX_FF_DIM = 320;
  static constexpr int MAX_MOVE_BINS = 64;
  static constexpr int EXPECTED_LEN_V2 = 424239;
  static constexpr int EXPECTED_LEN_V3 = 870639;
  static constexpr int EXPECTED_LEN_V4 = 877687;
  static constexpr int EXPECTED_LEN = EXPECTED_LEN_V2;

  const float* w = nullptr;
  bool enabled = false;
  bool use_coord = false;

  int in_dim = 16;
  int d_model = 128;
  int n_heads = 4;
  int head_dim = 32;
  int ff_dim = 256;
  int n_layers = 3;
  int move_bins = 32;

  int off_slot_emb = 0;
  int off_in_w = 0;
  int off_in_b = 0;
  int off_in_ln_w = 0;
  int off_in_ln_b = 0;
  int off_layers_base = 0;
  int layer_stride = 0;
  int off_out_ln_w = 0;
  int off_out_ln_b = 0;
  int off_coord_move_emb = 0;
  int off_coord_tgt_emb = 0;
  int off_coord_wep_emb = 0;
  int off_coord_aim_emb = 0;
  int off_coord_proj_w = 0;
  int off_coord_proj_b = 0;
  int off_move_w = 0;
  int off_move_b = 0;
  int off_tgt_w = 0;
  int off_tgt_b = 0;
  int off_wep_w = 0;
  int off_wep_b = 0;
  int off_aim_w = 0;
  int off_aim_b = 0;
  int off_val0_w = 0;
  int off_val0_b = 0;
  int off_val2_w = 0;
  int off_val2_b = 0;

  static inline AlphaStarNetCPP from_weights(const float* ptr, size_t len) {
    AlphaStarNetCPP net{};
    if (!ptr) return net;
    if (len >= static_cast<size_t>(EXPECTED_LEN_V4)) {
      net.in_dim = 20;
      net.d_model = 160;
      net.n_heads = 4;
      net.n_layers = 4;
      net.move_bins = 64;
      net.use_coord = true;
    } else if (len >= static_cast<size_t>(EXPECTED_LEN_V3)) {
      net.in_dim = 20;
      net.d_model = 160;
      net.n_heads = 4;
      net.n_layers = 4;
      net.move_bins = 64;
      net.use_coord = false;
    } else if (len >= static_cast<size_t>(EXPECTED_LEN_V2)) {
      net.in_dim = 16;
      net.d_model = 128;
      net.n_heads = 4;
      net.n_layers = 3;
      net.move_bins = 32;
      net.use_coord = false;
    } else {
      return net;
    }
    net.w = ptr;
    net.enabled = true;
    net.head_dim = net.d_model / net.n_heads;
    net.ff_dim = net.d_model * 2;

    const int D = net.d_model;
    const int FF = net.ff_dim;
    int off = 0;
    net.off_slot_emb = off; off += S * D;
    net.off_in_w = off; off += D * net.in_dim;
    net.off_in_b = off; off += D;
    net.off_in_ln_w = off; off += D;
    net.off_in_ln_b = off; off += D;
    net.off_layers_base = off;
    net.layer_stride = 3 * D * D + 3 * D + D * D + D + FF * D + FF + D * FF + D + 4 * D;
    off += net.n_layers * net.layer_stride;
    net.off_out_ln_w = off; off += D;
    net.off_out_ln_b = off; off += D;
    if (net.use_coord) {
      net.off_coord_move_emb = off; off += net.move_bins * 16;
      net.off_coord_tgt_emb = off; off += 3 * 8;
      net.off_coord_wep_emb = off; off += 2 * 4;
      net.off_coord_aim_emb = off; off += 9 * 8;
      net.off_coord_proj_w = off; off += D * 36;
      net.off_coord_proj_b = off; off += D;
    }
    net.off_move_w = off; off += net.move_bins * D;
    net.off_move_b = off; off += net.move_bins;
    net.off_tgt_w = off; off += 3 * D;
    net.off_tgt_b = off; off += 3;
    net.off_wep_w = off; off += 2 * D;
    net.off_wep_b = off; off += 2;
    net.off_aim_w = off; off += 9 * D;
    net.off_aim_b = off; off += 9;
    net.off_val0_w = off; off += D * D;
    net.off_val0_b = off; off += D;
    net.off_val2_w = off; off += D;
    net.off_val2_b = off; off += 1;
    return net;
  }

  struct Output {
    float move_logits[3 * MAX_MOVE_BINS];
    float tgt_logits[3 * 3];
    float wep_logits[3 * 2];
    float aim_logits[3 * 9];
    float own_h[3 * MAX_D];
    bool own_alive[3] = {false, false, false};
    bool enemy_alive[3] = {false, false, false};
    float value = 0.0f;
    int move_bins = 32;
    bool use_coord = false;
  };

  __attribute__((optimize("fast-math", "unroll-loops")))
  static inline float gelu(float x) {
    // Fast tanh-GELU approximation (< 1e-4 diff vs erf, ~5x faster on CPU)
    constexpr float C0 = 0.7978845608f; // sqrt(2/pi)
    constexpr float C1 = 0.044715f;
    const float x3 = x * x * x;
    return 0.5f * x * (1.0f + std::tanh(C0 * (x + C1 * x3)));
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

  __attribute__((optimize("fast-math", "unroll-loops")))
  static inline void linear_rows(const float* __restrict__ x, int rows, int in_dim,
                                 const float* __restrict__ wt, const float* __restrict__ bias,
                                 int out_dim, float* __restrict__ out,
                                 const uint8_t* __restrict__ skip_mask = nullptr) {
    // Compacta índices ativos uma vez e usa 4 acumuladores (esconde latência FMA AVX2!)
    int active_r[S];
    int n_act = 0;
    for (int r = 0; r < rows; ++r) {
      if (skip_mask && skip_mask[r]) {
        std::memset(out + r * out_dim, 0, sizeof(float) * out_dim);
      } else {
        active_r[n_act++] = r;
      }
    }
    int o = 0;
    for (; o + 3 < out_dim; o += 4) {
      const float* __restrict__ w0 = wt + (o + 0) * in_dim;
      const float* __restrict__ w1 = wt + (o + 1) * in_dim;
      const float* __restrict__ w2 = wt + (o + 2) * in_dim;
      const float* __restrict__ w3 = wt + (o + 3) * in_dim;
      const float b0 = bias ? bias[o + 0] : 0.0f;
      const float b1 = bias ? bias[o + 1] : 0.0f;
      const float b2 = bias ? bias[o + 2] : 0.0f;
      const float b3 = bias ? bias[o + 3] : 0.0f;
      for (int ai = 0; ai < n_act; ++ai) {
        const int r = active_r[ai];
        const float* __restrict__ xr = x + r * in_dim;
        float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
        #pragma omp simd reduction(+:s0,s1,s2,s3)
        for (int i = 0; i < in_dim; ++i) {
          const float xi = xr[i];
          s0 += w0[i] * xi;
          s1 += w1[i] * xi;
          s2 += w2[i] * xi;
          s3 += w3[i] * xi;
        }
        float* __restrict__ yr = out + r * out_dim + o;
        yr[0] = s0; yr[1] = s1; yr[2] = s2; yr[3] = s3;
      }
    }
    for (; o < out_dim; ++o) {
      const float* __restrict__ wo = wt + o * in_dim;
      const float b = bias ? bias[o] : 0.0f;
      for (int ai = 0; ai < n_act; ++ai) {
        const int r = active_r[ai];
        const float* __restrict__ xr = x + r * in_dim;
        float sum = b;
        #pragma omp simd reduction(+:sum)
        for (int i = 0; i < in_dim; ++i) sum += wo[i] * xr[i];
        out[r * out_dim + o] = sum;
      }
    }
  }

  inline void encode_obs(const State& st, int team, float* obs) const {
    const int IN = in_dim;
    std::memset(obs, 0, sizeof(float) * S * IN);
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
      float* p = obs + tok * IN;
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
      if (IN >= 20) {
        p[16] = static_cast<float>((s.prev_dx / 360.0) * flip);
        p[17] = static_cast<float>((s.prev_dy / 360.0) * flip);
        p[18] = static_cast<float>(s.last_arma / 8.0);
        p[19] = static_cast<float>((s.hp - s.prev_hp) / std::max(1.0, s.max_hp));
      }
    };

    for (int i = 0; i < 3; ++i) {
      write_ship(i, st.ships[own_base + i], false);
      write_ship(3 + i, st.ships[opp_base + i], true);
    }

    if (st.cenario == 1 && st.n_asteroids > 1) {
      for (int k = 1; k < st.n_asteroids && k <= 5; ++k) {
        float* p = obs + (6 + (k - 1)) * IN;
        const double ax = st.asteroids[k].x + ARENA_MIN_X + 48.0;
        const double ay = st.asteroids[k].y + ARENA_MIN_Y + 36.0;
        p[0] = 1.0f;
        p[1] = 0.0f;
        p[3] = static_cast<float>(((ax - cx) / hw) * flip);
        p[4] = static_cast<float>(((ay - cy) / hh) * flip);
        p[15] = r_norm;
      }
    } else if (IN >= 20 && st.cenario == 2 && st.has_bh) {
      float* p = obs + 11 * IN;
      p[0] = 1.0f;
      p[1] = 0.5f;
      p[3] = static_cast<float>(((st.bh_x - cx) / hw) * flip);
      p[4] = static_cast<float>(((st.bh_y - cy) / hh) * flip);
      p[15] = r_norm;
    }
  }

  inline void add_coord_delta(float* __restrict__ ctx, int am, int at, int aw, int aa) const {
    alignas(32) float emb[36];
    std::memcpy(emb + 0, w + off_coord_move_emb + am * 16, sizeof(float) * 16);
    std::memcpy(emb + 16, w + off_coord_tgt_emb + at * 8, sizeof(float) * 8);
    std::memcpy(emb + 24, w + off_coord_wep_emb + aw * 4, sizeof(float) * 4);
    std::memcpy(emb + 28, w + off_coord_aim_emb + aa * 8, sizeof(float) * 8);
    alignas(32) float delta[MAX_D];
    linear_rows(emb, 1, 36, w + off_coord_proj_w, w + off_coord_proj_b, d_model, delta);
    for (int d = 0; d < d_model; ++d) ctx[d] += delta[d];
  }

  inline void ship_heads_single(const float* __restrict__ hk, const bool enemy_alive[3],
                                float* __restrict__ ml, float* __restrict__ tl,
                                float* __restrict__ wl, float* __restrict__ al) const {
    const int D = d_model;
    linear_rows(hk, 1, D, w + off_move_w, w + off_move_b, move_bins, ml);
    linear_rows(hk, 1, D, w + off_tgt_w, w + off_tgt_b, 3, tl);
    linear_rows(hk, 1, D, w + off_wep_w, w + off_wep_b, 2, wl);
    linear_rows(hk, 1, D, w + off_aim_w, w + off_aim_b, 9, al);
    if (enemy_alive[0] || enemy_alive[1] || enemy_alive[2]) {
      for (int e = 0; e < 3; ++e) {
        if (!enemy_alive[e]) tl[e] = -1e4f;
      }
    }
  }

  void forward_obs(const float* obs, Output& out, bool compute_policy = true) const {
    const int IN = in_dim;
    const int D = d_model;
    const int FF = ff_dim;
    out.move_bins = move_bins;
    out.use_coord = use_coord;

    uint8_t pad_mask[S];
    uint8_t skip_mask[S];
    bool any_active = false;
    for (int s = 0; s < S; ++s) {
      if (obs[s * IN] < 0.5f) pad_mask[s] = 1;
      else { pad_mask[s] = 0; any_active = true; }
    }
    if (!any_active) pad_mask[0] = 0;
    for (int s = 0; s < S; ++s) skip_mask[s] = (s >= 3 && pad_mask[s]) ? 1 : 0;

    alignas(32) float h[S * MAX_D];
    alignas(32) float tmp[S * MAX_D];
    alignas(32) float qkv[S * 3 * MAX_D];
    alignas(32) float attn_out[S * MAX_D];
    alignas(32) float ff1[S * MAX_FF_DIM];

    linear_rows(obs, S, IN, w + off_in_w, w + off_in_b, D, tmp);
    layer_norm(tmp, h, S, D, w + off_in_ln_w, w + off_in_ln_b);
    const float* slot = w + off_slot_emb;
    for (int i = 0; i < S * D; ++i) h[i] = gelu(h[i]) + slot[i];

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    float scores[S];

    const int qkv_w_sz = 3 * D * D;
    const int qkv_b_sz = 3 * D;
    const int out_w_sz = D * D;
    const int lin1_w_sz = FF * D;
    const int lin2_w_sz = D * FF;

    for (int L = 0; L < n_layers; ++L) {
      const float* lb = w + off_layers_base + L * layer_stride;
      int lo = 0;
      const float* in_proj_w = lb + lo; lo += qkv_w_sz;
      const float* in_proj_b = lb + lo; lo += qkv_b_sz;
      const float* out_proj_w = lb + lo; lo += out_w_sz;
      const float* out_proj_b = lb + lo; lo += D;
      const float* lin1_w = lb + lo; lo += lin1_w_sz;
      const float* lin1_b = lb + lo; lo += FF;
      const float* lin2_w = lb + lo; lo += lin2_w_sz;
      const float* lin2_b = lb + lo; lo += D;
      const float* n1_w = lb + lo; lo += D;
      const float* n1_b = lb + lo; lo += D;
      const float* n2_w = lb + lo; lo += D;
      const float* n2_b = lb + lo;

      layer_norm(h, tmp, S, D, n1_w, n1_b);
      linear_rows(tmp, S, D, in_proj_w, in_proj_b, 3 * D, qkv, skip_mask);
      std::memset(attn_out, 0, sizeof(float) * S * D);

      for (int hd = 0; hd < n_heads; ++hd) {
        const int hoff = hd * head_dim;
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
            for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
            const float sc = dot * scale;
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
            for (int d = 0; d < head_dim; ++d) ob[d] += wj * vj[d];
          }
        }
      }
      linear_rows(attn_out, S, D, out_proj_w, out_proj_b, D, tmp, skip_mask);
      for (int i = 0; i < S * D; ++i) h[i] += tmp[i];

      layer_norm(h, tmp, S, D, n2_w, n2_b);
      linear_rows(tmp, S, D, lin1_w, lin1_b, FF, ff1, skip_mask);
      for (int s = 0; s < S; ++s) {
        if (skip_mask[s]) continue;
        float* fp = ff1 + s * FF;
        for (int i = 0; i < FF; ++i) fp[i] = gelu(fp[i]);
      }
      linear_rows(ff1, S, FF, lin2_w, lin2_b, D, tmp, skip_mask);
      for (int i = 0; i < S * D; ++i) h[i] += tmp[i];
    }

    layer_norm(h, tmp, S, D, w + off_out_ln_w, w + off_out_ln_b);

    if (compute_policy) {
      std::memcpy(out.own_h, tmp, sizeof(float) * 3 * D);
      out.own_alive[0] = obs[0 * IN] > 0.5f;
      out.own_alive[1] = obs[1 * IN] > 0.5f;
      out.own_alive[2] = obs[2 * IN] > 0.5f;
      out.enemy_alive[0] = obs[3 * IN] > 0.5f;
      out.enemy_alive[1] = obs[4 * IN] > 0.5f;
      out.enemy_alive[2] = obs[5 * IN] > 0.5f;

      if (use_coord) {
        alignas(32) float ctx[MAX_D];
        alignas(32) float hk[MAX_D];
        std::memset(ctx, 0, sizeof(float) * D);
        for (int k = 0; k < 3; ++k) {
          const float* base = tmp + k * D;
          for (int d = 0; d < D; ++d) hk[d] = base[d] + ctx[d];
          float* ml = out.move_logits + k * move_bins;
          float* tl = out.tgt_logits + k * 3;
          float* wl = out.wep_logits + k * 2;
          float* al = out.aim_logits + k * 9;
          ship_heads_single(hk, out.enemy_alive, ml, tl, wl, al);
          if (k < 2 && out.own_alive[k]) {
            const int am = argmax(ml, move_bins);
            const int at = argmax(tl, 3);
            const int aw = argmax(wl, 2);
            const int aa = argmax(al, 9);
            add_coord_delta(ctx, am, at, aw, aa);
          }
        }
      } else {
        linear_rows(tmp, 3, D, w + off_move_w, w + off_move_b, move_bins, out.move_logits);
        linear_rows(tmp, 3, D, w + off_tgt_w, w + off_tgt_b, 3, out.tgt_logits);
        linear_rows(tmp, 3, D, w + off_wep_w, w + off_wep_b, 2, out.wep_logits);
        linear_rows(tmp, 3, D, w + off_aim_w, w + off_aim_b, 9, out.aim_logits);

        if (out.enemy_alive[0] || out.enemy_alive[1] || out.enemy_alive[2]) {
          for (int k = 0; k < 3; ++k) {
            for (int e = 0; e < 3; ++e) {
              if (!out.enemy_alive[e]) out.tgt_logits[k * 3 + e] = -1e4f;
            }
          }
        }
      }
    }

    alignas(32) float pooled[MAX_D];
    std::memset(pooled, 0, sizeof(float) * D);
    int active_cnt = 0;
    for (int s = 0; s < S; ++s) {
      if (pad_mask[s]) continue;
      active_cnt += 1;
      const float* sb = tmp + s * D;
      for (int d = 0; d < D; ++d) pooled[d] += sb[d];
    }
    const float inv_c = 1.0f / static_cast<float>(std::max(1, active_cnt));
    for (int d = 0; d < D; ++d) pooled[d] *= inv_c;

    alignas(32) float v1[MAX_D];
    linear_rows(pooled, 1, D, w + off_val0_w, w + off_val0_b, D, v1);
    for (int d = 0; d < D; ++d) v1[d] = gelu(v1[d]);
    float v2 = 0.0f;
    linear_rows(v1, 1, D, w + off_val2_w, w + off_val2_b, 1, &v2);
    out.value = v2;
  }

  void forward_state(const State& st, int team, Output& out, bool compute_policy = true) const {
    alignas(32) float obs[S * MAX_IN_DIM];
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
    double probs[MAX_MOVE_BINS];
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
    const int mbins = (out.move_bins == 64) ? 64 : 32;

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

      const int bin = (rng && temp > 1e-4) ? sample_logits(out.move_logits + k * mbins, mbins, temp, *rng) : argmax(out.move_logits + k * mbins, mbins);
      const int ti = (rng && temp > 1e-4) ? sample_logits(out.tgt_logits + k * 3, 3, temp, *rng) : argmax(out.tgt_logits + k * 3, 3);
      const int ws = (rng && temp > 1e-4) ? sample_logits(out.wep_logits + k * 2, 2, temp, *rng) : argmax(out.wep_logits + k * 2, 2);
      const int am = (rng && temp > 1e-4) ? sample_logits(out.aim_logits + k * 9, 9, temp, *rng) : argmax(out.aim_logits + k * 9, 9);

      static constexpr double RINGS_64[4] = {0.20, 0.45, 0.72, 0.96};
      const double rad = (mbins == 64) ? RINGS_64[bin / 16] : ((bin >= 16) ? 0.88 : 0.45);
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

  inline TeamPlan decode_plan_ar(const State& st, int team, const Output& out, double temp, Rng* rng) const {
    if (!use_coord || !rng || temp <= 1e-4) {
      return decode_plan(st, team, out, temp, rng);
    }
    // Autoregressive stochastic sampling (ship 0 -> ship 1 -> ship 2) for v4
    const int D = d_model;
    alignas(32) float ctx[MAX_D];
    alignas(32) float hk[MAX_D];
    std::memset(ctx, 0, sizeof(float) * D);

    int chosen_bin[3] = {0, 0, 0};
    int chosen_ti[3] = {0, 0, 0};
    int chosen_ws[3] = {0, 0, 0};
    int chosen_am[3] = {0, 0, 0};

    float ml[MAX_MOVE_BINS], tl[3], wl[2], al[9];
    for (int k = 0; k < 3; ++k) {
      const float* base = out.own_h + k * D;
      for (int d = 0; d < D; ++d) hk[d] = base[d] + ctx[d];
      ship_heads_single(hk, out.enemy_alive, ml, tl, wl, al);
      chosen_bin[k] = sample_logits(ml, move_bins, temp, *rng);
      chosen_ti[k] = sample_logits(tl, 3, temp, *rng);
      chosen_ws[k] = sample_logits(wl, 2, temp, *rng);
      chosen_am[k] = sample_logits(al, 9, temp, *rng);
      if (k < 2 && out.own_alive[k]) {
        add_coord_delta(ctx, chosen_bin[k], chosen_ti[k], chosen_ws[k], chosen_am[k]);
      }
    }

    // Build synthetic Output with chosen argmaxes or decode directly
    TeamPlan tp{};
    const double flip = (team == 2) ? -1.0 : 1.0;
    const int base = (team == 1) ? 1 : 4;
    const int opp_base = (team == 1) ? 4 : 1;
    const int mbins = (move_bins == 64) ? 64 : 32;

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

      const int bin = chosen_bin[k];
      const int ti = chosen_ti[k];
      const int ws = chosen_ws[k];
      const int am = chosen_am[k];

      static constexpr double RINGS_64[4] = {0.20, 0.45, 0.72, 0.96};
      const double rad = (mbins == 64) ? RINGS_64[bin / 16] : ((bin >= 16) ? 0.88 : 0.45);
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
};

} // namespace thor
