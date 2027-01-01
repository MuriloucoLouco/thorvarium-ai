#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "alphastar_cpp.hpp"

namespace thor {

// Native C++17 AVX2 inference engine for AlphaZero v6 (ThorvariumV6Net):
//   - Pre-RMSNorm + Multi-Head Self-Attention + SwiGLU FFN
//   - HL-Gauss distributional value head (51 bins in [-1, 1])
//   - Autoregressive 3-ship coordination (48-dim coord_proj)
//   - Bilinear Q(s, a_my, a_opp) critic predicting K x M payoff matrices in 1 pass
//   - Duck-typed interface compatible with AlphaStarNetCPP & run_super_hybrid_search
struct V6NetCPP {
  static constexpr int S = 12;
  static constexpr int IN_DIM = 20;
  static constexpr int MOVE_BINS = 64;
  static constexpr int MAX_D = 512;
  static constexpr int MAX_FF = 1280;
  static constexpr int MAX_VBINS = 101;
  static constexpr int MAX_Q = 128;

  const float* w = nullptr;
  bool enabled = false;
  bool use_coord = true;

  int in_dim = IN_DIM;
  int d_model = 224;
  int n_heads = 7;
  int head_dim = 32;
  int n_layers = 6;
  int ff_dim = 576;
  int move_bins = MOVE_BINS;
  int value_bins = 51;
  int q_dim = 96;

  // Flat float32 offsets matching gpu_pack/export_v6.py
  int off_slot_emb = 0;
  int off_in0_w = 0, off_in0_b = 0, off_in1_w = 0;
  int off_blocks_base = 0;
  int block_stride = 0;
  int off_out_norm_w = 0;
  int off_coord_move_emb = 0, off_coord_tgt_emb = 0, off_coord_wep_emb = 0, off_coord_aim_emb = 0;
  int off_coord_proj_w = 0, off_coord_proj_b = 0;
  int off_move_w = 0, off_move_b = 0;
  int off_tgt_w = 0, off_tgt_b = 0;
  int off_wep_w = 0, off_wep_b = 0;
  int off_aim_w = 0, off_aim_b = 0;
  int off_val0_w = 0, off_val0_b = 0;
  int off_val2_w = 0, off_val2_b = 0;
  int off_q_state_w = 0, off_q_state_b = 0;
  int off_q_my0_w = 0, off_q_my0_b = 0, off_q_my2_w = 0, off_q_my2_b = 0;
  int off_q_opp0_w = 0, off_q_opp0_b = 0, off_q_opp2_w = 0, off_q_opp2_b = 0;
  int off_q_my_bias_w = 0, off_q_my_bias_b = 0;
  int off_q_opp_bias_w = 0, off_q_opp_bias_b = 0;
  int expected_len = 0;

  struct Output {
    float move_logits[3 * MOVE_BINS];
    float tgt_logits[3 * 3];
    float wep_logits[3 * 2];
    float aim_logits[3 * 9];
    float own_h[3 * MAX_D];
    float pooled[MAX_D];
    bool own_alive[3] = {false, false, false};
    bool enemy_alive[3] = {false, false, false};
    float value = 0.0f;
    int move_bins = MOVE_BINS;
    bool use_coord = true;
  };

  static inline V6NetCPP from_weights(const float* ptr, size_t len,
                                      int d_model = 224, int n_heads = 7, int n_layers = 6,
                                      int ff_dim = 576, int value_bins = 51, int q_dim = 96) {
    V6NetCPP net{};
    if (!ptr || d_model <= 0 || d_model > MAX_D || n_heads <= 0 || d_model % n_heads != 0 ||
        n_layers <= 0 || ff_dim <= 0 || ff_dim > MAX_FF || value_bins <= 0 || value_bins > MAX_VBINS ||
        q_dim <= 0 || q_dim > MAX_Q) {
      return net;
    }
    net.w = ptr;
    net.d_model = d_model;
    net.n_heads = n_heads;
    net.head_dim = d_model / n_heads;
    net.n_layers = n_layers;
    net.ff_dim = ff_dim;
    net.value_bins = value_bins;
    net.q_dim = q_dim;

    const int D = d_model;
    const int FF = ff_dim;
    const int Q = q_dim;
    int off = 0;
    net.off_slot_emb = off; off += S * D;
    net.off_in0_w = off; off += D * IN_DIM;
    net.off_in0_b = off; off += D;
    net.off_in1_w = off; off += D;

    net.off_blocks_base = off;
    net.block_stride =
        D +              // norm1.weight
        3 * D * D +      // attn.in_proj_weight
        3 * D +          // attn.in_proj_bias
        D * D +          // attn.out_proj.weight
        D +              // attn.out_proj.bias
        D +              // norm2.weight
        FF * D +         // w_gate.weight
        FF * D +         // w_up.weight
        D * FF;          // w_down.weight
    off += n_layers * net.block_stride;

    net.off_out_norm_w = off; off += D;
    net.off_coord_move_emb = off; off += MOVE_BINS * 24;
    net.off_coord_tgt_emb = off; off += 3 * 8;
    net.off_coord_wep_emb = off; off += 2 * 4;
    net.off_coord_aim_emb = off; off += 9 * 12;
    net.off_coord_proj_w = off; off += D * 48;
    net.off_coord_proj_b = off; off += D;

    net.off_move_w = off; off += MOVE_BINS * D;
    net.off_move_b = off; off += MOVE_BINS;
    net.off_tgt_w = off; off += 3 * D;
    net.off_tgt_b = off; off += 3;
    net.off_wep_w = off; off += 2 * D;
    net.off_wep_b = off; off += 2;
    net.off_aim_w = off; off += 9 * D;
    net.off_aim_b = off; off += 9;

    net.off_val0_w = off; off += D * D;
    net.off_val0_b = off; off += D;
    net.off_val2_w = off; off += value_bins * D;
    net.off_val2_b = off; off += value_bins;

    net.off_q_state_w = off; off += Q * D;
    net.off_q_state_b = off; off += Q;
    net.off_q_my0_w = off; off += Q * (144 + Q);
    net.off_q_my0_b = off; off += Q;
    net.off_q_my2_w = off; off += Q * Q;
    net.off_q_my2_b = off; off += Q;
    net.off_q_opp0_w = off; off += Q * (144 + Q);
    net.off_q_opp0_b = off; off += Q;
    net.off_q_opp2_w = off; off += Q * Q;
    net.off_q_opp2_b = off; off += Q;
    net.off_q_my_bias_w = off; off += Q;
    net.off_q_my_bias_b = off; off += 1;
    net.off_q_opp_bias_w = off; off += Q;
    net.off_q_opp_bias_b = off; off += 1;

    net.expected_len = off;
    if (len < static_cast<size_t>(off)) return V6NetCPP{};
    net.enabled = true;
    return net;
  }

  __attribute__((optimize("fast-math", "unroll-loops")))
  static inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
  }

  __attribute__((optimize("fast-math", "unroll-loops")))
  static inline void rms_norm(const float* __restrict__ in, float* __restrict__ out,
                              int rows, int dim, const float* __restrict__ gamma,
                              const uint8_t* __restrict__ skip_mask = nullptr) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (int r = 0; r < rows; ++r) {
      if (skip_mask && skip_mask[r]) {
        std::memset(out + r * dim, 0, sizeof(float) * dim);
        continue;
      }
      const float* __restrict__ xr = in + r * dim;
      float* __restrict__ yr = out + r * dim;
      float sq = 0.0f;
      #pragma omp simd reduction(+:sq)
      for (int j = 0; j < dim; ++j) sq += xr[j] * xr[j];
      const float inv = 1.0f / std::sqrt(sq * inv_dim + 1e-6f);
      #pragma omp simd
      for (int j = 0; j < dim; ++j) yr[j] = xr[j] * inv * gamma[j];
    }
  }

  inline void encode_obs(const State& st, int team, float* obs) const {
    AlphaStarNetCPP helper{};
    helper.in_dim = IN_DIM;
    helper.encode_obs(st, team, obs);
  }

  inline void ship_heads_single(const float* hk, const bool enemy_alive[3],
                                float* ml, float* tl, float* wl, float* al) const {
    const int D = d_model;
    AlphaStarNetCPP::linear_rows(hk, 1, D, w + off_move_w, w + off_move_b, MOVE_BINS, ml);
    AlphaStarNetCPP::linear_rows(hk, 1, D, w + off_tgt_w, w + off_tgt_b, 3, tl);
    AlphaStarNetCPP::linear_rows(hk, 1, D, w + off_wep_w, w + off_wep_b, 2, wl);
    AlphaStarNetCPP::linear_rows(hk, 1, D, w + off_aim_w, w + off_aim_b, 9, al);
    if (enemy_alive[0] || enemy_alive[1] || enemy_alive[2]) {
      for (int e = 0; e < 3; ++e) {
        if (!enemy_alive[e]) tl[e] = -1e4f;
      }
    }
  }

  inline void embed_ship_action(int am, int at, int aw, int aa, float* out48) const {
    am = std::clamp(am, 0, MOVE_BINS - 1);
    at = std::clamp(at, 0, 2);
    aw = std::clamp(aw, 0, 1);
    aa = std::clamp(aa, 0, 8);
    std::memcpy(out48 + 0,  w + off_coord_move_emb + am * 24, sizeof(float) * 24);
    std::memcpy(out48 + 24, w + off_coord_tgt_emb  + at * 8,  sizeof(float) * 8);
    std::memcpy(out48 + 32, w + off_coord_wep_emb  + aw * 4,  sizeof(float) * 4);
    std::memcpy(out48 + 36, w + off_coord_aim_emb  + aa * 12, sizeof(float) * 12);
  }

  inline void add_coord_delta(float* ctx, int am, int at, int aw, int aa) const {
    float emb[48];
    embed_ship_action(am, at, aw, aa, emb);
    alignas(32) float delta[MAX_D];
    AlphaStarNetCPP::linear_rows(emb, 1, 48, w + off_coord_proj_w, w + off_coord_proj_b, d_model, delta);
    #pragma omp simd
    for (int d = 0; d < d_model; ++d) ctx[d] += delta[d];
  }

  inline float hl_gauss_value(const float* logits) const {
    const int B = value_bins;
    float mx = logits[0];
    for (int i = 1; i < B; ++i) {
      if (logits[i] > mx) mx = logits[i];
    }
    float probs[MAX_VBINS];
    float sum = 0.0f;
    for (int i = 0; i < B; ++i) {
      probs[i] = std::exp(logits[i] - mx);
      sum += probs[i];
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    const float bw = 2.0f / static_cast<float>(B);
    float val = 0.0f;
    for (int i = 0; i < B; ++i) {
      const float center = -1.0f + (static_cast<float>(i) + 0.5f) * bw;
      val += (probs[i] * inv_s) * center;
    }
    return val;
  }

  inline void fill_greedy_heads(Output& out) const {
    const int D = d_model;
    alignas(32) float ctx[MAX_D];
    alignas(32) float hk[MAX_D];
    std::memset(ctx, 0, sizeof(float) * D);
    for (int k = 0; k < 3; ++k) {
      const float* base = out.own_h + k * D;
      #pragma omp simd
      for (int d = 0; d < D; ++d) hk[d] = base[d] + ctx[d];
      float* ml = out.move_logits + k * MOVE_BINS;
      float* tl = out.tgt_logits + k * 3;
      float* wl = out.wep_logits + k * 2;
      float* al = out.aim_logits + k * 9;
      ship_heads_single(hk, out.enemy_alive, ml, tl, wl, al);
      if (k < 2 && out.own_alive[k]) {
        const int am = AlphaStarNetCPP::argmax(ml, MOVE_BINS);
        const int at = AlphaStarNetCPP::argmax(tl, 3);
        const int aw = AlphaStarNetCPP::argmax(wl, 2);
        const int aa = AlphaStarNetCPP::argmax(al, 9);
        add_coord_delta(ctx, am, at, aw, aa);
      }
    }
  }

  // Batched forward over 1 or 2 observations (compacting active rows for L1 weight reuse)
  void forward_obs_batch(const float* obs_a, Output& out_a,
                         const float* obs_b, Output* out_b,
                         bool compute_policy = true) const {
    const int D = d_model;
    const int FF = ff_dim;
    const int H = n_heads;
    const int HD = head_dim;
    const int n_batch = obs_b ? 2 : 1;

    uint8_t pad[2][S];
    int act_idx[2][S];
    int n_act[2] = {0, 0};
    for (int b = 0; b < n_batch; ++b) {
      const float* ob = (b == 0) ? obs_a : obs_b;
      for (int s = 0; s < S; ++s) {
        pad[b][s] = (ob[s * IN_DIM] < 0.5f) ? 1 : 0;
        if (!pad[b][s]) act_idx[b][n_act[b]++] = s;
      }
      if (n_act[b] == 0) {
        pad[b][0] = 0;
        act_idx[b][n_act[b]++] = 0;
      }
    }

    const int n_tot = n_act[0] + n_act[1];
    alignas(32) float obs_c[2 * S * IN_DIM];
    int row_b[2 * S];
    int row_s[2 * S];
    int r = 0;
    for (int b = 0; b < n_batch; ++b) {
      const float* ob = (b == 0) ? obs_a : obs_b;
      for (int k = 0; k < n_act[b]; ++k) {
        const int s = act_idx[b][k];
        std::memcpy(obs_c + r * IN_DIM, ob + s * IN_DIM, sizeof(float) * IN_DIM);
        row_b[r] = b;
        row_s[r] = s;
        r++;
      }
    }

    std::vector<float> h(static_cast<size_t>(n_tot) * D);
    std::vector<float> tmp(static_cast<size_t>(n_tot) * D);
    std::vector<float> qkv(static_cast<size_t>(n_tot) * 3 * D);
    std::vector<float> attn_out(static_cast<size_t>(n_tot) * D);
    std::vector<float> ff_gate(static_cast<size_t>(n_tot) * FF);
    std::vector<float> ff_up(static_cast<size_t>(n_tot) * FF);

    // in_proj: Linear(20->D) -> RMSNorm -> SiLU + slot_emb
    AlphaStarNetCPP::linear_rows(obs_c, n_tot, IN_DIM, w + off_in0_w, w + off_in0_b, D, tmp.data());
    rms_norm(tmp.data(), h.data(), n_tot, D, w + off_in1_w);
    const float* slot = w + off_slot_emb;
    for (int i = 0; i < n_tot; ++i) {
      float* hi = h.data() + i * D;
      const float* sl = slot + row_s[i] * D;
      for (int d = 0; d < D; ++d) hi[d] = silu(hi[d]) + sl[d];
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    float scores[S];

    for (int L = 0; L < n_layers; ++L) {
      const int lb = off_blocks_base + L * block_stride;
      const float* n1_w = w + lb;
      const float* qkv_w = n1_w + D;
      const float* qkv_b = qkv_w + 3 * D * D;
      const float* out_w = qkv_b + 3 * D;
      const float* out_b = out_w + D * D;
      const float* n2_w = out_b + D;
      const float* wg_w = n2_w + D;
      const float* wu_w = wg_w + FF * D;
      const float* wd_w = wu_w + FF * D;

      // 1. Pre-RMSNorm + Multi-Head Self-Attention
      rms_norm(h.data(), tmp.data(), n_tot, D, n1_w);
      AlphaStarNetCPP::linear_rows(tmp.data(), n_tot, D, qkv_w, qkv_b, 3 * D, qkv.data());
      std::fill(attn_out.begin(), attn_out.end(), 0.0f);

      int base_r = 0;
      for (int b = 0; b < n_batch; ++b) {
        const int nb = n_act[b];
        for (int hd = 0; hd < H; ++hd) {
          const int hoff = hd * HD;
          for (int i = 0; i < nb; ++i) {
            const float* qi = qkv.data() + (base_r + i) * 3 * D + hoff;
            float max_sc = -1e30f;
            for (int j = 0; j < nb; ++j) {
              const float* kj = qkv.data() + (base_r + j) * 3 * D + D + hoff;
              float dot = 0.0f;
              #pragma omp simd reduction(+:dot)
              for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
              const float sc = dot * attn_scale;
              scores[j] = sc;
              if (sc > max_sc) max_sc = sc;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < nb; ++j) {
              scores[j] = std::exp(scores[j] - max_sc);
              sum_e += scores[j];
            }
            const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float* oi = attn_out.data() + (base_r + i) * D + hoff;
            for (int j = 0; j < nb; ++j) {
              const float wj = scores[j] * inv_e;
              const float* vj = qkv.data() + (base_r + j) * 3 * D + 2 * D + hoff;
              #pragma omp simd
              for (int d = 0; d < HD; ++d) oi[d] += wj * vj[d];
            }
          }
        }
        base_r += nb;
      }

      AlphaStarNetCPP::linear_rows(attn_out.data(), n_tot, D, out_w, out_b, D, tmp.data());
      #pragma omp simd
      for (int i = 0; i < n_tot * D; ++i) h[i] += tmp[i];

      // 2. Pre-RMSNorm + SwiGLU FFN
      rms_norm(h.data(), tmp.data(), n_tot, D, n2_w);
      AlphaStarNetCPP::linear_rows(tmp.data(), n_tot, D, wg_w, nullptr, FF, ff_gate.data());
      AlphaStarNetCPP::linear_rows(tmp.data(), n_tot, D, wu_w, nullptr, FF, ff_up.data());
      for (int i = 0; i < n_tot * FF; ++i) ff_gate[i] = silu(ff_gate[i]) * ff_up[i];
      AlphaStarNetCPP::linear_rows(ff_gate.data(), n_tot, FF, wd_w, nullptr, D, tmp.data());
      #pragma omp simd
      for (int i = 0; i < n_tot * D; ++i) h[i] += tmp[i];
    }

    // Final out_norm
    rms_norm(h.data(), tmp.data(), n_tot, D, w + off_out_norm_w);

    // Pooled mean over active rows + HL-Gauss value head
    alignas(32) float pooled[2 * MAX_D];
    std::memset(pooled, 0, sizeof(float) * n_batch * D);
    int base_r = 0;
    for (int b = 0; b < n_batch; ++b) {
      const int nb = n_act[b];
      const float inv_nb = 1.0f / static_cast<float>(nb);
      float* pb = pooled + b * D;
      for (int i = 0; i < nb; ++i) {
        const float* sr = tmp.data() + (base_r + i) * D;
        #pragma omp simd
        for (int d = 0; d < D; ++d) pb[d] += sr[d];
      }
      #pragma omp simd
      for (int d = 0; d < D; ++d) pb[d] *= inv_nb;
      base_r += nb;
    }

    alignas(32) float v1[2 * MAX_D];
    alignas(32) float vlogits[2 * MAX_VBINS];
    AlphaStarNetCPP::linear_rows(pooled, n_batch, D, w + off_val0_w, w + off_val0_b, D, v1);
    for (int i = 0; i < n_batch * D; ++i) v1[i] = silu(v1[i]);
    AlphaStarNetCPP::linear_rows(v1, n_batch, D, w + off_val2_w, w + off_val2_b, value_bins, vlogits);

    auto finish_one = [&](int b, const float* ob, Output& out, int r_start, int nb) {
      out.move_bins = MOVE_BINS;
      out.use_coord = true;
      out.value = hl_gauss_value(vlogits + b * value_bins);
      std::memcpy(out.pooled, pooled + b * D, sizeof(float) * D);
      for (int k = 0; k < 3; ++k) {
        out.own_alive[k] = ob[k * IN_DIM] > 0.5f;
        out.enemy_alive[k] = ob[(3 + k) * IN_DIM] > 0.5f;
      }
      if (!compute_policy) return;
      std::memset(out.own_h, 0, sizeof(float) * 3 * D);
      for (int i = 0; i < nb; ++i) {
        const int s = row_s[r_start + i];
        if (s < 3) {
          std::memcpy(out.own_h + s * D, tmp.data() + (r_start + i) * D, sizeof(float) * D);
        }
      }
      fill_greedy_heads(out);
    };

    finish_one(0, obs_a, out_a, 0, n_act[0]);
    if (out_b) finish_one(1, obs_b, *out_b, n_act[0], n_act[1]);
  }

  void forward_obs(const float* obs, Output& out, bool compute_policy = true) const {
    forward_obs_batch(obs, out, nullptr, nullptr, compute_policy);
  }

  void forward_obs_pair(const float* obs_a, Output& out_a,
                        const float* obs_b, Output& out_b,
                        bool compute_policy = true) const {
    forward_obs_batch(obs_a, out_a, obs_b, &out_b, compute_policy);
  }

  void forward_state(const State& st, int team, Output& out, bool compute_policy = true) const {
    alignas(32) float obs[S * IN_DIM];
    encode_obs(st, team, obs);
    forward_obs(obs, out, compute_policy);
  }

  void forward_state_pair(const State& st, int team_a, Output& out_a,
                          int team_b, Output& out_b, bool compute_policy = true) const {
    alignas(32) float obs_a[S * IN_DIM];
    alignas(32) float obs_b[S * IN_DIM];
    encode_obs(st, team_a, obs_a);
    encode_obs(st, team_b, obs_b);
    forward_obs_pair(obs_a, out_a, obs_b, out_b, compute_policy);
  }

  // Decode discrete (bin, tgt, wep, aim) x 3 ships into a concrete TeamPlan
  static inline TeamPlan actions_to_plan(const State& st, int team, const int acts[3][4]) {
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

    static constexpr double RINGS_64[4] = {0.20, 0.45, 0.72, 0.96};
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

      const int bin = std::clamp(acts[k][0], 0, MOVE_BINS - 1);
      const int ti  = std::clamp(acts[k][1], 0, 2);
      const int ws  = std::clamp(acts[k][2], 0, 1);
      const int am  = std::clamp(acts[k][3], 0, 8);

      const double rad = RINGS_64[bin / 16];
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

  inline void sample_action_ar(const Output& out, double temp, Rng* rng, int acts_out[3][4]) const {
    const int D = d_model;
    alignas(32) float ctx[MAX_D];
    alignas(32) float hk[MAX_D];
    std::memset(ctx, 0, sizeof(float) * D);
    float ml[MOVE_BINS], tl[3], wl[2], al[9];

    for (int k = 0; k < 3; ++k) {
      const float* base = out.own_h + k * D;
      #pragma omp simd
      for (int d = 0; d < D; ++d) hk[d] = base[d] + ctx[d];
      ship_heads_single(hk, out.enemy_alive, ml, tl, wl, al);
      const bool stoch = (rng != nullptr && temp > 1e-4);
      acts_out[k][0] = stoch ? AlphaStarNetCPP::sample_logits(ml, MOVE_BINS, temp, *rng) : AlphaStarNetCPP::argmax(ml, MOVE_BINS);
      acts_out[k][1] = stoch ? AlphaStarNetCPP::sample_logits(tl, 3, temp, *rng)         : AlphaStarNetCPP::argmax(tl, 3);
      acts_out[k][2] = stoch ? AlphaStarNetCPP::sample_logits(wl, 2, temp, *rng)         : AlphaStarNetCPP::argmax(wl, 2);
      acts_out[k][3] = stoch ? AlphaStarNetCPP::sample_logits(al, 9, temp, *rng)         : AlphaStarNetCPP::argmax(al, 9);
      if (k < 2 && out.own_alive[k]) {
        add_coord_delta(ctx, acts_out[k][0], acts_out[k][1], acts_out[k][2], acts_out[k][3]);
      }
    }
  }

  inline TeamPlan decode_plan_ar(const State& st, int team, const Output& out, double temp, Rng* rng) const {
    int acts[3][4];
    sample_action_ar(out, temp, rng, acts);
    return actions_to_plan(st, team, acts);
  }

  static inline TeamPlan decode_plan(const State& st, int team, const Output& out, double temp, Rng* rng) {
    int acts[3][4];
    for (int k = 0; k < 3; ++k) {
      const bool stoch = (rng != nullptr && temp > 1e-4);
      acts[k][0] = stoch ? AlphaStarNetCPP::sample_logits(out.move_logits + k * MOVE_BINS, MOVE_BINS, temp, *rng)
                         : AlphaStarNetCPP::argmax(out.move_logits + k * MOVE_BINS, MOVE_BINS);
      acts[k][1] = stoch ? AlphaStarNetCPP::sample_logits(out.tgt_logits + k * 3, 3, temp, *rng)
                         : AlphaStarNetCPP::argmax(out.tgt_logits + k * 3, 3);
      acts[k][2] = stoch ? AlphaStarNetCPP::sample_logits(out.wep_logits + k * 2, 2, temp, *rng)
                         : AlphaStarNetCPP::argmax(out.wep_logits + k * 2, 2);
      acts[k][3] = stoch ? AlphaStarNetCPP::sample_logits(out.aim_logits + k * 9, 9, temp, *rng)
                         : AlphaStarNetCPP::argmax(out.aim_logits + k * 9, 9);
    }
    return actions_to_plan(st, team, acts);
  }

  static inline TeamPlan decode_greedy(const State& st, int team, const Output& out) {
    return decode_plan(st, team, out, 0.0, nullptr);
  }

  // Exact Bilinear Q(s, a_my, a_opp) critic:
  //   pooled:      [d_model]
  //   my_actions:  [K * 12] (K plans x 3 ships x 4 ints)
  //   opp_actions: [M * 12] (M plans x 3 ships x 4 ints)
  //   out_q:       [K * M] in [-1, 1]
  void predict_q_matrix(const float* pooled,
                        const int* my_actions, int K,
                        const int* opp_actions, int M,
                        float* out_q) const {
    const int D = d_model;
    const int Q = q_dim;
    const int in_q = 144 + Q;

    alignas(32) float hs[MAX_Q];
    AlphaStarNetCPP::linear_rows(pooled, 1, D, w + off_q_state_w, w + off_q_state_b, Q, hs);

    auto linear_chunked = [](const float* x, int rows, int in_d, const float* wt, const float* b, int out_d, float* out) {
      for (int r = 0; r < rows; r += 16) {
        const int n = std::min(16, rows - r);
        AlphaStarNetCPP::linear_rows(x + r * in_d, n, in_d, wt, b, out_d, out + r * out_d);
      }
    };

    auto build_side = [&](const int* actions, int N,
                          int off0_w, int off0_b, int off2_w, int off2_b,
                          int off_b_w, int off_b_b,
                          std::vector<float>& vec_out, std::vector<float>& bias_out) {
      std::vector<float> inp(static_cast<size_t>(N) * in_q);
      for (int i = 0; i < N; ++i) {
        float* row = inp.data() + i * in_q;
        const int* a = actions + i * 12;
        for (int s = 0; s < 3; ++s) {
          embed_ship_action(a[s * 4 + 0], a[s * 4 + 1], a[s * 4 + 2], a[s * 4 + 3], row + s * 48);
        }
        std::memcpy(row + 144, hs, sizeof(float) * Q);
      }
      std::vector<float> h1(static_cast<size_t>(N) * Q);
      vec_out.resize(static_cast<size_t>(N) * Q);
      bias_out.resize(static_cast<size_t>(N));
      linear_chunked(inp.data(), N, in_q, w + off0_w, w + off0_b, Q, h1.data());
      for (int i = 0; i < N * Q; ++i) h1[i] = silu(h1[i]);
      linear_chunked(h1.data(), N, Q, w + off2_w, w + off2_b, Q, vec_out.data());
      linear_chunked(vec_out.data(), N, Q, w + off_b_w, w + off_b_b, 1, bias_out.data());
    };

    std::vector<float> u, u_bias, v, v_bias;
    build_side(my_actions, K, off_q_my0_w, off_q_my0_b, off_q_my2_w, off_q_my2_b,
               off_q_my_bias_w, off_q_my_bias_b, u, u_bias);
    build_side(opp_actions, M, off_q_opp0_w, off_q_opp0_b, off_q_opp2_w, off_q_opp2_b,
               off_q_opp_bias_w, off_q_opp_bias_b, v, v_bias);

    const float scale = 1.0f / std::sqrt(static_cast<float>(Q));
    for (int i = 0; i < K; ++i) {
      const float* ui = u.data() + i * Q;
      for (int j = 0; j < M; ++j) {
        const float* vj = v.data() + j * Q;
        float dot = 0.0f;
        #pragma omp simd reduction(+:dot)
        for (int q = 0; q < Q; ++q) dot += ui[q] * vj[q];
        const float raw = dot * scale + u_bias[i] - v_bias[j];
        out_q[i * M + j] = std::tanh(raw);
      }
    }
  }
};

} // namespace thor
