#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "alphastar_cpp.hpp"

namespace thor {

// Native C++17 AVX2 inference engine for ThorNet-v7 (Multimodal Autoregressive Entity Transformer):
//   - 12 entity tokens x 24 features (6 ships sorted by HP + 5 asteroids + 1 black hole)
//   - Pre-LN Transformer (d_model=96, n_layers=2, n_heads=4, ff_dim=256, GELU)
//   - Batched dual-perspective forward_state_pair (24 rows in 1 AVX2 2x4 FMA pass)
//   - Multimodal polar move (33 bins), relative target (3 bins), lead grid (9 bins), weapon (2 bins)
//   - Autoregressive 3-ship coordination chain (Ship 0 -> Ship 1 -> Ship 2, coord_dim=64)
//   - Scalar tanh value head (shaping=0, gamma=0.99)
//   - Duck-typed interface compatible with AlphaStarNetCPP & run_super_hybrid_search
struct V7NetCPP {
  static constexpr int S = 12;
  static constexpr int IN_DIM = 24;
  static constexpr int MAX_IN_DIM = 28;
  static constexpr int OBS_FLAT = S * IN_DIM; // 288 (v7-v9)
  static constexpr int MAX_OBS_FLAT = S * MAX_IN_DIM; // 336 (v10)
  static constexpr int MOVE_BINS = 33;
  static constexpr int TGT_BINS = 3;
  static constexpr int LEAD_BINS = 9;
  static constexpr int WEP_BINS = 2;
  static constexpr int PLAN_BINS = 8;
  static constexpr int MAX_D = 256;
  static constexpr int MAX_FF = 1024;
  static constexpr int MAX_C = 128;
  static constexpr int MAX_VBINS = 101;
  static constexpr int EDGE_DIM = 10;
  static constexpr int MAX_EDGE_DIM = 12;
  static constexpr int EDGE_HID = 32;
  static constexpr int MAX_LH = 48; // up to 6 layers x 8 heads

  const float* w = nullptr;
  bool enabled = false;
  bool use_coord = true;
  bool v8_geom = false;
  bool v9_rel = false;
  bool v10_mode = false;
  bool strat_mode = false;

  int in_dim = 24;
  int edge_dim = 10;
  int d_model = 96;
  int n_heads = 4;
  int head_dim = 24;
  int n_layers = 2;
  int ff_dim = 256;
  int coord_dim = 64;
  int value_bins = 1;

  // Flat float32 offsets matching ThorNetV7.export_binary() in gpu_pack/thornet_v7.py
  int off_slot_emb = 0;
  int off_in_proj_w = 0, off_in_proj_b = 0;
  int off_in_norm_w = 0, off_in_norm_b = 0;
  int off_blocks_base = 0;
  int block_stride = 0;
  int off_final_norm_w = 0, off_final_norm_b = 0;
  int off_move_emb = 0, off_tgt_emb = 0, off_lead_emb = 0, off_wep_emb = 0;
  int off_ship_fuse_w = 0, off_ship_fuse_b = 0;
  int off_move_head_w = 0, off_move_head_b = 0;
  int off_tgt_head_w = 0, off_tgt_head_b = 0;
  int off_lead_head_w = 0, off_lead_head_b = 0;
  int off_wep_head_w = 0, off_wep_head_b = 0;
  int off_val_fc1_w = 0, off_val_fc1_b = 0;
  int off_val_fc2_w = 0, off_val_fc2_b = 0;
  int off_edge_fc1_w = 0, off_edge_fc1_b = 0;
  int off_edge_fc2_w = 0, off_edge_fc2_b = 0;
  int off_plan_head_w = 0, off_plan_head_b = 0;
  int off_plan_emb = 0;
  int off_gru_w_ih = 0, off_gru_b_ih = 0;
  int off_gru_w_hh = 0, off_gru_b_hh = 0;
  int off_strat_proj_w = 0, off_strat_proj_b = 0;
  int expected_len = 0;

  struct Output {
    float move_logits[3 * MOVE_BINS];
    float tgt_logits[3 * TGT_BINS];
    float lead_logits[3 * LEAD_BINS];
    float wep_logits[3 * WEP_BINS];
    float own_h[3 * MAX_D];
    float pooled[MAX_D];
    float h_next[MAX_D];
    bool own_alive[3] = {false, false, false};
    bool enemy_alive[3] = {false, false, false};
    float value = 0.0f;
    bool use_coord = true;
  };

  static inline float fast_gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
  }

  static inline V7NetCPP from_weights(const float* ptr, size_t len,
                                      int d_model = 96, int n_heads = 4, int n_layers = 2,
                                      int ff_dim = 256, int coord_dim = 64,
                                      int value_bins = 1, bool v8_geom = false, bool v9_rel = false,
                                      bool v10_mode = false, bool strat_mode = false) {
    V7NetCPP net{};
    if (!ptr || d_model <= 0 || d_model > MAX_D || n_heads <= 0 || d_model % n_heads != 0 ||
        n_layers <= 0 || ff_dim <= 0 || ff_dim > MAX_FF || coord_dim <= 0 || coord_dim > MAX_C ||
        value_bins <= 0 || value_bins > MAX_VBINS || n_layers * n_heads > MAX_LH) {
      return net;
    }
    net.w = ptr;
    net.d_model = d_model;
    net.n_heads = n_heads;
    net.head_dim = d_model / n_heads;
    net.n_layers = n_layers;
    net.ff_dim = ff_dim;
    net.coord_dim = coord_dim;
    net.value_bins = value_bins;
    net.strat_mode = strat_mode;
    net.v10_mode = v10_mode || strat_mode;
    net.v9_rel = v9_rel || net.v10_mode;
    net.v8_geom = v8_geom || net.v9_rel;
    net.in_dim = net.v10_mode ? MAX_IN_DIM : IN_DIM;
    net.edge_dim = net.v10_mode ? MAX_EDGE_DIM : EDGE_DIM;

    const int D = d_model;
    const int FF = ff_dim;
    const int C = coord_dim;
    int off = 0;

    net.off_slot_emb = off; off += S * D;
    net.off_in_proj_w = off; off += D * net.in_dim;
    net.off_in_proj_b = off; off += D;
    net.off_in_norm_w = off; off += D;
    net.off_in_norm_b = off; off += D;

    net.off_blocks_base = off;
    net.block_stride =
        D +          // norm1.weight
        D +          // norm1.bias
        3 * D * D +  // qkv.weight
        3 * D +      // qkv.bias
        D * D +      // proj.weight
        D +          // proj.bias
        D +          // norm2.weight
        D +          // norm2.bias
        FF * D +     // fc1.weight
        FF +         // fc1.bias
        D * FF +     // fc2.weight
        D;           // fc2.bias
    off += n_layers * net.block_stride;

    net.off_final_norm_w = off; off += D;
    net.off_final_norm_b = off; off += D;

    net.off_move_emb = off; off += MOVE_BINS * C;
    net.off_tgt_emb = off; off += TGT_BINS * C;
    net.off_lead_emb = off; off += LEAD_BINS * C;
    net.off_wep_emb = off; off += WEP_BINS * C;

    net.off_ship_fuse_w = off; off += D * (2 * D + C);
    net.off_ship_fuse_b = off; off += D;

    net.off_move_head_w = off; off += MOVE_BINS * D;
    net.off_move_head_b = off; off += MOVE_BINS;
    net.off_tgt_head_w = off; off += TGT_BINS * D;
    net.off_tgt_head_b = off; off += TGT_BINS;
    net.off_lead_head_w = off; off += LEAD_BINS * D;
    net.off_lead_head_b = off; off += LEAD_BINS;
    net.off_wep_head_w = off; off += WEP_BINS * D;
    net.off_wep_head_b = off; off += WEP_BINS;

    net.off_val_fc1_w = off; off += D * D;
    net.off_val_fc1_b = off; off += D;
    net.off_val_fc2_w = off; off += value_bins * D;
    net.off_val_fc2_b = off; off += value_bins;

    if (net.v9_rel) {
      const int LH = n_layers * n_heads;
      net.off_edge_fc1_w = off; off += EDGE_HID * net.edge_dim;
      net.off_edge_fc1_b = off; off += EDGE_HID;
      net.off_edge_fc2_w = off; off += LH * EDGE_HID;
      net.off_edge_fc2_b = off; off += LH;
      if (net.v10_mode) {
        net.off_plan_head_w = off; off += PLAN_BINS * D;
        net.off_plan_head_b = off; off += PLAN_BINS;
        net.off_plan_emb = off; off += PLAN_BINS * C;
      }
      if (net.strat_mode) {
        net.off_gru_w_ih = off; off += 3 * D * D;
        net.off_gru_b_ih = off; off += 3 * D;
        net.off_gru_w_hh = off; off += 3 * D * D;
        net.off_gru_b_hh = off; off += 3 * D;
        net.off_strat_proj_w = off; off += D * D;
        net.off_strat_proj_b = off; off += D;
      }
    }

    net.expected_len = off;
    net.enabled = (static_cast<int>(len) == net.expected_len);
    return net;
  }

  // Exact CPU port of write_obs_v7_12x24_dev / write_obs_v10_12x28_dev in gpu_pack/thorvarium_cuda.cu
  // Fast path: skips asteroid/BH raycasts when absent (C0) and avoids redundant work.
  static inline void encode_obs_v7(const State& st, int team, float* __restrict__ out, bool v8_geom = false, bool v10_mode = false) {
    static constexpr double COS12[12] = {
      1.0, 0.86602540, 0.5, 0.0, -0.5, -0.86602540,
      -1.0, -0.86602540, -0.5, 0.0, 0.5, 0.86602540
    };
    static constexpr double SIN12[12] = {
      0.0, 0.5, 0.86602540, 1.0, 0.86602540, 0.5,
      0.0, -0.5, -0.86602540, -1.0, -0.86602540, -0.5
    };

    const int in_d = v10_mode ? MAX_IN_DIM : IN_DIM;
    std::memset(out, 0, sizeof(float) * S * in_d);
    const float flip = (team == 2) ? -1.0f : 1.0f;
    const float side_val = (team == 1) ? 1.0f : -1.0f;
    const float ship3_alive_val = st.ships[3].alive ? 1.0f : 0.0f;
    const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
    const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
    const double inv_hw = 1.0 / (ARENA_WIDTH * 0.5);
    const double inv_hh = 1.0 / (ARENA_HEIGHT * 0.5);
    const float rnd_n = std::min(1.0f, static_cast<float>(st.round) * (1.0f / 30.0f));
    const float is_c1 = (st.cenario == 1) ? 1.0f : 0.0f;
    const float is_c2 = (st.cenario == 2) ? 1.0f : 0.0f;
    const int ast_start = v10_mode ? 1 : 0; // v10 fixes ast0 phantom cover/collision bug
    const bool has_ast = (st.n_asteroids > ast_start);
    const bool has_bh = st.has_bh;

    int own_idx[3], opp_idx[3];
    int no = 0, ne = 0;
    for (int i = 1; i <= 6; ++i) {
      if (st.ships[i].team == team) own_idx[no++] = i;
      else opp_idx[ne++] = i;
    }
    auto key_hp = [&](int id) -> double { return st.ships[id].alive ? st.ships[id].hp : -1.0; };
    auto sort3 = [&](int a[3]) {
      if (key_hp(a[0]) < key_hp(a[1])) std::swap(a[0], a[1]);
      if (key_hp(a[1]) < key_hp(a[2])) std::swap(a[1], a[2]);
      if (key_hp(a[0]) < key_hp(a[1])) std::swap(a[0], a[1]);
    };
    sort3(own_idx);
    sort3(opp_idx);

    const double min_x_pad = ARENA_MIN_X + 15.0;
    const double max_x_pad = ARENA_MAX_X - 15.0;
    const double min_y_pad = ARENA_MIN_Y + 15.0;
    const double max_y_pad = ARENA_MAX_Y - 15.0;

    auto write_ship_tok = [&](int tok_i, const Ship& s, bool is_enemy, const int opp_list[3]) {
      float* t = out + tok_i * in_d;
      t[21] = rnd_n;
      t[22] = is_c1;
      t[23] = is_c2;
      if (v10_mode) {
        t[24] = side_val;
        t[26] = ship3_alive_val;
      }
      if (!s.alive) return;
      const double sx = (is_enemy && s.cloaked) ? s.prev_x : s.x;
      const double sy = (is_enemy && s.cloaked) ? s.prev_y : s.y;
      const double sp = std::max(60.0, s.speed);
      const double inv_sp = 1.0 / sp;

      t[0] = 1.0f;
      t[1] = is_enemy ? 0.0f : 1.0f;
      t[2] = static_cast<float>(std::max(0.0, s.hp) / std::max(1.0, s.max_hp));
      t[3] = static_cast<float>(s.max_hp * (1.0 / 1200.0));
      t[4] = static_cast<float>(s.speed * (1.0 / 360.0));
      t[5] = static_cast<float>((sx - cx) * inv_hw) * flip;
      t[6] = static_cast<float>((sy - cy) * inv_hh) * flip;
      if (!is_enemy || !s.cloaked) {
        t[7] = static_cast<float>(std::clamp(s.prev_dx * inv_sp, -1.0, 1.0)) * flip;
        t[8] = static_cast<float>(std::clamp(s.prev_dy * inv_sp, -1.0, 1.0)) * flip;
      }

      int free_rays = 0;
      const double sp_half = 0.5 * sp;
      if (!has_ast && !has_bh) {
        // Fast C0 path: if ship is well inside arena, all 24 rays are free!
        if (sx - sp >= min_x_pad && sx + sp <= max_x_pad &&
            sy - sp >= min_y_pad && sy + sp <= max_y_pad) {
          free_rays = 24;
        } else {
          for (int k = 0; k < 12; ++k) {
            const double ca = COS12[k], sa = SIN12[k];
            const double tx0 = sx + ca * sp_half, ty0 = sy + sa * sp_half;
            if (tx0 >= min_x_pad && tx0 <= max_x_pad && ty0 >= min_y_pad && ty0 <= max_y_pad) free_rays++;
            const double tx1 = sx + ca * sp, ty1 = sy + sa * sp;
            if (tx1 >= min_x_pad && tx1 <= max_x_pad && ty1 >= min_y_pad && ty1 <= max_y_pad) free_rays++;
          }
        }
      } else {
        for (int k = 0; k < 12; ++k) {
          const double ca = COS12[k], sa = SIN12[k];
          for (int d_i = 0; d_i < 2; ++d_i) {
            const double dist = (d_i == 0) ? sp_half : sp;
            const double tx = sx + ca * dist;
            const double ty = sy + sa * dist;
            bool ok = (tx >= min_x_pad && tx <= max_x_pad && ty >= min_y_pad && ty <= max_y_pad);
            if (ok && has_ast) {
              for (int a = ast_start; a < st.n_asteroids; ++a) {
                if (segment_hits_aabb_pad(sx, sy, tx, ty, st.asteroids[a].aabb, 18.0)) { ok = false; break; }
              }
            }
            if (ok && has_bh) {
              if (segment_hits_aabb_pad(sx, sy, tx, ty, st.bh_aabb, 24.0)) ok = false;
            }
            if (ok) free_rays++;
          }
        }
      }
      t[9] = static_cast<float>(free_rays) * (1.0f / 24.0f);

      if (has_ast) {
        int blk = 0, cnt = 0;
        for (int j = 0; j < 3; ++j) {
          const Ship& o = st.ships[opp_list[j]];
          if (!o.alive) continue;
          cnt++;
          const double ox = (!is_enemy && o.cloaked) ? o.prev_x : o.x;
          const double oy = (!is_enemy && o.cloaked) ? o.prev_y : o.y;
          for (int a = ast_start; a < st.n_asteroids; ++a) {
            if (segment_hits_aabb_pad(sx, sy, ox, oy, st.asteroids[a].aabb, 6.0)) { blk++; break; }
          }
        }
        t[10] = cnt > 0 ? (static_cast<float>(blk) / static_cast<float>(cnt)) : 0.0f;
      }

      t[11] = s.disabled ? 1.0f : 0.0f;
      t[12] = is_enemy ? (s.cloaked ? 1.0f : 0.0f) : (s.can_cloak ? 1.0f : 0.0f);
      if (s.arma1 >= 1 && s.arma1 <= 8) t[12 + s.arma1] = 1.0f;
      if (s.arma2 >= 1 && s.arma2 <= 8) t[12 + s.arma2] = 1.0f;
      if (v10_mode) {
        t[25] = (s.id == 3) ? 1.0f : 0.0f;
        const double ed = std::min({sx - ARENA_MIN_X, ARENA_MAX_X - sx, sy - ARENA_MIN_Y, ARENA_MAX_Y - sy});
        t[27] = static_cast<float>(std::clamp(ed / 100.0, 0.0, 1.0));
      }
    };

    for (int i = 0; i < 3; ++i) {
      write_ship_tok(i,     st.ships[own_idx[i]], false, opp_idx);
      write_ship_tok(3 + i, st.ships[opp_idx[i]], true,  own_idx);
    }
    const int n_ast = std::min(5, st.n_asteroids);
    for (int a = 0; a < n_ast; ++a) {
      float* t = out + (6 + a) * in_d;
      const double ax = 0.5 * (st.asteroids[a].aabb.xmin + st.asteroids[a].aabb.xmax);
      const double ay = 0.5 * (st.asteroids[a].aabb.ymin + st.asteroids[a].aabb.ymax);
      t[0] = 1.0f;
      if (v8_geom) {
        t[2] = 1.0f;
        t[3] = static_cast<float>(0.5 * (st.asteroids[a].aabb.xmax - st.asteroids[a].aabb.xmin) * inv_hw);
        t[4] = static_cast<float>(0.5 * (st.asteroids[a].aabb.ymax - st.asteroids[a].aabb.ymin) * inv_hh);
      }
      t[5] = static_cast<float>((ax - cx) * inv_hw) * flip;
      t[6] = static_cast<float>((ay - cy) * inv_hh) * flip;
      t[22] = 1.0f;
    }
    if (has_bh) {
      float* t = out + 11 * in_d;
      const double bx = 0.5 * (st.bh_aabb.xmin + st.bh_aabb.xmax);
      const double by = 0.5 * (st.bh_aabb.ymin + st.bh_aabb.ymax);
      t[0] = 1.0f;
      if (v8_geom) {
        t[2] = 1.0f;
        t[3] = static_cast<float>(0.5 * (st.bh_aabb.xmax - st.bh_aabb.xmin) * inv_hw);
        t[4] = static_cast<float>(0.5 * (st.bh_aabb.ymax - st.bh_aabb.ymin) * inv_hh);
      }
      t[5] = static_cast<float>((bx - cx) * inv_hw) * flip;
      t[6] = static_cast<float>((by - cy) * inv_hh) * flip;
      t[23] = 1.0f;
    }
  }

  // Exact CPU port of compute_edge_features(obs, v10_physics) in gpu_pack/thornet.py
  static inline void compute_edge_features(const float* __restrict__ obs, float* __restrict__ edge_out, int in_d = IN_DIM, bool v10_mode = false) {
    static constexpr float HW = 310.0f;
    static constexpr float HH = 235.0f;
    static constexpr float INV_W = 1.0f / 620.0f;
    static constexpr float INV_H = 1.0f / 470.0f;
    static constexpr float INV_DIAG = 1.0f / 778.0f;
    static constexpr float GREN_R = 70.0f;
    static constexpr float EMP_R = 110.0f;
    const int e_dim = v10_mode ? MAX_EDGE_DIM : EDGE_DIM;

    float act[S], xpx[S], ypx[S];
    for (int i = 0; i < S; ++i) {
      act[i] = (obs[i * in_d] > 0.5f) ? 1.0f : 0.0f;
      xpx[i] = obs[i * in_d + 5] * HW;
      ypx[i] = obs[i * in_d + 6] * HH;
    }

    bool any_colliding_ast = false;
    float axmin[4], axmax[4], aymin[4], aymax[4];
    bool aact[4];
    for (int a = 0; a < 4; ++a) {
      const int tok = 7 + a; // skip token 6 (asteroids[0] does not collide)
      aact[a] = (act[tok] > 0.5f);
      if (aact[a]) {
        any_colliding_ast = true;
        const float hw = obs[tok * in_d + 3] * HW + 6.0f;
        const float hh = obs[tok * in_d + 4] * HH + 6.0f;
        axmin[a] = xpx[tok] - hw; axmax[a] = xpx[tok] + hw;
        aymin[a] = ypx[tok] - hh; aymax[a] = ypx[tok] + hh;
      }
    }

    // Precompute enemy centroid & allied unit vectors for v10 pincer angle channel
    float ux3[3] = {0, 0, 0}, uy3[3] = {0, 0, 0};
    int t_mod[6] = {3, 3, 3, 3, 3, 3};
    if (v10_mode) {
      float ecx = 0.0f, ecy = 0.0f, eden = 0.0f;
      for (int k = 3; k < 6; ++k) {
        if (act[k] > 0.5f) { ecx += xpx[k]; ecy += ypx[k]; eden += 1.0f; }
      }
      if (eden < 1.0f) eden = 1.0f;
      ecx /= eden; ecy /= eden;
      for (int k = 0; k < 3; ++k) {
        const float vx = xpx[k] - ecx, vy = ypx[k] - ecy;
        const float vn = std::sqrt(vx * vx + vy * vy + 1e-8f);
        ux3[k] = vx / vn; uy3[k] = vy / vn;
      }
      for (int k = 0; k < 6; ++k) {
        const float mhp = obs[k * in_d + 3] * 1200.0f;
        t_mod[k] = (mhp <= 450.0f) ? 1 : ((mhp <= 650.0f) ? 2 : ((mhp <= 850.0f) ? 3 : ((mhp <= 1050.0f) ? 4 : 5)));
      }
    }

    for (int i = 0; i < S; ++i) {
      for (int j = 0; j < S; ++j) {
        float* e = edge_out + (i * S + j) * e_dim;
        const float ba = act[i] * act[j];
        if (ba < 0.5f) {
          std::memset(e, 0, sizeof(float) * e_dim);
          continue;
        }
        const float dx = xpx[j] - xpx[i];
        const float dy = ypx[j] - ypx[i];
        const float dist = std::sqrt(dx * dx + dy * dy + 1e-8f);
        const float inv_d = (dist > 1e-3f) ? (1.0f / dist) : 0.0f;

        float los = 0.0f;
        if (any_colliding_ast && i < 6 && j < 6) {
          for (int a = 0; a < 4; ++a) {
            if (!aact[a]) continue;
            float tx_lo, tx_hi;
            if (std::fabs(dx) < 1e-6f) {
              const bool inside = (xpx[i] >= axmin[a] && xpx[i] <= axmax[a]);
              tx_lo = inside ? 0.0f : 2.0f;
              tx_hi = inside ? 1.0f : -1.0f;
            } else {
              const float t1 = (axmin[a] - xpx[i]) / dx;
              const float t2 = (axmax[a] - xpx[i]) / dx;
              tx_lo = std::min(t1, t2);
              tx_hi = std::max(t1, t2);
            }
            float ty_lo, ty_hi;
            if (std::fabs(dy) < 1e-6f) {
              const bool inside = (ypx[i] >= aymin[a] && ypx[i] <= aymax[a]);
              ty_lo = inside ? 0.0f : 2.0f;
              ty_hi = inside ? 1.0f : -1.0f;
            } else {
              const float t1 = (aymin[a] - ypx[i]) / dy;
              const float t2 = (aymax[a] - ypx[i]) / dy;
              ty_lo = std::min(t1, t2);
              ty_hi = std::max(t1, t2);
            }
            const float tmin = std::max(0.0f, std::max(tx_lo, ty_lo));
            const float tmax = std::min(1.0f, std::min(tx_hi, ty_hi));
            if (tmax >= tmin) { los = 1.0f; break; }
          }
        }

        float rel = 0.0f;
        if (i < 6 && j < 6) rel = ((i < 3) == (j < 3)) ? 1.0f : -1.0f;

        e[0] = dx * INV_W;
        e[1] = dy * INV_H;
        e[2] = dist * INV_DIAG;
        e[3] = dx * inv_d;
        e[4] = dy * inv_d;
        e[5] = los;
        e[6] = (dist <= GREN_R) ? 1.0f : 0.0f;
        e[7] = (dist <= EMP_R) ? 1.0f : 0.0f;
        e[8] = rel;
        e[9] = 1.0f;

        if (v10_mode) {
          float nd = 0.0f;
          if (i < 6 && j < 6 && rel < -0.5f && obs[i * in_d + 11] < 0.5f) {
            const float u = std::clamp((dist - 40.0f) / 40.0f, 0.0f, 11.999f);
            const int k0 = static_cast<int>(u);
            const float fr = u - static_cast<float>(k0);
            const int tm = t_mod[j];
            static constexpr int WIDS[4] = {1, 2, 3, 8};
            for (int q = 0; q < 4; ++q) {
              const int wid = WIDS[q];
              if (obs[i * in_d + 12 + wid] <= 0.5f) continue;
              if ((wid == 2 || wid == 3) && los > 0.5f) continue;
              const float val = (1.0f - fr) * EXPO_T[wid][tm][k0] + fr * EXPO_T[wid][tm][k0 + 1];
              if (val > nd) nd = val;
            }
          }
          e[10] = nd * (1.0f / 300.0f);

          float pinc = 0.0f;
          if (i < 3 && j < 3 && i != j) {
            const float cosp = std::clamp(ux3[i] * ux3[j] + uy3[i] * uy3[j], -1.0f, 1.0f);
            const float ang = std::acos(cosp);
            const float ang_eff = std::min(ang, 3.14159265358979323846f - ang);
            pinc = std::clamp(ang_eff / (60.0f * 3.14159265358979323846f / 180.0f), 0.0f, 1.0f);
          }
          e[11] = pinc;
        }
      }
    }
  }

  inline void compute_edge_bias(const float* __restrict__ obs, float* __restrict__ bias_out) const {
    float edges[S * S * MAX_EDGE_DIM];
    float hid[S * S * EDGE_HID];
    compute_edge_features(obs, edges, in_dim, v10_mode);
    const int LH = n_layers * n_heads;
    for (int r = 0; r < S * S; r += S) {
      AlphaStarNetCPP::linear_rows(edges + r * edge_dim, S, edge_dim, w + off_edge_fc1_w, w + off_edge_fc1_b, EDGE_HID, hid + r * EDGE_HID);
    }
    for (int i = 0; i < S * S * EDGE_HID; ++i) hid[i] = fast_gelu(hid[i]);
    for (int r = 0; r < S * S; r += S) {
      AlphaStarNetCPP::linear_rows(hid + r * EDGE_HID, S, EDGE_HID, w + off_edge_fc2_w, w + off_edge_fc2_b, LH, bias_out + r * LH);
    }
    if (v10_mode) {
      // Key-padding mask: -1e4 bias on inactive key tokens (matches PyTorch encode())
      bool any_act = false;
      bool key_inact[S];
      for (int j = 0; j < S; ++j) {
        key_inact[j] = (obs[j * in_dim] <= 0.5f);
        if (!key_inact[j]) any_act = true;
      }
      if (any_act) {
        for (int i = 0; i < S; ++i) {
          for (int j = 0; j < S; ++j) {
            if (!key_inact[j]) continue;
            float* bp = bias_out + (i * S + j) * LH;
            for (int k = 0; k < LH; ++k) bp[k] -= 1e4f;
          }
        }
      }
    }
  }

  // Batched dual-perspective encode: computes geometry once (when no cloaked ships) or twice,
  // and runs both 12-token boards through the Transformer together in 1 AVX2 2x4 FMA pass!
  __attribute__((optimize("fast-math", "unroll-loops")))
  static inline void run_mhsa_single(const float* __restrict__ qkv, float* __restrict__ attn_out,
                                     int D, int H, int HD, float scale,
                                     const float* __restrict__ edge_bias = nullptr, int layer_idx = 0, int LH = 0) {
    std::memset(attn_out, 0, sizeof(float) * S * D);
    for (int h = 0; h < H; ++h) {
      const int h_off = h * HD;
      const int lh_off = layer_idx * H + h;
      for (int i = 0; i < S; ++i) {
        const float* __restrict__ qi = qkv + i * 3 * D + h_off;
        float scores[S];
        float max_s = -1e30f;
        for (int j = 0; j < S; ++j) {
          const float* __restrict__ kj = qkv + j * 3 * D + D + h_off;
          float dot = 0.0f;
          #pragma omp simd reduction(+:dot)
          for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
          float sc = dot * scale;
          if (edge_bias) sc += edge_bias[(i * S + j) * LH + lh_off];
          scores[j] = sc;
          if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int j = 0; j < S; ++j) {
          scores[j] = std::exp(scores[j] - max_s);
          sum_e += scores[j];
        }
        const float inv_s = 1.0f / sum_e;
        float* __restrict__ oi = attn_out + i * D + h_off;
        for (int j = 0; j < S; ++j) {
          const float p = scores[j] * inv_s;
          const float* __restrict__ vj = qkv + j * 3 * D + 2 * D + h_off;
          #pragma omp simd
          for (int d = 0; d < HD; ++d) oi[d] += p * vj[d];
        }
      }
    }
  }

  inline void compute_ship_logits(const float* ship_tok, const float* pooled, const float* ctx,
                                  const bool opp_alive[3],
                                  float* out_mv, float* out_tg, float* out_ld, float* out_wp) const {
    const int D = d_model;
    const int C = coord_dim;
    float cat_buf[2 * MAX_D + MAX_C];
    std::memcpy(cat_buf, ship_tok, sizeof(float) * D);
    std::memcpy(cat_buf + D, pooled, sizeof(float) * D);
    std::memcpy(cat_buf + 2 * D, ctx, sizeof(float) * C);

    float h[MAX_D];
    AlphaStarNetCPP::linear_rows(cat_buf, 1, 2 * D + C, w + off_ship_fuse_w, w + off_ship_fuse_b, D, h);
    for (int j = 0; j < D; ++j) h[j] = fast_gelu(h[j]);

    AlphaStarNetCPP::linear_rows(h, 1, D, w + off_move_head_w, w + off_move_head_b, MOVE_BINS, out_mv);
    AlphaStarNetCPP::linear_rows(h, 1, D, w + off_tgt_head_w, w + off_tgt_head_b, TGT_BINS, out_tg);
    AlphaStarNetCPP::linear_rows(h, 1, D, w + off_lead_head_w, w + off_lead_head_b, LEAD_BINS, out_ld);
    AlphaStarNetCPP::linear_rows(h, 1, D, w + off_wep_head_w, w + off_wep_head_b, WEP_BINS, out_wp);

    bool any_opp = opp_alive[0] || opp_alive[1] || opp_alive[2];
    if (any_opp) {
      for (int j = 0; j < 3; ++j) {
        if (!opp_alive[j]) out_tg[j] = -1e4f;
      }
    }
  }

  inline void finish_output_from_tokens(const float* obs, const float* final_toks, Output& out, bool need_policy,
                                        const float* h_prev = nullptr) const {
    const int D = d_model;
    for (int k = 0; k < 3; ++k) {
      out.own_alive[k] = obs[k * in_dim] > 0.5f;
      out.enemy_alive[k] = obs[(3 + k) * in_dim] > 0.5f;
    }

    float pooled[MAX_D];
    if (v9_rel) {
      int active_cnt = 0;
      for (int t = 0; t < S; ++t) if (obs[t * in_dim] > 0.5f) active_cnt++;
      const float inv_c = 1.0f / static_cast<float>(std::max(1, active_cnt));
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (int t = 0; t < S; ++t) {
          if (obs[t * in_dim] > 0.5f) acc += final_toks[t * D + d];
        }
        pooled[d] = acc * inv_c;
      }
    } else {
      const float inv_s = 1.0f / static_cast<float>(S);
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (int t = 0; t < S; ++t) acc += final_toks[t * D + d];
        pooled[d] = acc * inv_s;
      }
    }
    if (strat_mode) {
      float h_in[MAX_D];
      if (h_prev) std::memcpy(h_in, h_prev, sizeof(float) * D);
      else std::memset(h_in, 0, sizeof(float) * D);
      float gi[3 * MAX_D], gh[3 * MAX_D], sp[MAX_D];
      AlphaStarNetCPP::linear_rows(pooled, 1, D, w + off_gru_w_ih, w + off_gru_b_ih, 3 * D, gi);
      AlphaStarNetCPP::linear_rows(h_in, 1, D, w + off_gru_w_hh, w + off_gru_b_hh, 3 * D, gh);
      for (int d = 0; d < D; ++d) {
        const float r = 1.0f / (1.0f + std::exp(-(gi[d] + gh[d])));
        const float z = 1.0f / (1.0f + std::exp(-(gi[D + d] + gh[D + d])));
        const float n = std::tanh(gi[2 * D + d] + r * gh[2 * D + d]);
        out.h_next[d] = (1.0f - z) * n + z * h_in[d];
      }
      AlphaStarNetCPP::linear_rows(out.h_next, 1, D, w + off_strat_proj_w, w + off_strat_proj_b, D, sp);
      for (int d = 0; d < D; ++d) pooled[d] += sp[d];
    }
    std::memcpy(out.pooled, pooled, sizeof(float) * D);
    std::memcpy(out.own_h, final_toks, sizeof(float) * 3 * D);

    float vh[MAX_D];
    AlphaStarNetCPP::linear_rows(pooled, 1, D, w + off_val_fc1_w, w + off_val_fc1_b, D, vh);
    for (int d = 0; d < D; ++d) vh[d] = fast_gelu(vh[d]);
    if (value_bins == 1) {
      float v_raw = 0.0f;
      AlphaStarNetCPP::linear_rows(vh, 1, D, w + off_val_fc2_w, w + off_val_fc2_b, 1, &v_raw);
      out.value = std::tanh(v_raw);
    } else {
      float v_log[MAX_VBINS];
      AlphaStarNetCPP::linear_rows(vh, 1, D, w + off_val_fc2_w, w + off_val_fc2_b, value_bins, v_log);
      float mx = v_log[0];
      for (int b = 1; b < value_bins; ++b) if (v_log[b] > mx) mx = v_log[b];
      float sum_e = 0.0f, exp_v = 0.0f;
      if (v10_mode) {
        const float step = 2.0f / static_cast<float>(value_bins);
        for (int b = 0; b < value_bins; ++b) {
          const float e = std::exp(v_log[b] - mx);
          sum_e += e;
          exp_v += e * (-1.0f + (static_cast<float>(b) + 0.5f) * step);
        }
      } else {
        const float step = 2.0f / static_cast<float>(value_bins - 1);
        for (int b = 0; b < value_bins; ++b) {
          const float e = std::exp(v_log[b] - mx);
          sum_e += e;
          exp_v += e * (-1.0f + step * static_cast<float>(b));
        }
      }
      out.value = exp_v / sum_e;
    }
    out.use_coord = true;

    if (need_policy) {
      float ctx[MAX_C];
      if (v10_mode) {
        float pl[PLAN_BINS];
        AlphaStarNetCPP::linear_rows(out.pooled, 1, D, w + off_plan_head_w, w + off_plan_head_b, PLAN_BINS, pl);
        const int pid = AlphaStarNetCPP::argmax(pl, PLAN_BINS);
        std::memcpy(ctx, w + off_plan_emb + pid * coord_dim, sizeof(float) * coord_dim);
      } else {
        std::memset(ctx, 0, sizeof(float) * coord_dim);
      }
      for (int s = 0; s < 3; ++s) {
        float* lm = out.move_logits + s * MOVE_BINS;
        float* lt = out.tgt_logits + s * TGT_BINS;
        float* ll = out.lead_logits + s * LEAD_BINS;
        float* lw = out.wep_logits + s * WEP_BINS;
        compute_ship_logits(out.own_h + s * D, out.pooled, ctx, out.enemy_alive, lm, lt, ll, lw);
        if (s < 2 && out.own_alive[s]) {
          const int im = AlphaStarNetCPP::argmax(lm, MOVE_BINS);
          const int it = AlphaStarNetCPP::argmax(lt, TGT_BINS);
          const int il = AlphaStarNetCPP::argmax(ll, LEAD_BINS);
          const int iw = AlphaStarNetCPP::argmax(lw, WEP_BINS);
          const float* em = w + off_move_emb + im * coord_dim;
          const float* et = w + off_tgt_emb + it * coord_dim;
          const float* el = w + off_lead_emb + il * coord_dim;
          const float* ew = w + off_wep_emb + iw * coord_dim;
          #pragma omp simd
          for (int c = 0; c < coord_dim; ++c) {
            ctx[c] += em[c] + et[c] + el[c] + ew[c];
          }
        }
      }
    }
  }

  void forward_obs(const float* obs, Output& out, bool need_policy = true, const float* h_prev = nullptr) const {
    const int D = d_model;
    const int H = n_heads;
    const int HD = head_dim;
    const int FF = ff_dim;

    float x[S * MAX_D];
    float buf[S * MAX_D];
    float qkv[S * 3 * MAX_D];
    float attn_out[S * MAX_D];
    float ff[S * MAX_FF];

    float edge_bias[S * S * MAX_LH];
    const float* eb_ptr = nullptr;
    const int LH = n_layers * H;
    if (v9_rel) {
      compute_edge_bias(obs, edge_bias);
      eb_ptr = edge_bias;
    }

    AlphaStarNetCPP::linear_rows(obs, S, in_dim, w + off_in_proj_w, w + off_in_proj_b, D, buf);
    AlphaStarNetCPP::layer_norm(buf, x, S, D, w + off_in_norm_w, w + off_in_norm_b);
    const float* slot_e = w + off_slot_emb;
    for (int i = 0; i < S * D; ++i) {
      x[i] = fast_gelu(x[i]) + slot_e[i];
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int l = 0; l < n_layers; ++l) {
      int b = off_blocks_base + l * block_stride;
      const float* n1_w = w + b; b += D;
      const float* n1_b = w + b; b += D;
      const float* qkv_w = w + b; b += 3 * D * D;
      const float* qkv_b = w + b; b += 3 * D;
      const float* proj_w = w + b; b += D * D;
      const float* proj_b = w + b; b += D;
      const float* n2_w = w + b; b += D;
      const float* n2_b = w + b; b += D;
      const float* fc1_w = w + b; b += FF * D;
      const float* fc1_b = w + b; b += FF;
      const float* fc2_w = w + b; b += D * FF;
      const float* fc2_b = w + b; b += D;

      AlphaStarNetCPP::layer_norm(x, buf, S, D, n1_w, n1_b);
      AlphaStarNetCPP::linear_rows(buf, S, D, qkv_w, qkv_b, 3 * D, qkv);
      run_mhsa_single(qkv, attn_out, D, H, HD, scale, eb_ptr, l, LH);
      AlphaStarNetCPP::linear_rows(attn_out, S, D, proj_w, proj_b, D, buf);
      #pragma omp simd
      for (int i = 0; i < S * D; ++i) x[i] += buf[i];

      AlphaStarNetCPP::layer_norm(x, buf, S, D, n2_w, n2_b);
      AlphaStarNetCPP::linear_rows(buf, S, D, fc1_w, fc1_b, FF, ff);
      for (int i = 0; i < S * FF; ++i) ff[i] = fast_gelu(ff[i]);
      AlphaStarNetCPP::linear_rows(ff, S, FF, fc2_w, fc2_b, D, buf);
      #pragma omp simd
      for (int i = 0; i < S * D; ++i) x[i] += buf[i];
    }

    AlphaStarNetCPP::layer_norm(x, buf, S, D, w + off_final_norm_w, w + off_final_norm_b);
    finish_output_from_tokens(obs, buf, out, need_policy, h_prev);
  }

  inline void forward_state(const State& st, int team, Output& out, bool need_policy = true, const float* h_prev = nullptr) const {
    float obs[MAX_OBS_FLAT];
    encode_obs_v7(st, team, obs, v8_geom, v10_mode);
    forward_obs(obs, out, need_policy, h_prev);
  }

  // Batched dual-perspective forward: runs 2*S = 24 rows together through all Linear layers
  // (reusing weights in L1/L2 cache with AVX2 2x4 FMA kernels!).
  void forward_state_pair(const State& st, int team_a, Output& out_a,
                          int team_b, Output& out_b, bool need_policy = true) const {
    const int D = d_model;
    const int H = n_heads;
    const int HD = head_dim;
    const int FF = ff_dim;
    constexpr int S2 = 2 * S;
    const int obs_stride = S * in_dim;

    float obs2[2 * MAX_OBS_FLAT];
    encode_obs_v7(st, team_a, obs2, v8_geom, v10_mode);
    encode_obs_v7(st, team_b, obs2 + obs_stride, v8_geom, v10_mode);

    float x[S2 * MAX_D];
    float buf[S2 * MAX_D];
    float qkv[S2 * 3 * MAX_D];
    float attn_out[S2 * MAX_D];
    float ff[S2 * MAX_FF];

    float edge_bias_a[S * S * MAX_LH];
    float edge_bias_b[S * S * MAX_LH];
    const float* eb_a = nullptr;
    const float* eb_b = nullptr;
    const int LH = n_layers * H;
    if (v9_rel) {
      compute_edge_bias(obs2, edge_bias_a);
      compute_edge_bias(obs2 + obs_stride, edge_bias_b);
      eb_a = edge_bias_a;
      eb_b = edge_bias_b;
    }

    AlphaStarNetCPP::linear_rows(obs2, S2, in_dim, w + off_in_proj_w, w + off_in_proj_b, D, buf);
    AlphaStarNetCPP::layer_norm(buf, x, S2, D, w + off_in_norm_w, w + off_in_norm_b);
    const float* slot_e = w + off_slot_emb;
    const int SD = S * D;
    for (int i = 0; i < SD; ++i) {
      x[i] = fast_gelu(x[i]) + slot_e[i];
      x[SD + i] = fast_gelu(x[SD + i]) + slot_e[i];
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int l = 0; l < n_layers; ++l) {
      int b = off_blocks_base + l * block_stride;
      const float* n1_w = w + b; b += D;
      const float* n1_b = w + b; b += D;
      const float* qkv_w = w + b; b += 3 * D * D;
      const float* qkv_b = w + b; b += 3 * D;
      const float* proj_w = w + b; b += D * D;
      const float* proj_b = w + b; b += D;
      const float* n2_w = w + b; b += D;
      const float* n2_b = w + b; b += D;
      const float* fc1_w = w + b; b += FF * D;
      const float* fc1_b = w + b; b += FF;
      const float* fc2_w = w + b; b += D * FF;
      const float* fc2_b = w + b; b += D;

      AlphaStarNetCPP::layer_norm(x, buf, S2, D, n1_w, n1_b);
      AlphaStarNetCPP::linear_rows(buf, S2, D, qkv_w, qkv_b, 3 * D, qkv);
      run_mhsa_single(qkv, attn_out, D, H, HD, scale, eb_a, l, LH);
      run_mhsa_single(qkv + S * 3 * D, attn_out + SD, D, H, HD, scale, eb_b, l, LH);
      AlphaStarNetCPP::linear_rows(attn_out, S2, D, proj_w, proj_b, D, buf);
      #pragma omp simd
      for (int i = 0; i < 2 * SD; ++i) x[i] += buf[i];

      AlphaStarNetCPP::layer_norm(x, buf, S2, D, n2_w, n2_b);
      AlphaStarNetCPP::linear_rows(buf, S2, D, fc1_w, fc1_b, FF, ff);
      for (int i = 0; i < S2 * FF; ++i) ff[i] = fast_gelu(ff[i]);
      AlphaStarNetCPP::linear_rows(ff, S2, FF, fc2_w, fc2_b, D, buf);
      #pragma omp simd
      for (int i = 0; i < 2 * SD; ++i) x[i] += buf[i];
    }

    AlphaStarNetCPP::layer_norm(x, buf, S2, D, w + off_final_norm_w, w + off_final_norm_b);
    finish_output_from_tokens(obs2, buf, out_a, need_policy);
    finish_output_from_tokens(obs2 + obs_stride, buf + SD, out_b, need_policy);
  }

  void sample_action_ar(const Output& out, double temp, Rng* rng, int acts[3][4]) const {
    const int D = d_model;
    const int C = coord_dim;
    float ctx[MAX_C];
    if (v10_mode) {
      float pl[PLAN_BINS];
      AlphaStarNetCPP::linear_rows(out.pooled, 1, D, w + off_plan_head_w, w + off_plan_head_b, PLAN_BINS, pl);
      const int pid = (temp <= 1e-4 || rng == nullptr)
        ? AlphaStarNetCPP::argmax(pl, PLAN_BINS)
        : AlphaStarNetCPP::sample_logits(pl, PLAN_BINS, std::max(0.8, temp), *rng);
      std::memcpy(ctx, w + off_plan_emb + pid * C, sizeof(float) * C);
    } else {
      std::memset(ctx, 0, sizeof(float) * C);
    }

    float lm[MOVE_BINS], lt[TGT_BINS], ll[LEAD_BINS], lw[WEP_BINS];
    for (int s = 0; s < 3; ++s) {
      compute_ship_logits(out.own_h + s * D, out.pooled, ctx, out.enemy_alive, lm, lt, ll, lw);
      int im, it, il, iw;
      if (temp <= 1e-4 || rng == nullptr) {
        im = AlphaStarNetCPP::argmax(lm, MOVE_BINS);
        it = AlphaStarNetCPP::argmax(lt, TGT_BINS);
        il = AlphaStarNetCPP::argmax(ll, LEAD_BINS);
        iw = AlphaStarNetCPP::argmax(lw, WEP_BINS);
      } else {
        im = AlphaStarNetCPP::sample_logits(lm, MOVE_BINS, temp, *rng);
        it = AlphaStarNetCPP::sample_logits(lt, TGT_BINS, temp, *rng);
        il = AlphaStarNetCPP::sample_logits(ll, LEAD_BINS, temp, *rng);
        iw = AlphaStarNetCPP::sample_logits(lw, WEP_BINS, temp, *rng);
      }
      acts[s][0] = im;
      acts[s][1] = it;
      acts[s][2] = il;
      acts[s][3] = iw;
      if (s < 2 && out.own_alive[s]) {
        const float* em = w + off_move_emb + im * C;
        const float* et = w + off_tgt_emb + it * C;
        const float* el = w + off_lead_emb + il * C;
        const float* ew = w + off_wep_emb + iw * C;
        #pragma omp simd
        for (int c = 0; c < C; ++c) {
          ctx[c] += em[c] + et[c] + el[c] + ew[c];
        }
      }
    }
  }

  // Exact CPU port of decode_v7_actions_dev in gpu_pack/thorvarium_cuda.cu
  static inline TeamPlan actions_to_plan(const State& st, int team, const int acts[3][4], bool v8_aim = false) {
    static constexpr double COS16[16] = {
       1.0,  0.92387953,  0.70710678,  0.38268343,
       0.0, -0.38268343, -0.70710678, -0.92387953,
      -1.0, -0.92387953, -0.70710678, -0.38268343,
       0.0,  0.38268343,  0.70710678,  0.92387953
    };
    static constexpr double SIN16[16] = {
       0.0,  0.38268343,  0.70710678,  0.92387953,
       1.0,  0.92387953,  0.70710678,  0.38268343,
       0.0, -0.38268343, -0.70710678, -0.92387953,
      -1.0, -0.92387953, -0.70710678, -0.38268343
    };
    static constexpr double LEAD9_X[9] = { 0.0, 85.0, 60.104,  0.0, -60.104, -85.0, -60.104,   0.0,  60.104 };
    static constexpr double LEAD9_Y[9] = { 0.0,  0.0, 60.104, 85.0,  60.104,   0.0, -60.104, -85.0, -60.104 };

    TeamPlan tp{};
    const int base_id = (team == 1) ? 1 : 4;
    const double flip = (team == 2) ? -1.0 : 1.0;

    int own_idx[3], opp_idx[3];
    int no = 0, ne = 0;
    for (int i = 1; i <= 6; ++i) {
      if (st.ships[i].team == team) own_idx[no++] = i;
      else opp_idx[ne++] = i;
    }
    auto key_hp = [&](int id) -> double { return st.ships[id].alive ? st.ships[id].hp : -1.0; };
    auto sort3 = [&](int a[3]) {
      if (key_hp(a[0]) < key_hp(a[1])) std::swap(a[0], a[1]);
      if (key_hp(a[1]) < key_hp(a[2])) std::swap(a[1], a[2]);
      if (key_hp(a[0]) < key_hp(a[1])) std::swap(a[0], a[1]);
    };
    sort3(own_idx);
    sort3(opp_idx);

    for (int k = 0; k < 3; ++k) {
      const int sid = own_idx[k];
      const Ship& s = st.ships[sid];
      Move& mv_out = tp.m[sid - base_id];
      mv_out.ship_id = sid;
      if (!s.alive) {
        mv_out.present = false;
        continue;
      }
      mv_out.present = true;
      if (s.disabled) {
        mv_out.x = std::rint(s.x);
        mv_out.y = std::rint(s.y);
        mv_out.rotation = std::rint(s.rotation);
        mv_out.tx = mv_out.x;
        mv_out.ty = mv_out.y;
        mv_out.arma = W_NONE;
        continue;
      }

      const int mv = acts[k][0];
      const int tg = acts[k][1];
      const int ld = acts[k][2];
      const int wp = acts[k][3];

      double nx = s.x, ny = s.y;
      if (mv >= 1 && mv <= 32) {
        const double frac = (mv <= 16) ? 0.5 : 1.0;
        const int dir = (mv - 1) & 15;
        nx = std::clamp(std::rint(s.x + COS16[dir] * s.speed * frac * flip), ARENA_MIN_X, ARENA_MAX_X);
        ny = std::clamp(std::rint(s.y + SIN16[dir] * s.speed * frac * flip), ARENA_MIN_Y, ARENA_MAX_Y);
      }

      int chosen_e = (tg >= 0 && tg < 3 && st.ships[opp_idx[tg]].alive) ? tg : -1;
      if (chosen_e < 0) {
        for (int j = 0; j < 3; ++j) {
          if (st.ships[opp_idx[j]].alive) { chosen_e = j; break; }
        }
      }
      double tx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
      double ty = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
      if (chosen_e >= 0) {
        const Ship& e = st.ships[opp_idx[chosen_e]];
        const double ex = e.cloaked ? e.prev_x : e.x;
        const double ey = e.cloaked ? e.prev_y : e.y;
        const int li = (ld >= 0 && ld < 9) ? ld : 0;
        tx = std::clamp(std::rint(ex + LEAD9_X[li] * flip), ARENA_MIN_X, ARENA_MAX_X);
        ty = std::clamp(std::rint(ey + LEAD9_Y[li] * flip), ARENA_MIN_Y, ARENA_MAX_Y);
      }

      int arma = (wp == 0) ? s.arma1 : s.arma2;
      if (arma == W_CLOAK && !s.can_cloak) arma = (wp == 0) ? s.arma2 : s.arma1;
      mv_out.x = nx;
      mv_out.y = ny;
      mv_out.rotation = std::rint(flash_rotation_deg(tx - nx, ty - ny));
      mv_out.tx = tx;
      mv_out.ty = ty;
      mv_out.arma = arma;
    }
    return tp;
  }

  inline TeamPlan decode_plan_ar(const State& st, int team, const Output& out, double temp, Rng* rng) const {
    int acts[3][4];
    sample_action_ar(out, temp, rng, acts);
    return actions_to_plan(st, team, acts, v8_geom);
  }

  static inline TeamPlan decode_greedy(const State& st, int team, const Output& out, bool v8_aim = false) {
    int acts[3][4];
    for (int s = 0; s < 3; ++s) {
      acts[s][0] = AlphaStarNetCPP::argmax(out.move_logits + s * MOVE_BINS, MOVE_BINS);
      acts[s][1] = AlphaStarNetCPP::argmax(out.tgt_logits + s * TGT_BINS, TGT_BINS);
      acts[s][2] = AlphaStarNetCPP::argmax(out.lead_logits + s * LEAD_BINS, LEAD_BINS);
      acts[s][3] = AlphaStarNetCPP::argmax(out.wep_logits + s * WEP_BINS, WEP_BINS);
    }
    return actions_to_plan(st, team, acts, v8_aim);
  }
};

} // namespace thor
