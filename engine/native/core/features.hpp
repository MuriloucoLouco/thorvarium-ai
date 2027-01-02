#pragma once
#include "types.hpp"
#include "physics.hpp"

namespace thor {
struct LabCfg { double v[16] = {0,0.0133,0.44,0,2000.0,0.65,14,0,0,0,0,0,9,0,0,0}; };
inline thread_local LabCfg g_lab;

struct EvalWeights {
  double hp_own, hp_enemy, alive_bonus, low_hp_enemy_bonus;
  double disabled_enemy_bonus, disabled_own_penalty, cloak_ready_bonus;
  double center_control, aoe_spread_penalty, hazard_penalty;
};

struct NnueNet {
  bool enabled = false;
  int n_layers = 0;
  int sizes[5] = {0};
  const float* params = nullptr;
  int total_params = 0;
  double blend = 0.0;

  static inline float fast_tanh(float x) {
    if (x < -3.0f) return -1.0f;
    if (x > 3.0f) return 1.0f;
    const float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
  }

  __attribute__((optimize("fast-math", "unroll-loops")))
  double forward(const float* __restrict__ in) const {
    alignas(32) float buf_a[256];
    alignas(32) float buf_b[256];
    const float* __restrict__ cur = in;
    float* __restrict__ nxt = buf_a;
    int offset = 0;
#ifdef __AVX2__
    auto hsum256 = [](__m256 v) -> float {
      __m128 lo = _mm256_castps256_ps128(v);
      __m128 hi = _mm256_extractf128_ps(v, 1);
      __m128 s = _mm_add_ps(lo, hi);
      __m128 shuf = _mm_movehdup_ps(s);
      s = _mm_add_ps(s, shuf);
      shuf = _mm_movehl_ps(shuf, s);
      s = _mm_add_ss(s, shuf);
      return _mm_cvtss_f32(s);
    };
#endif
    for (int l = 0; l < n_layers; ++l) {
      const int fin = sizes[l];
      const int fout = sizes[l + 1];
      const float* __restrict__ w = params + offset;
      offset += fin * fout;
      const float* __restrict__ b = params + offset;
      offset += fout;
#ifdef __AVX2__
      const int fin8 = fin & ~7;
#endif
      int o = 0;
      for (; o + 3 < fout; o += 4) {
        const float* __restrict__ r0 = w + (o + 0) * fin;
        const float* __restrict__ r1 = w + (o + 1) * fin;
        const float* __restrict__ r2 = w + (o + 2) * fin;
        const float* __restrict__ r3 = w + (o + 3) * fin;
#ifdef __AVX2__
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
        int i = 0;
        for (; i < fin8; i += 8) {
          __m256 vx = _mm256_loadu_ps(cur + i);
          v0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), vx, v0);
          v1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), vx, v1);
          v2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), vx, v2);
          v3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), vx, v3);
        }
        float s0 = b[o + 0] + hsum256(v0), s1 = b[o + 1] + hsum256(v1);
        float s2 = b[o + 2] + hsum256(v2), s3 = b[o + 3] + hsum256(v3);
        for (; i < fin; ++i) {
          const float ci = cur[i];
          s0 += r0[i] * ci; s1 += r1[i] * ci; s2 += r2[i] * ci; s3 += r3[i] * ci;
        }
#else
        float s0 = b[o + 0], s1 = b[o + 1], s2 = b[o + 2], s3 = b[o + 3];
        #pragma omp simd reduction(+:s0,s1,s2,s3)
        for (int i = 0; i < fin; ++i) {
          const float ci = cur[i];
          s0 += r0[i] * ci; s1 += r1[i] * ci; s2 += r2[i] * ci; s3 += r3[i] * ci;
        }
#endif
        nxt[o + 0] = fast_tanh(s0);
        nxt[o + 1] = fast_tanh(s1);
        nxt[o + 2] = fast_tanh(s2);
        nxt[o + 3] = fast_tanh(s3);
      }
      for (; o < fout; ++o) {
        float sum = b[o];
        const float* __restrict__ row = w + o * fin;
        #pragma omp simd reduction(+:sum)
        for (int i = 0; i < fin; ++i) sum += row[i] * cur[i];
        nxt[o] = fast_tanh(sum);
      }
      cur = nxt;
      nxt = (nxt == buf_a) ? buf_b : buf_a;
    }
    return static_cast<double>(cur[0]);
  }
};

void extract_features(const State& st, int team, float out[44]) {
  std::memset(out, 0, sizeof(float) * 44);
  const bool flip = (team == 2);
  const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
  const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
  const double hw = ARENA_WIDTH * 0.5;
  const double hh = ARENA_HEIGHT * 0.5;

  const Ship* own[3]; int no = 0;
  const Ship* opp[3]; int ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own[no++] = &st.ships[i];
    else opp[ne++] = &st.ships[i];
  }
  auto cmp = [](const Ship* a, const Ship* b) {
    return (a->alive ? a->hp : -1.0) > (b->alive ? b->hp : -1.0);
  };
  std::sort(own, own + no, cmp);
  std::sort(opp, opp + ne, cmp);

  int own_alive = 0, opp_alive = 0;
  double own_hp = 0.0, opp_hp = 0.0;
  for (int i = 0; i < no; ++i) if (own[i]->alive) { own_alive++; own_hp += std::max(0.0, own[i]->hp); }
  for (int i = 0; i < ne; ++i) if (opp[i]->alive) { opp_alive++; opp_hp += std::max(0.0, opp[i]->hp); }

  out[0] = static_cast<float>(own_alive / 3.0);
  out[1] = static_cast<float>(opp_alive / 3.0);
  out[2] = static_cast<float>(own_hp / 3600.0);
  out[3] = static_cast<float>(opp_hp / 3600.0);
  out[4] = static_cast<float>((own_hp - opp_hp) / 3600.0);
  out[5] = static_cast<float>(std::min(1.0, st.round / 30.0));
  out[6] = (st.cenario == 1) ? 1.0f : 0.0f;
  out[7] = (st.cenario == 2) ? 1.0f : 0.0f;

  auto write_ship = [&](int off, const Ship* s, bool is_enemy) {
    if (!s || !s->alive) return;
    const double sx = (is_enemy && s->cloaked) ? s->prev_x : s->x;
    const double sy = (is_enemy && s->cloaked) ? s->prev_y : s->y;
    double nx = (sx - cx) / hw;
    double ny = (sy - cy) / hh;
    if (flip) { nx = -nx; ny = -ny; }
    out[off] = 1.0f;
    out[off + 1] = static_cast<float>(std::max(0.0, s->hp) / std::max(1.0, s->max_hp));
    out[off + 2] = static_cast<float>(nx);
    out[off + 3] = static_cast<float>(ny);
    out[off + 4] = s->disabled ? 1.0f : 0.0f;
    out[off + 5] = is_enemy ? (s->cloaked ? 1.0f : 0.0f) : (s->can_cloak ? 1.0f : 0.0f);
  };
  for (int i = 0; i < 3; ++i) {
    write_ship(8 + i * 6, i < no ? own[i] : nullptr, false);
    write_ship(26 + i * 6, i < ne ? opp[i] : nullptr, true);
  }
}

inline double fast_hypot(double dx, double dy) noexcept {
  return std::sqrt(dx * dx + dy * dy);
}

void extract_features_v3(const State& st, int team, float out[80]) {
  std::memset(out, 0, sizeof(float) * 80);
  const bool flip = (team == 2);
  const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
  const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
  const double hw = ARENA_WIDTH * 0.5;
  const double hh = ARENA_HEIGHT * 0.5;

  const Ship* own[3]; int no = 0;
  const Ship* opp[3]; int ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own[no++] = &st.ships[i];
    else opp[ne++] = &st.ships[i];
  }
  auto cmp = [](const Ship* a, const Ship* b) {
    return (a->alive ? a->hp : -1.0) > (b->alive ? b->hp : -1.0);
  };
  std::sort(own, own + no, cmp);
  std::sort(opp, opp + ne, cmp);

  int own_alive = 0, opp_alive = 0, low_opp = 0, own_dis = 0, opp_dis = 0;
  double own_hp = 0.0, opp_hp = 0.0, own_spd = 0.0, opp_spd = 0.0;
  double own_cdist = 0.0, opp_cdist = 0.0;
  for (int i = 0; i < no; ++i) if (own[i]->alive) {
    own_alive++; own_hp += std::max(0.0, own[i]->hp); own_spd += own[i]->speed;
    if (own[i]->disabled) own_dis++;
    own_cdist += fast_hypot(own[i]->x - cx, own[i]->y - cy);
  }
  for (int i = 0; i < ne; ++i) if (opp[i]->alive) {
    opp_alive++; opp_hp += std::max(0.0, opp[i]->hp); opp_spd += opp[i]->speed;
    if (opp[i]->hp <= opp[i]->max_hp * 0.35) low_opp++;
    if (opp[i]->disabled) opp_dis++;
    opp_cdist += fast_hypot(opp[i]->x - cx, opp[i]->y - cy);
  }

  out[0] = static_cast<float>(own_alive / 3.0);
  out[1] = static_cast<float>(opp_alive / 3.0);
  out[2] = static_cast<float>(own_hp / 3600.0);
  out[3] = static_cast<float>(opp_hp / 3600.0);
  out[4] = static_cast<float>((own_hp - opp_hp) / 3600.0);
  out[5] = static_cast<float>(std::min(1.0, st.round / 30.0));
  out[6] = (st.cenario == 1) ? 1.0f : 0.0f;
  out[7] = (st.cenario == 2) ? 1.0f : 0.0f;

  auto has_w = [](const Ship* s, int w) { return s->arma1 == w || s->arma2 == w; };
  auto write_ship = [&](int off, const Ship* s, bool is_enemy) {
    if (!s || !s->alive) return;
    const double sx = (is_enemy && s->cloaked) ? s->prev_x : s->x;
    const double sy = (is_enemy && s->cloaked) ? s->prev_y : s->y;
    double nx = (sx - cx) / hw;
    double ny = (sy - cy) / hh;
    if (flip) { nx = -nx; ny = -ny; }
    out[off] = 1.0f;
    out[off + 1] = static_cast<float>(std::max(0.0, s->hp) / std::max(1.0, s->max_hp));
    out[off + 2] = static_cast<float>(nx);
    out[off + 3] = static_cast<float>(ny);
    out[off + 4] = s->disabled ? 1.0f : 0.0f;
    out[off + 5] = is_enemy ? (s->cloaked ? 1.0f : 0.0f) : (s->can_cloak ? 1.0f : 0.0f);
    out[off + 6] = has_w(s, W_LASER) ? 1.0f : 0.0f;
    out[off + 7] = (has_w(s, W_TORPEDO) || has_w(s, W_TRIPLE_TORPEDO)) ? 1.0f : 0.0f;
    out[off + 8] = has_w(s, W_GRENADE) ? 1.0f : 0.0f;
    out[off + 9] = (has_w(s, W_EMP) || has_w(s, W_SHIELD)) ? 1.0f : 0.0f;
  };
  for (int i = 0; i < 3; ++i) {
    write_ship(8 + i * 10, i < no ? own[i] : nullptr, false);
    write_ship(38 + i * 10, i < ne ? opp[i] : nullptr, true);
  }

  double min_d = 900.0, sum_d = 0.0;
  int pair_cnt = 0, emp_in_range = 0;
  for (int i = 0; i < no; ++i) {
    if (!own[i]->alive) continue;
    for (int j = 0; j < ne; ++j) {
      if (!opp[j]->alive) continue;
      const double bx = opp[j]->cloaked ? opp[j]->prev_x : opp[j]->x;
      const double by = opp[j]->cloaked ? opp[j]->prev_y : opp[j]->y;
      const double d = fast_hypot(bx - own[i]->x, by - own[i]->y);
      if (d < min_d) min_d = d;
      sum_d += d;
      pair_cnt++;
      if (has_w(own[i], W_EMP) && d <= own[i]->speed + 55.0) emp_in_range++;
    }
  }

  double own_spread = 0.0, opp_spread = 0.0;
  int own_p = 0, opp_p = 0;
  for (int i = 0; i < no; ++i) if (own[i]->alive)
    for (int j = i + 1; j < no; ++j) if (own[j]->alive) {
      own_spread += fast_hypot(own[i]->x - own[j]->x, own[i]->y - own[j]->y); own_p++;
    }
  for (int i = 0; i < ne; ++i) if (opp[i]->alive)
    for (int j = i + 1; j < ne; ++j) if (opp[j]->alive) {
      opp_spread += fast_hypot(opp[i]->x - opp[j]->x, opp[i]->y - opp[j]->y); opp_p++;
    }

  out[68] = static_cast<float>(std::min(1.0, min_d / 750.0));
  out[69] = pair_cnt > 0 ? static_cast<float>(std::min(1.0, sum_d / pair_cnt / 750.0)) : 1.0f;
  out[70] = own_p > 0 ? static_cast<float>(std::min(1.0, own_spread / own_p / 500.0)) : 0.0f;
  out[71] = opp_p > 0 ? static_cast<float>(std::min(1.0, opp_spread / opp_p / 500.0)) : 0.0f;
  out[72] = static_cast<float>(low_opp / 3.0);
  out[73] = static_cast<float>(std::min(1.0, emp_in_range / 3.0));
  out[74] = static_cast<float>((own_spd - opp_spd) / 1080.0);
  out[75] = 0.0f;
  out[76] = static_cast<float>(own_dis / 3.0);
  out[77] = static_cast<float>(opp_dis / 3.0);
  out[78] = own_alive > 0 ? static_cast<float>(own_cdist / own_alive / 400.0) : 0.0f;
  out[79] = opp_alive > 0 ? static_cast<float>(opp_cdist / opp_alive / 400.0) : 0.0f;
}

inline bool segment_hits_aabb_pad(double x1, double y1, double x2, double y2, const AABB& b, double pad = 4.0) {
  const double xmin = b.xmin - pad, xmax = b.xmax + pad;
  const double ymin = b.ymin - pad, ymax = b.ymax + pad;
  const double dx = x2 - x1, dy = y2 - y1;
  double tmin = 0.0, tmax = 1.0;
  if (std::abs(dx) < 1e-9) {
    if (x1 < xmin || x1 > xmax) return false;
  } else {
    double inv = 1.0 / dx;
    double t1 = (xmin - x1) * inv, t2 = (xmax - x1) * inv;
    if (t1 > t2) std::swap(t1, t2);
    tmin = std::max(tmin, t1);
    tmax = std::min(tmax, t2);
    if (tmin > tmax) return false;
  }
  if (std::abs(dy) < 1e-9) {
    if (y1 < ymin || y1 > ymax) return false;
  } else {
    double inv = 1.0 / dy;
    double t1 = (ymin - y1) * inv, t2 = (ymax - y1) * inv;
    if (t1 > t2) std::swap(t1, t2);
    tmin = std::max(tmin, t1);
    tmax = std::min(tmax, t2);
    if (tmin > tmax) return false;
  }
  return true;
}

inline bool segment_hits_any_asteroid_cpp(const State& st, double x1, double y1, double x2, double y2) {
  if (st.cenario != 1 || st.n_asteroids <= 1) return false;
  for (int k = 1; k < st.n_asteroids; ++k) {
    if (segment_hits_aabb_pad(x1, y1, x2, y2, st.asteroids[k].aabb, 4.0)) return true;
  }
  return false;
}

void extract_features_v4(const State& st, int team, float out[96]) {
  std::memset(out, 0, sizeof(float) * 96);
  extract_features_v3(st, team, out);

  const Ship* own[3]; int no = 0;
  const Ship* opp[3]; int ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own[no++] = &st.ships[i];
    else opp[ne++] = &st.ships[i];
  }
  auto cmp = [](const Ship* a, const Ship* b) {
    return (a->alive ? a->hp : -1.0) > (b->alive ? b->hp : -1.0);
  };
  std::sort(own, own + no, cmp);
  std::sort(opp, opp + ne, cmp);

  int pair_cnt = 0, blocked_los = 0;
  for (int i = 0; i < no; ++i) {
    if (!own[i]->alive) continue;
    out[80 + i] = static_cast<float>(std::min(1.0, std::hypot(own[i]->prev_dx, own[i]->prev_dy) / 360.0));
    int cnt = 0, clr = 0;
    for (int j = 0; j < ne; ++j) {
      if (!opp[j]->alive) continue;
      const double bx = opp[j]->cloaked ? opp[j]->prev_x : opp[j]->x;
      const double by = opp[j]->cloaked ? opp[j]->prev_y : opp[j]->y;
      const bool hit = segment_hits_any_asteroid_cpp(st, own[i]->x, own[i]->y, bx, by);
      cnt++; pair_cnt++;
      if (hit) blocked_los++; else clr++;
    }
    out[86 + i] = cnt > 0 ? static_cast<float>(clr) / static_cast<float>(cnt) : 0.0f;
  }
  out[75] = pair_cnt > 0 ? static_cast<float>(blocked_los) / static_cast<float>(pair_cnt) : 0.0f;

  for (int j = 0; j < ne; ++j) {
    if (!opp[j]->alive) continue;
    out[83 + j] = static_cast<float>(std::min(1.0, std::hypot(opp[j]->prev_dx, opp[j]->prev_dy) / 360.0));
    const double bx = opp[j]->cloaked ? opp[j]->prev_x : opp[j]->x;
    const double by = opp[j]->cloaked ? opp[j]->prev_y : opp[j]->y;
    int cnt = 0, clr = 0;
    for (int i = 0; i < no; ++i) {
      if (!own[i]->alive) continue;
      cnt++;
      if (!segment_hits_any_asteroid_cpp(st, own[i]->x, own[i]->y, bx, by)) clr++;
    }
    out[89 + j] = cnt > 0 ? static_cast<float>(clr) / static_cast<float>(cnt) : 0.0f;
  }

  double own_bh = 1.0, opp_bh = 1.0;
  if (st.cenario == 2 && st.has_bh) {
    const double bx = (st.bh_aabb.xmin + st.bh_aabb.xmax) * 0.5;
    const double by = (st.bh_aabb.ymin + st.bh_aabb.ymax) * 0.5;
    for (int i = 0; i < no; ++i) if (own[i]->alive) own_bh = std::min(own_bh, std::hypot(own[i]->x - bx, own[i]->y - by) / 350.0);
    for (int j = 0; j < ne; ++j) if (opp[j]->alive) {
      const double ex = opp[j]->cloaked ? opp[j]->prev_x : opp[j]->x;
      const double ey = opp[j]->cloaked ? opp[j]->prev_y : opp[j]->y;
      opp_bh = std::min(opp_bh, std::hypot(ex - bx, ey - by) / 350.0);
    }
  }
  out[92] = static_cast<float>(own_bh);
  out[93] = static_cast<float>(opp_bh);

  int own_kill = 0, opp_kill = 0;
  for (int i = 0; i < no; ++i) {
    if (!own[i]->alive || own[i]->hp > 300.0) continue;
    for (int j = 0; j < ne; ++j) {
      if (!opp[j]->alive || opp[j]->disabled) continue;
      const double bx = opp[j]->cloaked ? opp[j]->prev_x : opp[j]->x;
      const double by = opp[j]->cloaked ? opp[j]->prev_y : opp[j]->y;
      if (!segment_hits_any_asteroid_cpp(st, own[i]->x, own[i]->y, bx, by)) { own_kill++; break; }
    }
  }
  for (int j = 0; j < ne; ++j) {
    if (!opp[j]->alive || opp[j]->hp > 300.0) continue;
    const double bx = opp[j]->cloaked ? opp[j]->prev_x : opp[j]->x;
    const double by = opp[j]->cloaked ? opp[j]->prev_y : opp[j]->y;
    for (int i = 0; i < no; ++i) {
      if (!own[i]->alive || own[i]->disabled) continue;
      if (!segment_hits_any_asteroid_cpp(st, own[i]->x, own[i]->y, bx, by)) { opp_kill++; break; }
    }
  }
  out[94] = static_cast<float>(own_kill) / 3.0f;
  out[95] = static_cast<float>(opp_kill) / 3.0f;
}

static constexpr float COS12_CPP[12] = {
  1.0f, 0.86602540f, 0.5f, 0.0f, -0.5f, -0.86602540f,
  -1.0f, -0.86602540f, -0.5f, 0.0f, 0.5f, 0.86602540f
};
static constexpr float SIN12_CPP[12] = {
  0.0f, 0.5f, 0.86602540f, 1.0f, 0.86602540f, 0.5f,
  0.0f, -0.5f, -0.86602540f, -1.0f, -0.86602540f, -0.5f
};

void extract_features_116_cpp(const State& st, int team, float out[116]) {
  std::memset(out, 0, sizeof(float) * 116);
  extract_features_v3(st, team, out);

  const float flip = (team == 2) ? -1.0f : 1.0f;
  const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
  const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
  const double inv_hw = 1.0 / (ARENA_WIDTH * 0.5);
  const double inv_hh = 1.0 / (ARENA_HEIGHT * 0.5);

  const Ship* own[3]; int no = 0;
  const Ship* opp[3]; int ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own[no++] = &st.ships[i];
    else opp[ne++] = &st.ships[i];
  }
  auto cmp = [](const Ship* a, const Ship* b) {
    return (a->alive ? a->hp : -1.0) > (b->alive ? b->hp : -1.0);
  };
  std::sort(own, own + no, cmp);
  std::sort(opp, opp + ne, cmp);

  // [80..91]: Velocities (prev_dx/speed, prev_dy/speed)
  for (int i = 0; i < 3; ++i) {
    if (i < no && own[i]->alive) {
      const double inv_sp = 1.0 / std::max(60.0, own[i]->speed);
      out[80 + i * 2]     = static_cast<float>(std::clamp(own[i]->prev_dx * inv_sp, -1.0, 1.0)) * flip;
      out[80 + i * 2 + 1] = static_cast<float>(std::clamp(own[i]->prev_dy * inv_sp, -1.0, 1.0)) * flip;
    }
    if (i < ne && opp[i]->alive && !opp[i]->cloaked) {
      const double inv_sp = 1.0 / std::max(60.0, opp[i]->speed);
      out[86 + i * 2]     = static_cast<float>(std::clamp(opp[i]->prev_dx * inv_sp, -1.0, 1.0)) * flip;
      out[86 + i * 2 + 1] = static_cast<float>(std::clamp(opp[i]->prev_dy * inv_sp, -1.0, 1.0)) * flip;
    }
  }

  // [92..101]: Up to 5 asteroid centers (normalized)
  const int n_ast = std::min(5, st.n_asteroids);
  for (int a = 0; a < n_ast; ++a) {
    const double ax = 0.5 * (st.asteroids[a].aabb.xmin + st.asteroids[a].aabb.xmax);
    const double ay = 0.5 * (st.asteroids[a].aabb.ymin + st.asteroids[a].aabb.ymax);
    out[92 + a * 2]     = static_cast<float>((ax - cx) * inv_hw) * flip;
    out[92 + a * 2 + 1] = static_cast<float>((ay - cy) * inv_hh) * flip;
  }

  // [102..103]: Black hole center (normalized)
  if (st.has_bh) {
    const double bx = 0.5 * (st.bh_aabb.xmin + st.bh_aabb.xmax);
    const double by = 0.5 * (st.bh_aabb.ymin + st.bh_aabb.ymax);
    out[102] = static_cast<float>((bx - cx) * inv_hw) * flip;
    out[103] = static_cast<float>((by - cy) * inv_hh) * flip;
  }

  // [104..109]: safe_mobility (12 directions x 2 distances = 24 rays)
  // [110..115]: cover_ratio (fraction of LOS segments to opposing live ships blocked by asteroids)
  auto compute_geom = [&](const Ship* s, bool is_enemy, const Ship* const* opp_list, int n_opp_list, float& mob_out, float& cov_out) {
    if (!s || !s->alive) { mob_out = 0.0f; cov_out = 0.0f; return; }
    const double sx = (is_enemy && s->cloaked) ? s->prev_x : s->x;
    const double sy = (is_enemy && s->cloaked) ? s->prev_y : s->y;
    const double sp = std::max(60.0, s->speed);
    int free_rays = 0;
    for (int k = 0; k < 12; ++k) {
      const double ca = COS12_CPP[k], sa = SIN12_CPP[k];
      for (int d_i = 0; d_i < 2; ++d_i) {
        const double dist = (d_i == 0) ? (0.5 * sp) : sp;
        const double tx = sx + ca * dist;
        const double ty = sy + sa * dist;
        bool ok = (tx >= ARENA_MIN_X + 15.0 && tx <= ARENA_MAX_X - 15.0 &&
                   ty >= ARENA_MIN_Y + 15.0 && ty <= ARENA_MAX_Y - 15.0);
        if (ok && st.n_asteroids > 0) {
          for (int a = 0; a < st.n_asteroids; ++a) {
            if (segment_hits_aabb_pad(sx, sy, tx, ty, st.asteroids[a].aabb, 18.0)) { ok = false; break; }
          }
        }
        if (ok && st.has_bh) {
          if (segment_hits_aabb_pad(sx, sy, tx, ty, st.bh_aabb, 24.0)) ok = false;
        }
        if (ok) free_rays++;
      }
    }
    mob_out = static_cast<float>(free_rays) * (1.0f / 24.0f);

    if (st.n_asteroids == 0) { cov_out = 0.0f; return; }
    int blocked = 0, cnt = 0;
    for (int j = 0; j < n_opp_list; ++j) {
      const Ship* o = opp_list[j];
      if (!o || !o->alive) continue;
      cnt++;
      const double ox = (!is_enemy && o->cloaked) ? o->prev_x : o->x;
      const double oy = (!is_enemy && o->cloaked) ? o->prev_y : o->y;
      for (int a = 0; a < st.n_asteroids; ++a) {
        if (segment_hits_aabb_pad(sx, sy, ox, oy, st.asteroids[a].aabb, 6.0)) { blocked++; break; }
      }
    }
    cov_out = cnt > 0 ? static_cast<float>(blocked) / static_cast<float>(cnt) : 0.0f;
  };

  for (int i = 0; i < 3; ++i) {
    compute_geom(i < no ? own[i] : nullptr, false, opp, ne, out[104 + i], out[110 + i]);
    compute_geom(i < ne ? opp[i] : nullptr, true,  own, no, out[107 + i], out[113 + i]);
  }
}

struct FastRolloutPolicyCpp {
  static constexpr int IN_DIM = 116;
  static constexpr int HIDDEN = 64;
  static constexpr int OUT_DIM = 24;
  static constexpr int TOTAL_PARAMS = IN_DIM * HIDDEN + HIDDEN + HIDDEN * OUT_DIM + OUT_DIM; // 9048

  bool enabled = false;
  alignas(32) float w1[HIDDEN * IN_DIM] = {};
  alignas(32) float b1[HIDDEN] = {};
  alignas(32) float w2[OUT_DIM * HIDDEN] = {};
  alignas(32) float b2[OUT_DIM] = {};

  void clear() { enabled = false; }

  void load(const float* params, size_t len) {
    if (!params || len != TOTAL_PARAMS) { enabled = false; return; }
    size_t off = 0;
    std::memcpy(w1, params + off, sizeof(float) * HIDDEN * IN_DIM); off += HIDDEN * IN_DIM;
    std::memcpy(b1, params + off, sizeof(float) * HIDDEN);          off += HIDDEN;
    std::memcpy(w2, params + off, sizeof(float) * OUT_DIM * HIDDEN); off += OUT_DIM * HIDDEN;
    std::memcpy(b2, params + off, sizeof(float) * OUT_DIM);
    enabled = true;
  }

  static inline float fast_tanh_f(float x) {
    if (x > 3.0f) x = 3.0f;
    else if (x < -3.0f) x = -3.0f;
    const float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
  }

  void forward(const float feat[IN_DIM], float out[OUT_DIM]) const {
    alignas(32) float hid[HIDDEN];
    for (int h = 0; h < HIDDEN; ++h) {
      const float* row = w1 + h * IN_DIM;
      float acc = b1[h];
      int i = 0;
#ifdef __AVX2__
      __m256 vsum = _mm256_setzero_ps();
      for (; i + 8 <= IN_DIM; i += 8) {
        vsum = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(feat + i), vsum);
      }
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, vsum);
      acc += (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
#endif
      for (; i < IN_DIM; ++i) acc += row[i] * feat[i];
      hid[h] = fast_tanh_f(acc);
    }
    for (int o = 0; o < OUT_DIM; ++o) {
      const float* row = w2 + o * HIDDEN;
      float acc = b2[o];
      int h = 0;
#ifdef __AVX2__
      __m256 vsum = _mm256_setzero_ps();
      for (; h + 8 <= HIDDEN; h += 8) {
        vsum = _mm256_fmadd_ps(_mm256_loadu_ps(row + h), _mm256_load_ps(hid + h), vsum);
      }
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, vsum);
      acc += (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
#endif
      for (; h < HIDDEN; ++h) acc += row[h] * hid[h];
      out[o] = acc;
    }
  }
};

static FastRolloutPolicyCpp g_fast_policy;
static NnueNet g_stage2_nnue;
static std::vector<float> g_stage2_nnue_buf;
static double g_stage2_blend = 0.0;

#include "expo_table.hpp"
// Exposicao posicional: dano esperado de Nash no PROXIMO turno (tabela exata da fisica) + borda + cerco + LoS
inline double ship_exposure(const State& st, const Ship& t, int shooter_team) {
  double tot = 0.0, best1 = 0.0; double ang[3]; int na = 0;
  for (int i = (shooter_team==1?1:4), e = i+3; i < e; ++i) {
    const Ship& s = st.ships[i];
    if (!s.alive || s.disabled) continue;
    const double dx = t.x - s.x, dy = t.y - s.y, d = std::sqrt(dx*dx+dy*dy);
    const double u = std::clamp((d-40.0)/40.0, 0.0, 11.999); const int k=(int)u; const double fr=u-k;
    const bool blk = st.cenario==1 && segment_hits_any_asteroid_cpp(st, s.x, s.y, t.x, t.y);
    double b = 0.0; const int ws[2]={s.arma1,s.arma2};
    for (int q=0;q<2;++q){ const int w=ws[q]; if (w<1||w>8) continue; if (blk && (w==W_TORPEDO||w==W_TRIPLE_TORPEDO)) continue;
      const double v=(1-fr)*EXPO_T[w][t.model][k]+fr*EXPO_T[w][t.model][k+1]; if (v>b) b=v; }
    if (b<=0) continue; tot += b; ang[na++]=std::atan2(dy,dx);
  }
  if (tot<=0) return 0.0;
  const double ex=std::min(t.x-ARENA_MIN_X,ARENA_MAX_X-t.x)/(0.55*t.speed), ey=std::min(t.y-ARENA_MIN_Y,ARENA_MAX_Y-t.y)/(0.55*t.speed);
  tot *= (1.0+0.35*std::max(0.0,1.0-ex))*(1.0+0.35*std::max(0.0,1.0-ey));
  if (na>=2){ double mx=0; for(int a=0;a<na;++a)for(int b=a+1;b<na;++b){ double df=std::fabs(ang[a]-ang[b]); if(df>PI) df=2*PI-df; if (df>PI/2) df=PI-df; mx=std::max(mx,df);} tot*= 0.75+0.5*std::min(1.0,mx/(50.0*DEG_TO_RAD)); }
  if (t.disabled) tot *= 3.0;
  return tot;
}
inline double exposure_term(const State& st, int team) {
  double v=0.0;
  for (int i=1;i<=6;++i){ const Ship& s=st.ships[i]; if(!s.alive) continue;
    const double x=ship_exposure(st,s,s.team==1?2:1); const double pk=std::min(1.0,x/std::max(60.0,s.hp));
    const double c=std::min(x,s.hp)+300.0*pk*pk; v += (s.team==team)?-c:c; }
  return v;
}
// 108 atributos: v3(80) + exposicao(6) + lado(1) + posicao da nave 3(4) + hp abs(6) + velocidade(6) + borda(5)
inline void extract_features_108(const State& st, int team, float out[108]) {
  extract_features_v3(st, team, out); for (int i=80;i<108;++i) out[i]=0.0f;
  const Ship* own[3]; const Ship* opp[3]; int no=0, ne=0;
  for (int i=1;i<=6;++i){ if (st.ships[i].team==team) own[no++]=&st.ships[i]; else opp[ne++]=&st.ships[i]; }
  auto cmp=[](const Ship*a,const Ship*b){return (a->alive?a->hp:-1.0)>(b->alive?b->hp:-1.0);};
  std::sort(own,own+3,cmp); std::sort(opp,opp+3,cmp);
  for (int i=0;i<3;++i) for (int q=0;q<2;++q){ const Ship* s=q?opp[i]:own[i]; if(!s->alive) continue;
    const double x=ship_exposure(st,*s,s->team==1?2:1);
    out[80+q*3+i]=(float)std::min(2.0,x/std::max(100.0,s->hp));
    out[91+q*3+i]=(float)(s->hp/1200.0); out[97+q*3+i]=(float)(s->speed/360.0);
    if(!q) { const double ed=std::min({s->x-ARENA_MIN_X,ARENA_MAX_X-s->x,s->y-ARENA_MIN_Y,ARENA_MAX_Y-s->y}); out[103]+=(float)(std::max(0.0,80.0-ed)/240.0);} 
    else { const double ed=std::min({s->x-ARENA_MIN_X,ARENA_MAX_X-s->x,s->y-ARENA_MIN_Y,ARENA_MAX_Y-s->y}); out[104]+=(float)(std::max(0.0,80.0-ed)/240.0);} }
  const float sd=(team==1)?1.0f:-1.0f; out[86]=sd; out[87]=st.ships[3].alive?0.0f:sd;
  if (st.ships[3].alive) out[88]=sd*(float)(st.ships[3].hp/1200.0);
  int e2=0; for(int i=4;i<=6;++i) if(st.ships[i].alive) e2++; out[89]=(!st.ships[3].alive && e2<=1)?sd:0.0f; out[90]=(!st.ships[3].alive && e2==2)?sd:0.0f;
  out[105]=(float)(exposure_term(st,team)/900.0);
}
double evaluate_state_cpp_base(const State& st, int team, const EvalWeights& w, const NnueNet& nn);
inline double evaluate_state_cpp(const State& st, int team, const EvalWeights& w, const NnueNet& nn) {
  double v = evaluate_state_cpp_base(st, team, w, nn);
  if (st.outcome==0 && g_lab.v[9]!=0.0) v += g_lab.v[9]*exposure_term(st,team);
  if (st.outcome==0 && g_lab.v[13]!=0.0 && !st.ships[3].alive) v += ((team==1)?1.0:-1.0)*g_lab.v[13];
  return v;
}
double evaluate_state_cpp_base(const State& st, int team, const EvalWeights& w, const NnueNet& nn) {
  if (st.outcome == 1) return (team == 1) ? g_lab.v[4] : -g_lab.v[4];
  if (st.outcome == 2) return (team == 2) ? g_lab.v[4] : -g_lab.v[4];
  if (st.outcome == 3) return 0.0;

  double score = 0.0;
  const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
  const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;

  int own_ids[3], n_own = 0, n_opp = 0;
  for (int i = 1; i <= 6; ++i) {
    const Ship& s = st.ships[i];
    if (!s.alive) continue;
    if (s.team == team) {
      own_ids[n_own++] = i;
      score += s.hp * w.hp_own + w.alive_bonus;
      if (s.disabled) score -= (w.disabled_own_penalty + 0.35 * s.hp);
      if (s.can_cloak && (s.arma1 == W_CLOAK || s.arma2 == W_CLOAK)) score += w.cloak_ready_bonus;
      score -= fast_hypot(s.x - cx, s.y - cy) * w.center_control;
      if (st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) {
          const double ax = (st.asteroids[k].aabb.xmin + st.asteroids[k].aabb.xmax) * 0.5;
          const double ay = (st.asteroids[k].aabb.ymin + st.asteroids[k].aabb.ymax) * 0.5;
          const double d = fast_hypot(s.x - ax, s.y - ay);
          if (d < 55.0) score -= (55.0 - d) * w.hazard_penalty;
        }
      }
      if (st.cenario == 2 && st.has_bh) {
        const double bx = (st.bh_aabb.xmin + st.bh_aabb.xmax) * 0.5;
        const double by = (st.bh_aabb.ymin + st.bh_aabb.ymax) * 0.5;
        const double d = fast_hypot(s.x - bx, s.y - by);
        // Com HP muito baixo, o Buraco Negro pode ser valvula de escape; penalidade reduzida
        const double bh_scale = (s.hp <= s.max_hp * 0.35) ? 0.45 : 1.0;
        if (d < 65.0) score -= (65.0 - d) * w.hazard_penalty * bh_scale;
      }
    } else {
      n_opp += 1;
      score -= s.hp * w.hp_enemy + w.alive_bonus;
      if (s.hp <= s.max_hp * 0.35) score += w.low_hp_enemy_bonus;
      // Incapacitar permanentemente um tanque de alto HP (M4/M5) via PEM vale muito mais!
      if (s.disabled) score += (w.disabled_enemy_bonus + 0.35 * s.hp);
    }
  }
  // Em duelos de endgame (<= 2 naves por lado), evitar ficar encurralado nas bordas da arena
  if (n_own <= 2 && n_opp <= 2) {
    for (int i = 0; i < n_own; ++i) {
      const Ship& s = st.ships[own_ids[i]];
      const double edge_d = std::min({s.x - ARENA_MIN_X, ARENA_MAX_X - s.x, s.y - ARENA_MIN_Y, ARENA_MAX_Y - s.y});
      if (edge_d < 24.0) score -= (24.0 - edge_d) * 1.4;
    }
  }

  for (int i = 0; i < n_own; ++i) {
    for (int j = i + 1; j < n_own; ++j) {
      const double d = fast_hypot(st.ships[own_ids[i]].x - st.ships[own_ids[j]].x,
                                  st.ships[own_ids[i]].y - st.ships[own_ids[j]].y);
      if (d < 68.0) score -= (68.0 - d) * w.aoe_spread_penalty;
    }
  }

  if (nn.enabled && nn.blend > 0.0) {
    double nn_val = 0.0;
    if (nn.sizes[0] == 116) {
      float feat116[116];
      extract_features_116_cpp(st, team, feat116);
      nn_val = nn.forward(feat116) * 1600.0;
    } else if (nn.sizes[0] == 96) {
      float feat96[96];
      extract_features_v4(st, team, feat96);
      nn_val = nn.forward(feat96) * 1600.0;
    } else if (nn.sizes[0] == 108) {
      float f108[108]; extract_features_108(st, team, f108);
      nn_val = nn.forward(f108) * 1600.0;
    } else if (nn.sizes[0] == 80) {
      float feat80[80];
      extract_features_v3(st, team, feat80);
      nn_val = nn.forward(feat80) * 1600.0;
    } else {
      float feat[44];
      extract_features(st, team, feat);
      nn_val = nn.forward(feat) * 1600.0;
    }
    return (1.0 - nn.blend) * score + nn.blend * nn_val;
  }
  return score;
}

// --- Mulberry32 + Gaussian RNG ---

} // namespace thor
