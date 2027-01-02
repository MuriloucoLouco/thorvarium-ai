// Thorvarium 2 — 100% GPU-Resident CUDA Physics + Vectorized RL Environment
// Compiles as a PyTorch C++/CUDA extension (zero CPU<->GPU transfers during training).
// Each CUDA thread runs a complete turn simulation in float32 using hardware SFU intrinsics.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace thorcuda {

static constexpr float PI = 3.14159265358979323846f;
static constexpr float DEG_TO_RAD = PI / 180.0f;
static constexpr float ARENA_MIN_X = 41.0f;
static constexpr float ARENA_MIN_Y = 43.0f;
static constexpr float ARENA_WIDTH = 620.0f;
static constexpr float ARENA_HEIGHT = 470.0f;
static constexpr float ARENA_MAX_X = ARENA_MIN_X + ARENA_WIDTH;
static constexpr float ARENA_MAX_Y = ARENA_MIN_Y + ARENA_HEIGHT;

static constexpr int SIM_STEPS = 50;
static constexpr int MOVEMENT_FRAMES = 49;
static constexpr int LASER_START_STEP = 13;
static constexpr int LASER_END_STEP = 17;
static constexpr int POST_TURN_TICKS = 30;

static constexpr float VTORPEDO = 10.0f;
static constexpr float DANOTORPEDO = 300.0f;
static constexpr float DANOGRANADA = 200.0f;
static constexpr float DANOASTEROIDE = 20.0f;
static constexpr float DANOLASER = 20.0f;
static constexpr float DANOAUTODESTRUCT = 800.0f;

static constexpr int W_NONE = 0;
static constexpr int W_LASER = 1;
static constexpr int W_TORPEDO = 2;
static constexpr int W_TRIPLE_TORPEDO = 3;
static constexpr int W_SHIELD = 4;
static constexpr int W_CLOAK = 5;
static constexpr int W_AUTODESTRUCT = 6;
static constexpr int W_EMP = 7;
static constexpr int W_GRENADE = 8;

static constexpr int OBS_FEAT_DIM = 20;
static constexpr int OBS_FLAT = 12 * OBS_FEAT_DIM; // 240 floats

struct AABB { float xmin, xmax, ymin, ymax; };
struct ShipModelSpec { float centro_ty; AABB bounds; float speed; float max_hp; };
struct AstFrameSpec { float sx, sy, tx, ty; };

__constant__ ShipModelSpec c_MODEL_SPECS[6] = {
  {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 240.0f, 800.0f},
  {1.25f, {-13.2f, 13.25f, -12.8f, 12.75f}, 360.0f, 400.0f},
  {1.25f, {-14.1f, 14.15f, -12.05f, 12.0f}, 300.0f, 600.0f},
  {0.0f, {-12.55f, 12.6f, -14.65f, 14.6f}, 240.0f, 800.0f},
  {0.0f, {-11.95f, 11.95f, -13.25f, 13.3f}, 180.0f, 1000.0f},
  {1.25f, {-14.0f, 14.0f, -14.8f, 14.8f}, 120.0f, 1200.0f},
};

static constexpr float NAVE_OFF_TX = -0.6f;
static constexpr float NAVE_OFF_TY = -5.75f;
static constexpr float CENTRO_MIN = -8.85f;
static constexpr float CENTRO_MAX = 8.85f;
static constexpr float TORP_BOLA_MIN = -7.15f;
static constexpr float TORP_BOLA_MAX = 7.15f;
static constexpr float TRIPLE_SCALE = 0.8f;

__constant__ float c_LASER_GAMBI_TY[23] = {
  29.0f, 63.8f, 98.6f, 133.4f, 168.2f, 203.0f, 237.8f, 272.6f, 307.4f, 342.2f,
  377.0f, 411.8f, 446.6f, 481.4f, 516.2f, 551.0f, 593.05f, 626.65f, 660.25f,
  693.85f, 727.45f, 761.05f, 794.65f
};

__constant__ float c_GRAN_EXP_SCALES[11] = {
  0.199996948f, 0.509994507f, 0.819992065f,
  1.129989624f, 1.439987183f, 1.352005005f,
  1.264007568f, 1.176010132f, 1.088012695f,
  1.0f, 0.199996948f
};

__constant__ AstFrameSpec c_AST_FRAMES[6] = {
  {1.0f, 1.0f, 16.05f, 17.1f}, {1.0f, 1.0f, 16.05f, 17.1f},
  {0.583251953f, 0.666198730f, 0.15f, 5.15f},
  {0.583251953f, 0.751327515f, 9.05f, 8.5f},
  {0.402481079f, 0.556900024f, 2.95f, 1.25f},
  {0.735244751f, 0.673187256f, 3.45f, 4.05f},
};

__constant__ int c_PRESET_LOADOUTS[10][3][3] = {
  {{4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}},
  {{4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_SHIELD}},
  {{2, W_EMP, W_TORPEDO}, {3, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_SHIELD}},
  {{2, W_CLOAK, W_TORPEDO}, {3, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}},
  {{3, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_SHIELD}},
  {{5, W_LASER, W_GRENADE}, {5, W_LASER, W_GRENADE}, {5, W_LASER, W_GRENADE}},
  {{1, W_EMP, W_LASER}, {2, W_CLOAK, W_TORPEDO}, {3, W_TORPEDO, W_GRENADE}},
  {{3, W_TRIPLE_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TRIPLE_TORPEDO, W_SHIELD}},
  {{1, W_LASER, W_EMP}, {1, W_LASER, W_EMP}, {1, W_LASER, W_EMP}},
  {{2, W_EMP, W_AUTODESTRUCT}, {4, W_TORPEDO, W_GRENADE}, {5, W_GRENADE, W_SHIELD}},
};

__constant__ float c_SPAWN_X[7] = {
  0.0f, ARENA_MIN_X + 61.0f, ARENA_MIN_X, ARENA_MIN_X,
  ARENA_MAX_X - 61.0f, ARENA_MAX_X, ARENA_MAX_X
};
__constant__ float c_SPAWN_Y[7] = {
  0.0f, ARENA_MIN_Y, ARENA_MIN_Y, ARENA_MIN_Y + 61.0f,
  ARENA_MAX_Y - 2.0f, ARENA_MAX_Y - 2.0f, ARENA_MAX_Y - 63.0f
};
__constant__ float c_RINGS[4] = {0.20f, 0.45f, 0.72f, 0.96f};

struct Rng {
  uint32_t a;
  __device__ __forceinline__ float next() {
    a += 0x6D2B79F5u;
    uint32_t t = (a ^ (a >> 15)) * (1u | a);
    t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
    return static_cast<float>(t ^ (t >> 14)) * (1.0f / 4294967296.0f);
  }
  __device__ __forceinline__ int rand_int(int lo, int hi) {
    return lo + static_cast<int>(next() * static_cast<float>(hi - lo + 1));
  }
};

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
  return fminf(hi, fmaxf(lo, v));
}
__device__ __forceinline__ int clampi(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
__device__ __forceinline__ float quantize_twips(float px) {
  return truncf(px * 20.0f) * 0.05f;
}
__device__ __forceinline__ float flash_rotation_deg(float dx, float dy) {
  return (-180.0f * atan2f(dx, dy)) * (1.0f / PI);
}
__device__ __forceinline__ bool aabb_intersects(const AABB& a, const AABB& b) {
  return a.xmin <= b.xmax && a.xmax >= b.xmin && a.ymin <= b.ymax && a.ymax >= b.ymin;
}
__device__ __forceinline__ AABB transform_rect_to_aabb_cs(
    const AABB& rect, float x, float y, float c, float s, float scale) {
  const float x0 = rect.xmin * scale, x1 = rect.xmax * scale;
  const float y0 = rect.ymin * scale, y1 = rect.ymax * scale;
  const float gx0 = x + x0 * c - y0 * s, gy0 = y + x0 * s + y0 * c;
  const float gx1 = x + x1 * c - y0 * s, gy1 = y + x1 * s + y0 * c;
  const float gx2 = x + x0 * c - y1 * s, gy2 = y + x0 * s + y1 * c;
  const float gx3 = x + x1 * c - y1 * s, gy3 = y + x1 * s + y1 * c;
  return {
    quantize_twips(fminf(fminf(gx0, gx1), fminf(gx2, gx3))),
    quantize_twips(fmaxf(fmaxf(gx0, gx1), fmaxf(gx2, gx3))),
    quantize_twips(fminf(fminf(gy0, gy1), fminf(gy2, gy3))),
    quantize_twips(fmaxf(fmaxf(gy0, gy1), fmaxf(gy2, gy3))),
  };
}

struct Ship {
  int8_t id, team, model, arma1, arma2;
  int8_t alive, shield, cloaked, can_cloak, disabled;
  int8_t exploding_ticks, last_arma;
  float hp, max_hp, speed, x, y, prev_x, prev_y, rotation;
  float prev_dx, prev_dy, prev_hp;
};

struct State {
  int16_t round;
  int8_t outcome, cenario, n_asteroids, has_bh;
  float bh_x, bh_y;
  AABB bh_aabb;
  AABB ast_aabb[6];
  Ship ships[7];
};

struct EnvSlot {
  State st;
  int8_t team;
  int8_t opp_mode;
  Rng rng;
};

struct Move {
  float x, y, rotation, tx, ty;
  int8_t arma, present;
};

__device__ __forceinline__ void trigger_atualiza_energia(Ship& s) {
  if (!s.alive) return;
  if (!(0.0f < (s.hp / s.max_hp) * 100.0f) && s.exploding_ticks == 0) {
    s.exploding_ticks = 1;
  }
}

__device__ void resolve_turn_dev(State& st, const Move moves[7], Rng* bh_rng) {
  float dx[7], dy[7], ord_tx[7], ord_ty[7];
  int8_t ord_arma[7];
  for (int i = 0; i <= 6; ++i) {
    dx[i] = dy[i] = ord_tx[i] = ord_ty[i] = 0.0f;
    ord_arma[i] = 0;
  }
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].alive) {
      st.ships[i].prev_dx = st.ships[i].x - st.ships[i].prev_x;
      st.ships[i].prev_dy = st.ships[i].y - st.ships[i].prev_y;
      st.ships[i].prev_hp = st.ships[i].hp;
    }
  }

  struct Torpedo { int8_t shooter, active; float x, y, c, s, scale, bola_y, dano; };
  struct Granada { int8_t shooter, active, exploding_frame; uint8_t hit_mask; float x, y, c, s, bola_y, vgranada, dano; };
  struct Laser { int8_t active; float x, y, p2x, p2y, dano; };

  Torpedo torps[18]; int n_torps = 0;
  Granada grans[6]; int n_grans = 0;
  Laser lasers[7];
  for (int i = 1; i <= 6; ++i) lasers[i].active = 0;

  AABB ship_nave_rel[7], ship_centro_rel[7], ship_nave_cache[7];

  auto precompute_ship_rel = [&](int i) {
    const Ship& s = st.ships[i];
    const int m = (s.model >= 1 && s.model <= 5) ? s.model : 3;
    const ShipModelSpec ms = c_MODEL_SPECS[m];
    const float rad = s.rotation * DEG_TO_RAD;
    const float c = __cosf(rad), sn = __sinf(rad);
    auto rot_b = [&](const AABB& loc) -> AABB {
      const float x0 = loc.xmin, x1 = loc.xmax, y0 = loc.ymin, y1 = loc.ymax;
      const float gx0 = NAVE_OFF_TX + x0 * c - y0 * sn, gy0 = NAVE_OFF_TY + x0 * sn + y0 * c;
      const float gx1 = NAVE_OFF_TX + x1 * c - y0 * sn, gy1 = NAVE_OFF_TY + x1 * sn + y0 * c;
      const float gx2 = NAVE_OFF_TX + x0 * c - y1 * sn, gy2 = NAVE_OFF_TY + x0 * sn + y1 * c;
      const float gx3 = NAVE_OFF_TX + x1 * c - y1 * sn, gy3 = NAVE_OFF_TY + x1 * sn + y1 * c;
      return {
        fminf(fminf(gx0, gx1), fminf(gx2, gx3)), fmaxf(fmaxf(gx0, gx1), fmaxf(gx2, gx3)),
        fminf(fminf(gy0, gy1), fminf(gy2, gy3)), fmaxf(fmaxf(gy0, gy1), fmaxf(gy2, gy3))
      };
    };
    ship_nave_rel[i] = rot_b({
      fminf(ms.bounds.xmin, CENTRO_MIN), fmaxf(ms.bounds.xmax, CENTRO_MAX),
      fminf(ms.bounds.ymin, CENTRO_MIN + ms.centro_ty), fmaxf(ms.bounds.ymax, CENTRO_MAX + ms.centro_ty)
    });
    ship_centro_rel[i] = rot_b({
      CENTRO_MIN, CENTRO_MAX, CENTRO_MIN + ms.centro_ty, CENTRO_MAX + ms.centro_ty
    });
    ship_nave_cache[i] = {
      quantize_twips(s.x + ship_nave_rel[i].xmin), quantize_twips(s.x + ship_nave_rel[i].xmax),
      quantize_twips(s.y + ship_nave_rel[i].ymin), quantize_twips(s.y + ship_nave_rel[i].ymax)
    };
  };

  auto update_ship_nave = [&](int i) {
    const Ship& s = st.ships[i];
    const AABB& r = ship_nave_rel[i];
    ship_nave_cache[i] = {
      quantize_twips(s.x + r.xmin), quantize_twips(s.x + r.xmax),
      quantize_twips(s.y + r.ymin), quantize_twips(s.y + r.ymax)
    };
  };

  auto fast_ship_centro = [&](int i) -> AABB {
    const Ship& s = st.ships[i];
    const AABB& r = ship_centro_rel[i];
    return {
      quantize_twips(s.x + r.xmin), quantize_twips(s.x + r.xmax),
      quantize_twips(s.y + r.ymin), quantize_twips(s.y + r.ymax)
    };
  };

  auto advance_exp = [&]() {
    for (int i = 1; i <= 6; ++i) {
      Ship& s = st.ships[i];
      if (!s.alive || s.exploding_ticks == 0) continue;
      if (++s.exploding_ticks >= 6) {
        s.alive = 0;
        if (s.hp < 0.0f) s.hp = 0.0f;
        lasers[i].active = 0;
      }
    }
  };

  for (int i = 1; i <= 6; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    s.prev_x = s.x; s.prev_y = s.y; s.disabled = 0;
    const Move& m = moves[i];
    if (!m.present) {
      s.shield = 0; s.cloaked = 0; ord_arma[i] = W_NONE;
      precompute_ship_rel(i);
      continue;
    }
    s.rotation = m.rotation;
    s.cloaked = (m.arma == W_CLOAK && s.can_cloak) ? 1 : 0;
    s.can_cloak = s.cloaked ? 0 : 1;
    dx[i] = m.x - s.x; dy[i] = m.y - s.y;
    ord_arma[i] = m.arma; ord_tx[i] = m.tx; ord_ty[i] = m.ty;
    precompute_ship_rel(i);
  }

  for (int i = 1; i <= 6; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    if (ord_arma[i] == W_TORPEDO) {
      const float rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      const float rad = rot * DEG_TO_RAD;
      torps[n_torps++] = {(int8_t)i, 1, s.x, s.y, __cosf(rad), __sinf(rad), 1.0f, 0.0f, DANOTORPEDO};
    } else if (ord_arma[i] == W_GRENADE) {
      const float rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      const float rad = rot * DEG_TO_RAD;
      const float d = hypotf(ord_tx[i] - s.x, ord_ty[i] - s.y);
      grans[n_grans++] = {(int8_t)i, 1, 0, 0, s.x, s.y, __cosf(rad), __sinf(rad), 0.0f, d * (1.0f / SIM_STEPS), DANOGRANADA};
    } else if (ord_arma[i] == W_TRIPLE_TORPEDO) {
      const float br = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      for (int j = 0; j < 3; ++j) {
        const float rot = -30.0f + 30.0f * j + br;
        const float rad = rot * DEG_TO_RAD;
        torps[n_torps++] = {(int8_t)i, 1, s.x, s.y, __cosf(rad), __sinf(rad), TRIPLE_SCALE, 0.0f, DANOTORPEDO * (1.0f / 3.0f)};
      }
    } else if (ord_arma[i] == W_SHIELD) {
      s.shield = 1;
    }
  }

  auto step_grans = [&]() {
    for (int g = 0; g < n_grans; ++g) {
      Granada& gran = grans[g];
      if (!gran.active) continue;
      gran.bola_y = quantize_twips(gran.bola_y + gran.vgranada);
      AABB lb = {-3.05f, 3.05f, -3.05f, 3.05f};
      if (gran.exploding_frame >= 2) {
        if (gran.exploding_frame >= 13) { gran.active = 0; continue; }
        const float sc = c_GRAN_EXP_SCALES[min(10, (int)gran.exploding_frame - 2)];
        lb = {-24.8f * sc, 24.65f * sc, -24.65f * sc, 24.75f * sc};
      }
      const AABB ga = transform_rect_to_aabb_cs(
        {lb.xmin, lb.xmax, lb.ymin + gran.bola_y, lb.ymax + gran.bola_y},
        gran.x, gran.y, gran.c, gran.s, 1.0f);
      for (int j = 1; j <= 6; ++j) {
        if (j == gran.shooter || !st.ships[j].alive || (gran.hit_mask & (1u << j))) continue;
        if (aabb_intersects(ga, ship_nave_cache[j])) {
          gran.hit_mask |= (1u << j);
          if (gran.exploding_frame == 0) gran.exploding_frame = 2;
          st.ships[j].hp -= gran.dano * (st.ships[j].shield ? 0.5f : 1.0f);
          trigger_atualiza_energia(st.ships[j]);
        }
      }
      if (gran.exploding_frame >= 2 && ++gran.exploding_frame >= 13) gran.active = 0;
    }
  };

  auto step_torps = [&]() {
    for (int t = 0; t < n_torps; ++t) {
      Torpedo& torp = torps[t];
      if (!torp.active) continue;
      torp.bola_y = quantize_twips(torp.bola_y + VTORPEDO);
      const AABB ta = transform_rect_to_aabb_cs(
        {TORP_BOLA_MIN, TORP_BOLA_MAX, TORP_BOLA_MIN + torp.bola_y, TORP_BOLA_MAX + torp.bola_y},
        torp.x, torp.y, torp.c, torp.s, torp.scale);
      if (ta.xmin > ARENA_MAX_X + 250.0f || ta.xmax < ARENA_MIN_X - 250.0f ||
          ta.ymin > ARENA_MAX_Y + 250.0f || ta.ymax < ARENA_MIN_Y - 250.0f) {
        torp.active = 0; continue;
      }
      bool hit = false;
      for (int j = 1; j <= 6; ++j) {
        if (j == torp.shooter || !st.ships[j].alive) continue;
        if (aabb_intersects(ta, ship_nave_cache[j])) {
          st.ships[j].hp -= torp.dano * (st.ships[j].shield ? 0.5f : 1.0f);
          trigger_atualiza_energia(st.ships[j]);
          torp.active = 0; hit = true; break;
        }
      }
      if (!hit && st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) {
          if (aabb_intersects(ta, st.ast_aabb[k])) { torp.active = 0; break; }
        }
      }
    }
  };

  for (int step = 1; step <= MOVEMENT_FRAMES; ++step) {
    if (step == LASER_START_STEP) {
      for (int i = 1; i <= 6; ++i) {
        if (st.ships[i].alive && ord_arma[i] == W_LASER) {
          lasers[i] = {1, st.ships[i].x, st.ships[i].y, ord_tx[i], ord_ty[i], DANOLASER};
        }
      }
    }
    if (step == LASER_END_STEP + 1) {
      for (int i = 1; i <= 6; ++i) lasers[i].active = 0;
    }
    step_torps();
    step_grans();
    for (int i = 1; i <= 6; ++i) {
      if (!lasers[i].active || !st.ships[i].alive) continue;
      lasers[i].x = st.ships[i].x; lasers[i].y = st.ships[i].y;
      const float lrad = flash_rotation_deg(lasers[i].p2x - lasers[i].x, lasers[i].p2y - lasers[i].y) * DEG_TO_RAD;
      const float lc = __cosf(lrad), ls = __sinf(lrad);
      for (int j = 1; j <= 6; ++j) {
        if (j == i || !st.ships[j].alive) continue;
        const AABB& ta = ship_nave_cache[j];
        for (int g = 0; g < 23; ++g) {
          const float ty = c_LASER_GAMBI_TY[g];
          if (aabb_intersects(transform_rect_to_aabb_cs({-1.0f, 1.0f, ty - 1.0f, ty + 1.0f}, lasers[i].x, lasers[i].y, lc, ls, 1.0f), ta)) {
            st.ships[j].hp -= lasers[i].dano * (st.ships[j].shield ? 0.5f : 1.0f);
            trigger_atualiza_energia(st.ships[j]);
            break;
          }
        }
      }
    }
    for (int i = 1; i <= 6; ++i) {
      Ship& si = st.ships[i];
      if (!si.alive) continue;
      si.x = quantize_twips(si.x + dx[i] * (1.0f / SIM_STEPS));
      si.y = quantize_twips(si.y + dy[i] * (1.0f / SIM_STEPS));
      update_ship_nave(i);
      const AABB ci = fast_ship_centro(i);
      for (int j = 1; j <= 6; ++j) {
        if (i == j || !st.ships[j].alive) continue;
        if (aabb_intersects(ci, ship_nave_cache[j])) {
          si.hp -= st.ships[j].max_hp * 0.01f; trigger_atualiza_energia(si);
          st.ships[j].hp -= si.max_hp * 0.01f; trigger_atualiza_energia(st.ships[j]);
        }
      }
      if (st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) {
          if (aabb_intersects(ci, st.ast_aabb[k])) {
            si.hp -= DANOASTEROIDE; trigger_atualiza_energia(si);
          }
        }
      }
      if (st.cenario == 2 && st.has_bh && aabb_intersects(ci, st.bh_aabb)) {
        if (bh_rng) {
          si.x = rintf(ARENA_MIN_X + 30.0f + bh_rng->next() * (ARENA_WIDTH - 60.0f));
          si.y = rintf(ARENA_MIN_Y + 30.0f + bh_rng->next() * (ARENA_HEIGHT - 60.0f));
        } else {
          si.x = ARENA_MIN_X + ARENA_WIDTH * 0.5f;
          si.y = ARENA_MIN_Y + ARENA_HEIGHT * 0.5f;
        }
        dx[i] = 0.0f; dy[i] = 0.0f;
        update_ship_nave(i);
      }
    }
    advance_exp();
  }

  struct Burst { int8_t frame; float x, y, dano; };
  Burst ads[6]; int n_ads = 0;
  Burst emps[6]; int n_emps = 0;
  for (int i = 1; i <= 6; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    if (ord_arma[i] == W_SHIELD) s.shield = 0;
    else if (ord_arma[i] == W_AUTODESTRUCT) {
      ads[n_ads++] = {2, s.x, s.y, DANOAUTODESTRUCT};
      s.hp = 0.0f; s.alive = 0;
    } else if (ord_arma[i] == W_EMP) {
      emps[n_emps++] = {2, s.x, s.y, 0.0f};
    } else if (ord_arma[i] == W_GRENADE) {
      for (int g = 0; g < n_grans; ++g) {
        if (grans[g].shooter == i && grans[g].active && grans[g].exploding_frame == 0)
          grans[g].exploding_frame = 2;
      }
    }
  }
  for (int i = 1; i <= 6; ++i) {
    if (!st.ships[i].alive) continue;
    const AABB ci = fast_ship_centro(i);
    for (int j = 1; j <= 6; ++j) {
      if (i == j || !st.ships[j].alive) continue;
      if (aabb_intersects(ci, ship_nave_cache[j])) {
        const float d = st.ships[j].shield ? 0.5f : 1.0f;
        st.ships[i].hp -= st.ships[j].max_hp * d; trigger_atualiza_energia(st.ships[i]);
        st.ships[j].hp -= st.ships[i].max_hp * d; trigger_atualiza_energia(st.ships[j]);
      }
    }
  }
  for (int pt = 0; pt < POST_TURN_TICKS; ++pt) {
    for (int e = 0; e < n_emps; ++e) {
      if (emps[e].frame++ == 2) {
        const AABB eb = {emps[e].x - 50.5f, emps[e].x + 69.65f, emps[e].y - 61.2f, emps[e].y + 58.95f};
        for (int j = 1; j <= 6; ++j) {
          if (st.ships[j].alive && aabb_intersects(eb, ship_nave_cache[j])) st.ships[j].disabled = 1;
        }
      }
    }
    for (int a = 0; a < n_ads; ++a) {
      if (ads[a].frame++ == 6) {
        const AABB ab = {ads[a].x - 48.5f, ads[a].x + 48.5f, ads[a].y - 48.5f, ads[a].y + 48.5f};
        for (int j = 1; j <= 6; ++j) {
          if (st.ships[j].alive && aabb_intersects(ab, ship_nave_cache[j])) {
            st.ships[j].hp -= ads[a].dano; trigger_atualiza_energia(st.ships[j]);
          }
        }
      }
    }
    step_torps(); step_grans(); advance_exp();
    if (pt >= 6) {
      bool any_act = false;
      for (int t = 0; t < n_torps; ++t) if (torps[t].active) { any_act = true; break; }
      if (!any_act) for (int g = 0; g < n_grans; ++g) if (grans[g].active) { any_act = true; break; }
      if (!any_act) for (int i = 1; i <= 6; ++i) if (st.ships[i].alive && st.ships[i].exploding_ticks > 0) { any_act = true; break; }
      if (!any_act) break;
    }
  }
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].alive && st.ships[i].exploding_ticks > 0) {
      st.ships[i].alive = 0;
      if (st.ships[i].hp < 0.0f) st.ships[i].hp = 0.0f;
    }
    if (st.ships[i].alive) st.ships[i].last_arma = ord_arma[i];
  }

  // checaGameOver() fiel ao frame_145 de thorvarium2.swf: mortas2 conta 3..6 (inclui nave 3!)
  int m1 = 0, m2 = 0;
  for (int i = 1; i <= 3; ++i) if (!st.ships[i].alive) m1++;
  for (int i = 3; i <= 6; ++i) if (!st.ships[i].alive) m2++;
  if (m1 >= 3 && m2 >= 3) st.outcome = 3;
  else if (m1 >= 3) st.outcome = 2;
  else if (m2 >= 3) st.outcome = 1;
  else { st.outcome = 0; st.round += 1; }
}

__device__ void reset_env_slot_dev(EnvSlot& slot, uint32_t seed, int opp_mode, int team) {
  slot.rng.a = seed ? seed : 1u;
  slot.team = (int8_t)team;
  slot.opp_mode = (int8_t)opp_mode;
  State& st = slot.st;
  st.round = 1;
  st.outcome = 0;
  st.n_asteroids = 0;
  st.has_bh = 0;
  st.bh_x = st.bh_y = 0.0f;
  const float sc_u = slot.rng.next();
  st.cenario = (sc_u < 0.33f) ? 0 : ((sc_u < 0.67f) ? 1 : 2);
  if (st.cenario == 1) {
    st.n_asteroids = (int8_t)slot.rng.rand_int(2, 5);
    for (int k = 0; k < st.n_asteroids; ++k) {
      const float ax = (float)slot.rng.rand_int(110, 520);
      const float ay = (float)slot.rng.rand_int(100, 390);
      const int fr = slot.rng.rand_int(1, 5);
      const AstFrameSpec af = c_AST_FRAMES[fr];
      st.ast_aabb[k] = {ax + af.tx, ax + af.tx + 95.5f * af.sx, ay + af.ty, ay + af.ty + 71.6f * af.sy};
    }
  } else if (st.cenario == 2) {
    st.has_bh = 1;
    st.bh_x = (float)slot.rng.rand_int(145, 465);
    st.bh_y = (float)slot.rng.rand_int(105, 355);
    st.bh_aabb = {st.bh_x + 4.000259f, st.bh_x + 64.000015f, st.bh_y + 4.000259f, st.bh_y + 64.000183f};
  }
  auto pick_loadout = [&](bool allow_m5_bias) -> int {
    if (allow_m5_bias && slot.rng.next() < 0.35f) return 5;
    return (slot.rng.next() < 0.78f) ? slot.rng.rand_int(0, 5) : slot.rng.rand_int(6, 9);
  };
  const int l1 = pick_loadout(false);
  const int l2 = pick_loadout(opp_mode >= 3);
  for (int i = 1; i <= 6; ++i) {
    const int tm = (i <= 3) ? 1 : 2;
    const int idx = (i - 1) % 3;
    const int lid = (tm == 1) ? l1 : l2;
    const int m = c_PRESET_LOADOUTS[lid][idx][0];
    Ship& s = st.ships[i];
    s.id = (int8_t)i; s.team = (int8_t)tm; s.model = (int8_t)m;
    s.arma1 = (int8_t)c_PRESET_LOADOUTS[lid][idx][1];
    s.arma2 = (int8_t)c_PRESET_LOADOUTS[lid][idx][2];
    s.hp = s.max_hp = s.prev_hp = c_MODEL_SPECS[m].max_hp;
    s.speed = c_MODEL_SPECS[m].speed;
    s.x = s.prev_x = c_SPAWN_X[i];
    s.y = s.prev_y = c_SPAWN_Y[i];
    s.rotation = (tm == 1) ? 315.0f : 135.0f;
    s.alive = 1; s.shield = 0; s.cloaked = 0; s.can_cloak = 1; s.disabled = 0;
    s.exploding_ticks = 0; s.last_arma = W_NONE;
    s.prev_dx = s.prev_dy = 0.0f;
  }
}

__device__ void write_obs_12x20_dev(const State& st, int team, float* out) {
  for (int i = 0; i < OBS_FLAT; ++i) out[i] = 0.0f;
  const float flip = (team == 2) ? -1.0f : 1.0f;
  const float cx = ARENA_MIN_X + ARENA_WIDTH * 0.5f;
  const float cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5f;
  const float inv_hw = 1.0f / (ARENA_WIDTH * 0.5f);
  const float inv_hh = 1.0f / (ARENA_HEIGHT * 0.5f);
  const float r_norm = fminf(1.0f, st.round * (1.0f / 30.0f));
  const int own_base = (team == 1) ? 1 : 4;
  const int opp_base = (team == 1) ? 4 : 1;

  auto write_ship = [&](int tok, const Ship& s, bool is_enemy) {
    if (!s.alive) return;
    float* p = out + tok * OBS_FEAT_DIM;
    const float sx = (is_enemy && s.cloaked) ? s.prev_x : s.x;
    const float sy = (is_enemy && s.cloaked) ? s.prev_y : s.y;
    const float inv_mhp = 1.0f / fmaxf(1.0f, s.max_hp);
    p[0] = 1.0f;
    p[1] = is_enemy ? -1.0f : 1.0f;
    p[2] = fmaxf(0.0f, s.hp) * inv_mhp;
    p[3] = ((sx - cx) * inv_hw) * flip;
    p[4] = ((sy - cy) * inv_hh) * flip;
    p[5] = ((sx - s.prev_x) * (1.0f / 360.0f)) * flip;
    p[6] = ((sy - s.prev_y) * (1.0f / 360.0f)) * flip;
    p[7] = s.speed * (1.0f / 360.0f);
    p[8] = s.disabled ? 1.0f : 0.0f;
    p[9] = is_enemy ? (s.cloaked ? 1.0f : 0.0f) : (s.can_cloak ? 1.0f : 0.0f);
    p[10] = (s.arma1 == W_LASER || s.arma2 == W_LASER) ? 1.0f : 0.0f;
    p[11] = (s.arma1 == W_TORPEDO || s.arma2 == W_TORPEDO || s.arma1 == W_TRIPLE_TORPEDO || s.arma2 == W_TRIPLE_TORPEDO) ? 1.0f : 0.0f;
    p[12] = (s.arma1 == W_GRENADE || s.arma2 == W_GRENADE) ? 1.0f : 0.0f;
    p[13] = (s.arma1 == W_EMP || s.arma2 == W_EMP) ? 1.0f : 0.0f;
    p[14] = (s.arma1 == W_SHIELD || s.arma2 == W_SHIELD) ? 1.0f : 0.0f;
    p[15] = r_norm;
    p[16] = (s.prev_dx * (1.0f / 360.0f)) * flip;
    p[17] = (s.prev_dy * (1.0f / 360.0f)) * flip;
    p[18] = s.last_arma * 0.125f;
    p[19] = (s.hp - s.prev_hp) * inv_mhp;
  };

  for (int i = 0; i < 3; ++i) {
    write_ship(i, st.ships[own_base + i], false);
    write_ship(3 + i, st.ships[opp_base + i], true);
  }
  if (st.cenario == 1) {
    for (int k = 1; k < st.n_asteroids && k <= 5; ++k) {
      float* p = out + (6 + (k - 1)) * OBS_FEAT_DIM;
      const float ax = (st.ast_aabb[k].xmin + st.ast_aabb[k].xmax) * 0.5f;
      const float ay = (st.ast_aabb[k].ymin + st.ast_aabb[k].ymax) * 0.5f;
      p[0] = 1.0f; p[1] = 0.0f;
      p[3] = ((ax - cx) * inv_hw) * flip;
      p[4] = ((ay - cy) * inv_hh) * flip;
      p[15] = r_norm;
    }
  } else if (st.cenario == 2 && st.has_bh) {
    float* p = out + 11 * OBS_FEAT_DIM;
    const float bx = (st.bh_aabb.xmin + st.bh_aabb.xmax) * 0.5f;
    const float by = (st.bh_aabb.ymin + st.bh_aabb.ymax) * 0.5f;
    p[0] = 1.0f; p[1] = 0.5f;
    p[3] = ((bx - cx) * inv_hw) * flip;
    p[4] = ((by - cy) * inv_hh) * flip;
    p[15] = r_norm;
  }
}

__device__ void build_bot_opponent_moves_dev(
    const State& st, int opp_team, int mode, Rng& rng, Move out[7]) {
  const int base = (opp_team == 1) ? 1 : 4;
  const int tgt_base = (opp_team == 1) ? 4 : 1;
  const float jitter = (mode == 0) ? 85.0f : (mode == 1) ? 35.0f : (mode == 2) ? 4.0f : 1.5f;
  const float lead = (mode == 0) ? 0.0f : (mode == 1) ? 0.08f : (mode == 2) ? 0.16f : 0.25f;

  int focus = -1; float best_hp = 1e18f;
  for (int e = 0; e < 3; ++e) {
    const Ship& es = st.ships[tgt_base + e];
    if (es.alive && es.hp < best_hp) { best_hp = es.hp; focus = tgt_base + e; }
  }

  for (int k = 0; k < 3; ++k) {
    const int sid = base + k;
    const Ship& s = st.ships[sid];
    if (!s.alive) { out[sid].present = 0; continue; }
    if (s.disabled || focus < 0) {
      out[sid] = {rintf(s.x), rintf(s.y), rintf(s.rotation), rintf(s.x), rintf(s.y), W_NONE, 1};
      continue;
    }
    int tid = focus;
    if (mode < 2) {
      float md = 1e18f;
      for (int e = 0; e < 3; ++e) {
        const Ship& es = st.ships[tgt_base + e];
        if (!es.alive) continue;
        const float d = hypotf(es.x - s.x, es.y - s.y);
        if (d < md) { md = d; tid = tgt_base + e; }
      }
    }
    const Ship& es = st.ships[tid];
    const float ang = atan2f(es.y - s.y, es.x - s.x);
    const float strafe = (mode == 0) ? (ang + (rng.next() - 0.5f) * 2.4f)
                                     : (ang + ((rng.next() < 0.5f ? 1.0f : -1.0f) * 1.15f));
    const float step = s.speed * ((mode == 0) ? 0.65f : 0.85f);
    const float nx = clampf(rintf(s.x + __cosf(strafe) * step), ARENA_MIN_X + 18.0f, ARENA_MAX_X - 18.0f);
    const float ny = clampf(rintf(s.y + __sinf(strafe) * step), ARENA_MIN_Y + 18.0f, ARENA_MAX_Y - 18.0f);
    const float tx = clampf(rintf(es.x + (es.x - es.prev_x) * lead + (rng.next() - 0.5f) * 2.0f * jitter), ARENA_MIN_X, ARENA_MAX_X);
    const float ty = clampf(rintf(es.y + (es.y - es.prev_y) * lead + (rng.next() - 0.5f) * 2.0f * jitter), ARENA_MIN_Y, ARENA_MAX_Y);
    int8_t arma = (s.arma1 == W_TORPEDO || s.arma2 == W_TORPEDO) ? W_TORPEDO : s.arma1;
    if (mode >= 3) {
      const bool has_gren = (s.arma1 == W_GRENADE || s.arma2 == W_GRENADE);
      const bool has_emp = (s.arma1 == W_EMP || s.arma2 == W_EMP);
      const float dist_end = hypotf(es.x - nx, es.y - ny);
      if (has_emp && dist_end < 65.0f) arma = W_EMP;
      else if (has_gren && (st.cenario == 1 || arma != W_TORPEDO)) arma = W_GRENADE;
    } else if (mode == 0 && rng.next() < 0.5f) {
      arma = s.arma2;
    }
    if (arma == W_CLOAK && !s.can_cloak) arma = (s.arma1 == W_CLOAK) ? s.arma2 : s.arma1;
    out[sid] = {nx, ny, rintf(flash_rotation_deg(tx - nx, ty - ny)), tx, ty, arma, 1};
  }
}

__device__ void decode_agent_actions_dev(
    const State& st, int team, const int32_t* act_12, Move out[7]) {
  const float flip = (team == 2) ? -1.0f : 1.0f;
  const int base = (team == 1) ? 1 : 4;
  const int opp_base = (team == 1) ? 4 : 1;

  int fallback_opp = -1;
  for (int e = 0; e < 3; ++e) {
    if (st.ships[opp_base + e].alive) { fallback_opp = opp_base + e; break; }
  }

  for (int k = 0; k < 3; ++k) {
    const int sid = base + k;
    const Ship& s = st.ships[sid];
    if (!s.alive) { out[sid].present = 0; continue; }
    if (s.disabled || fallback_opp < 0) {
      out[sid] = {rintf(s.x), rintf(s.y), rintf(s.rotation), rintf(s.x), rintf(s.y), W_NONE, 1};
      continue;
    }
    const int bin = clampi(act_12[k * 4 + 0], 0, 63);
    const int ti  = clampi(act_12[k * 4 + 1], 0, 2);
    const int ws  = clampi(act_12[k * 4 + 2], 0, 1);
    const int am  = clampi(act_12[k * 4 + 3], 0, 8);

    const float rad = c_RINGS[bin >> 4];
    const float ang = ((bin & 15) * (1.0f / 16.0f)) * 2.0f * PI;
    float nx = clampf(s.x + __cosf(ang) * rad * flip * s.speed, ARENA_MIN_X, ARENA_MAX_X);
    float ny = clampf(s.y + __sinf(ang) * rad * flip * s.speed, ARENA_MIN_Y, ARENA_MAX_Y);
    const float d = hypotf(nx - s.x, ny - s.y);
    if (d > s.speed && d > 1e-6f) {
      nx = clampf(s.x + (nx - s.x) * (s.speed / d), ARENA_MIN_X, ARENA_MAX_X);
      ny = clampf(s.y + (ny - s.y) * (s.speed / d), ARENA_MIN_Y, ARENA_MAX_Y);
    }
    nx = rintf(nx); ny = rintf(ny);

    const int tid = st.ships[opp_base + ti].alive ? (opp_base + ti) : fallback_opp;
    const Ship& tgt = st.ships[tid];
    const float ex = tgt.cloaked ? tgt.prev_x : tgt.x;
    const float ey = tgt.cloaked ? tgt.prev_y : tgt.y;
    const float vx = ex - tgt.prev_x;
    const float vy = ey - tgt.prev_y;

    float aim_x = ex, aim_y = ey;
    if (am == 1) { aim_x = ex + vx * 0.25f; aim_y = ey + vy * 0.25f; }
    else if (am == 2) { aim_x = ex + vx * 0.55f; aim_y = ey + vy * 0.55f; }
    else if (am == 3) { aim_x = ex + vx * 0.90f; aim_y = ey + vy * 0.90f; }
    else if (am >= 4) {
      const float los_x = ex - s.x, los_y = ey - s.y;
      const float los_d = fmaxf(1.0f, hypotf(los_x, los_y));
      const float ux = los_x / los_d, uy = los_y / los_d;
      const float px = -uy, py = ux;
      if (am == 4) { aim_x = ex + px * 45.0f; aim_y = ey + py * 45.0f; }
      else if (am == 5) { aim_x = ex - px * 45.0f; aim_y = ey - py * 45.0f; }
      else if (am == 6) { aim_x = ex + px * 95.0f; aim_y = ey + py * 95.0f; }
      else if (am == 7) { aim_x = ex - px * 95.0f; aim_y = ey - py * 95.0f; }
      else { aim_x = ex - ux * 45.0f; aim_y = ey - uy * 45.0f; }
    }
    const float tx = clampf(rintf(aim_x), ARENA_MIN_X, ARENA_MAX_X);
    const float ty = clampf(rintf(aim_y), ARENA_MIN_Y, ARENA_MAX_Y);

    int8_t arma = (ws == 0) ? s.arma1 : s.arma2;
    if (arma == W_CLOAK && !s.can_cloak) arma = (ws == 0) ? s.arma2 : s.arma1;
    out[sid] = {nx, ny, rintf(flash_rotation_deg(tx - nx, ty - ny)), tx, ty, arma, 1};
  }
}

// --- 80-dim NNUE/FastPolicy feature extractor (aligned with C++ extract_features_v3) ---
static constexpr int FAST_FEAT_DIM = 116;
static constexpr int FAST_POL_HIDDEN = 64;
static constexpr int FAST_POL_OUT = 24; // 3 ships x (dx_n, dy_n, tgt0, tgt1, tgt2, lead_x_n, lead_y_n, weapon_logit)
static constexpr int FAST_POL_PARAMS =
    FAST_FEAT_DIM * FAST_POL_HIDDEN + FAST_POL_HIDDEN +
    FAST_POL_HIDDEN * FAST_POL_OUT + FAST_POL_OUT; // 9,048 floats = 36.2 KB (fits in 48 KB SMEM!)

__constant__ float c_COS12[12] = {
  1.0f, 0.86602540f, 0.5f, 0.0f, -0.5f, -0.86602540f,
  -1.0f, -0.86602540f, -0.5f, 0.0f, 0.5f, 0.86602540f
};
__constant__ float c_SIN12[12] = {
  0.0f, 0.5f, 0.86602540f, 1.0f, 0.86602540f, 0.5f,
  0.0f, -0.5f, -0.86602540f, -1.0f, -0.86602540f, -0.5f
};

__device__ __forceinline__ float fast_tanh_dev(float x) {
  x = clampf(x, -3.0f, 3.0f);
  const float x2 = x * x;
  return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

__device__ __forceinline__ bool segment_hits_aabb_pad_dev(
    float x0, float y0, float x1, float y1, const AABB& b, float pad) {
  const float xmin = b.xmin - pad, xmax = b.xmax + pad;
  const float ymin = b.ymin - pad, ymax = b.ymax + pad;
  const float dx = x1 - x0, dy = y1 - y0;
  float t0 = 0.0f, t1 = 1.0f;
  auto clip = [&](float p, float q) -> bool {
    if (fabsf(p) < 1e-7f) return q >= 0.0f;
    const float t = q / p;
    if (p < 0.0f) {
      if (t > t1) return false;
      if (t > t0) t0 = t;
    } else {
      if (t < t0) return false;
      if (t < t1) t1 = t;
    }
    return true;
  };
  if (!clip(-dx, x0 - xmin)) return false;
  if (!clip(dx, xmax - x0)) return false;
  if (!clip(-dy, y0 - ymin)) return false;
  if (!clip(dy, ymax - y0)) return false;
  return t0 <= t1;
}

__device__ void extract_features_116_dev(const State& st, int team, float out[116]) {
  for (int i = 0; i < 116; ++i) out[i] = 0.0f;
  const float flip = (team == 2) ? -1.0f : 1.0f;
  const float cx = ARENA_MIN_X + ARENA_WIDTH * 0.5f;
  const float cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5f;
  const float inv_hw = 1.0f / (ARENA_WIDTH * 0.5f);
  const float inv_hh = 1.0f / (ARENA_HEIGHT * 0.5f);

  // Sort own/opp ships by HP desc (3 elements -> 3-element sorting network!)
  int own_idx[3], opp_idx[3];
  int no = 0, ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own_idx[no++] = i;
    else opp_idx[ne++] = i;
  }
  auto key_hp = [&](int id) -> float { return st.ships[id].alive ? st.ships[id].hp : -1.0f; };
  auto sort3 = [&](int a[3]) {
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
    if (key_hp(a[1]) < key_hp(a[2])) { int t = a[1]; a[1] = a[2]; a[2] = t; }
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
  };
  sort3(own_idx);
  sort3(opp_idx);

  int own_alive = 0, opp_alive = 0, low_opp = 0, own_dis = 0, opp_dis = 0;
  float own_hp = 0.0f, opp_hp = 0.0f, own_spd = 0.0f, opp_spd = 0.0f;
  float own_cdist = 0.0f, opp_cdist = 0.0f;
  for (int i = 0; i < 3; ++i) {
    const Ship& s = st.ships[own_idx[i]];
    if (s.alive) {
      own_alive++; own_hp += fmaxf(0.0f, s.hp); own_spd += s.speed;
      if (s.disabled) own_dis++;
      own_cdist += hypotf(s.x - cx, s.y - cy);
    }
    const Ship& e = st.ships[opp_idx[i]];
    if (e.alive) {
      opp_alive++; opp_hp += fmaxf(0.0f, e.hp); opp_spd += e.speed;
      if (e.hp <= e.max_hp * 0.35f) low_opp++;
      if (e.disabled) opp_dis++;
      opp_cdist += hypotf(e.x - cx, e.y - cy);
    }
  }

  out[0] = own_alive * (1.0f / 3.0f);
  out[1] = opp_alive * (1.0f / 3.0f);
  out[2] = own_hp * (1.0f / 3600.0f);
  out[3] = opp_hp * (1.0f / 3600.0f);
  out[4] = (own_hp - opp_hp) * (1.0f / 3600.0f);
  out[5] = fminf(1.0f, st.round * (1.0f / 30.0f));
  out[6] = (st.cenario == 1) ? 1.0f : 0.0f;
  out[7] = (st.cenario == 2) ? 1.0f : 0.0f;

  auto has_w = [](const Ship& s, int w) { return s.arma1 == w || s.arma2 == w; };
  auto write_s = [&](int off, const Ship& s, bool is_enemy) {
    if (!s.alive) return;
    const float sx = (is_enemy && s.cloaked) ? s.prev_x : s.x;
    const float sy = (is_enemy && s.cloaked) ? s.prev_y : s.y;
    out[off] = 1.0f;
    out[off + 1] = fmaxf(0.0f, s.hp) / fmaxf(1.0f, s.max_hp);
    out[off + 2] = ((sx - cx) * inv_hw) * flip;
    out[off + 3] = ((sy - cy) * inv_hh) * flip;
    out[off + 4] = s.disabled ? 1.0f : 0.0f;
    out[off + 5] = is_enemy ? (s.cloaked ? 1.0f : 0.0f) : (s.can_cloak ? 1.0f : 0.0f);
    out[off + 6] = has_w(s, W_LASER) ? 1.0f : 0.0f;
    out[off + 7] = (has_w(s, W_TORPEDO) || has_w(s, W_TRIPLE_TORPEDO)) ? 1.0f : 0.0f;
    out[off + 8] = has_w(s, W_GRENADE) ? 1.0f : 0.0f;
    out[off + 9] = (has_w(s, W_EMP) || has_w(s, W_SHIELD)) ? 1.0f : 0.0f;
  };
  for (int i = 0; i < 3; ++i) {
    write_s(8 + i * 10, st.ships[own_idx[i]], false);
    write_s(38 + i * 10, st.ships[opp_idx[i]], true);
  }

  float min_d = 900.0f, sum_d = 0.0f;
  int pair_cnt = 0, emp_in_range = 0;
  for (int i = 0; i < 3; ++i) {
    const Ship& s = st.ships[own_idx[i]];
    if (!s.alive) continue;
    for (int j = 0; j < 3; ++j) {
      const Ship& e = st.ships[opp_idx[j]];
      if (!e.alive) continue;
      const float bx = e.cloaked ? e.prev_x : e.x;
      const float by = e.cloaked ? e.prev_y : e.y;
      const float d = hypotf(bx - s.x, by - s.y);
      if (d < min_d) min_d = d;
      sum_d += d;
      pair_cnt++;
      if (has_w(s, W_EMP) && d <= s.speed + 55.0f) emp_in_range++;
    }
  }
  float own_spread = 0.0f, opp_spread = 0.0f;
  int own_p = 0, opp_p = 0;
  for (int i = 0; i < 3; ++i) if (st.ships[own_idx[i]].alive)
    for (int j = i + 1; j < 3; ++j) if (st.ships[own_idx[j]].alive) {
      own_spread += hypotf(st.ships[own_idx[i]].x - st.ships[own_idx[j]].x,
                           st.ships[own_idx[i]].y - st.ships[own_idx[j]].y);
      own_p++;
    }
  for (int i = 0; i < 3; ++i) if (st.ships[opp_idx[i]].alive)
    for (int j = i + 1; j < 3; ++j) if (st.ships[opp_idx[j]].alive) {
      opp_spread += hypotf(st.ships[opp_idx[i]].x - st.ships[opp_idx[j]].x,
                           st.ships[opp_idx[i]].y - st.ships[opp_idx[j]].y);
      opp_p++;
    }
  out[68] = fminf(1.0f, min_d * (1.0f / 750.0f));
  out[69] = pair_cnt > 0 ? fminf(1.0f, (sum_d / pair_cnt) * (1.0f / 750.0f)) : 1.0f;
  out[70] = own_p > 0 ? fminf(1.0f, (own_spread / own_p) * (1.0f / 500.0f)) : 0.0f;
  out[71] = opp_p > 0 ? fminf(1.0f, (opp_spread / opp_p) * (1.0f / 500.0f)) : 0.0f;
  out[72] = low_opp * (1.0f / 3.0f);
  out[73] = fminf(1.0f, emp_in_range * (1.0f / 3.0f));
  out[74] = (own_spd - opp_spd) * (1.0f / 1080.0f);
  out[75] = 0.0f;
  out[76] = own_dis * (1.0f / 3.0f);
  out[77] = opp_dis * (1.0f / 3.0f);
  out[78] = own_alive > 0 ? (own_cdist / own_alive) * (1.0f / 400.0f) : 0.0f;
  out[79] = opp_alive > 0 ? (opp_cdist / opp_alive) * (1.0f / 400.0f) : 0.0f;

  // [80..91]: Velocities (prev_dx/speed, prev_dy/speed) for own[0..2] and opp[0..2]
  for (int i = 0; i < 3; ++i) {
    const Ship& s = st.ships[own_idx[i]];
    if (s.alive) {
      const float inv_sp = 1.0f / fmaxf(60.0f, s.speed);
      out[80 + i * 2]     = clampf(s.prev_dx * inv_sp, -1.0f, 1.0f) * flip;
      out[80 + i * 2 + 1] = clampf(s.prev_dy * inv_sp, -1.0f, 1.0f) * flip;
    }
    const Ship& e = st.ships[opp_idx[i]];
    if (e.alive && !e.cloaked) {
      const float inv_sp = 1.0f / fmaxf(60.0f, e.speed);
      out[86 + i * 2]     = clampf(e.prev_dx * inv_sp, -1.0f, 1.0f) * flip;
      out[86 + i * 2 + 1] = clampf(e.prev_dy * inv_sp, -1.0f, 1.0f) * flip;
    }
  }

  // [92..101]: Up to 5 asteroid centers (normalized)
  const int n_ast = (st.n_asteroids < 5) ? st.n_asteroids : 5;
  for (int a = 0; a < n_ast; ++a) {
    const float ax = 0.5f * (st.ast_aabb[a].xmin + st.ast_aabb[a].xmax);
    const float ay = 0.5f * (st.ast_aabb[a].ymin + st.ast_aabb[a].ymax);
    out[92 + a * 2]     = ((ax - cx) * inv_hw) * flip;
    out[92 + a * 2 + 1] = ((ay - cy) * inv_hh) * flip;
  }

  // [102..103]: Black hole center (normalized)
  if (st.has_bh) {
    const float bx = 0.5f * (st.bh_aabb.xmin + st.bh_aabb.xmax);
    const float by = 0.5f * (st.bh_aabb.ymin + st.bh_aabb.ymax);
    out[102] = ((bx - cx) * inv_hw) * flip;
    out[103] = ((by - cy) * inv_hh) * flip;
  }

  // [104..109]: safe_mobility (12 directions x 2 distances = 24 rays, checking walls + asteroids + BH)
  // [110..115]: cover_ratio (fraction of LOS segments to opposing live ships blocked by asteroids)
  auto compute_geom = [&](const Ship& s, bool is_enemy, const int opp_list[3], float& mob_out, float& cov_out) {
    if (!s.alive) { mob_out = 0.0f; cov_out = 0.0f; return; }
    const float sx = (is_enemy && s.cloaked) ? s.prev_x : s.x;
    const float sy = (is_enemy && s.cloaked) ? s.prev_y : s.y;
    const float sp = fmaxf(60.0f, s.speed);
    int free_rays = 0;
    for (int k = 0; k < 12; ++k) {
      const float ca = c_COS12[k], sa = c_SIN12[k];
      for (int d_i = 0; d_i < 2; ++d_i) {
        const float dist = (d_i == 0) ? (0.5f * sp) : sp;
        const float tx = sx + ca * dist;
        const float ty = sy + sa * dist;
        bool ok = (tx >= ARENA_MIN_X + 15.0f && tx <= ARENA_MAX_X - 15.0f &&
                   ty >= ARENA_MIN_Y + 15.0f && ty <= ARENA_MAX_Y - 15.0f);
        if (ok && st.n_asteroids > 0) {
          for (int a = 0; a < st.n_asteroids; ++a) {
            if (segment_hits_aabb_pad_dev(sx, sy, tx, ty, st.ast_aabb[a], 18.0f)) { ok = false; break; }
          }
        }
        if (ok && st.has_bh) {
          if (segment_hits_aabb_pad_dev(sx, sy, tx, ty, st.bh_aabb, 24.0f)) ok = false;
        }
        if (ok) free_rays++;
      }
    }
    mob_out = free_rays * (1.0f / 24.0f);

    if (st.n_asteroids == 0) { cov_out = 0.0f; return; }
    int blocked = 0, cnt = 0;
    for (int j = 0; j < 3; ++j) {
      const Ship& o = st.ships[opp_list[j]];
      if (!o.alive) continue;
      cnt++;
      const float ox = (!is_enemy && o.cloaked) ? o.prev_x : o.x;
      const float oy = (!is_enemy && o.cloaked) ? o.prev_y : o.y;
      for (int a = 0; a < st.n_asteroids; ++a) {
        if (segment_hits_aabb_pad_dev(sx, sy, ox, oy, st.ast_aabb[a], 6.0f)) { blocked++; break; }
      }
    }
    cov_out = cnt > 0 ? ((float)blocked / (float)cnt) : 0.0f;
  };

  for (int i = 0; i < 3; ++i) {
    compute_geom(st.ships[own_idx[i]], false, opp_idx, out[104 + i], out[110 + i]);
    compute_geom(st.ships[opp_idx[i]], true,  own_idx, out[107 + i], out[113 + i]);
  }
}

// --- 100% Continuous Action Decoder v2: Target (3-way) + Lead (±220px) + Move + Weapon (24 floats) ---
__device__ void decode_continuous_actions_dev(
    const State& st, int team, const float* act_24, Move out[7]) {
  const float flip = (team == 2) ? -1.0f : 1.0f;

  int own_idx[3], opp_idx[3]; int no = 0, ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own_idx[no++] = i;
    else opp_idx[ne++] = i;
  }
  auto key_hp = [&](int id) -> float { return st.ships[id].alive ? st.ships[id].hp : -1.0f; };
  auto sort3 = [&](int a[3]) {
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
    if (key_hp(a[1]) < key_hp(a[2])) { int t = a[1]; a[1] = a[2]; a[2] = t; }
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
  };
  sort3(own_idx);
  sort3(opp_idx);

  for (int k = 0; k < 3; ++k) {
    const int sid = own_idx[k];
    const Ship& s = st.ships[sid];
    if (!s.alive) { out[sid].present = 0; continue; }
    if (s.disabled) {
      out[sid] = {rintf(s.x), rintf(s.y), rintf(s.rotation), rintf(s.x), rintf(s.y), W_NONE, 1};
      continue;
    }
    const float* a = act_24 + k * 8;
    float dx_n = fast_tanh_dev(a[0]);
    float dy_n = fast_tanh_dev(a[1]);
    const float norm = hypotf(dx_n, dy_n);
    if (norm > 1.0f) { dx_n /= norm; dy_n /= norm; }
    const float nx = clampf(rintf(s.x + dx_n * s.speed * flip), ARENA_MIN_X, ARENA_MAX_X);
    const float ny = clampf(rintf(s.y + dy_n * s.speed * flip), ARENA_MIN_Y, ARENA_MAX_Y);

    // 3-way target selection among live enemy ships
    int best_j = -1;
    float best_l = -1e9f;
    for (int j = 0; j < 3; ++j) {
      if (st.ships[opp_idx[j]].alive && a[2 + j] > best_l) {
        best_l = a[2 + j];
        best_j = j;
      }
    }
    float tx = ARENA_MIN_X + ARENA_WIDTH * 0.5f;
    float ty = ARENA_MIN_Y + ARENA_HEIGHT * 0.5f;
    if (best_j >= 0) {
      const Ship& e = st.ships[opp_idx[best_j]];
      const float ex = e.cloaked ? e.prev_x : e.x;
      const float ey = e.cloaked ? e.prev_y : e.y;
      const float lx = fast_tanh_dev(a[5]) * 220.0f * flip;
      const float ly = fast_tanh_dev(a[6]) * 220.0f * flip;
      tx = clampf(rintf(ex + lx), ARENA_MIN_X, ARENA_MAX_X);
      ty = clampf(rintf(ey + ly), ARENA_MIN_Y, ARENA_MAX_Y);
    }

    int8_t arma = (a[7] >= 0.0f) ? s.arma1 : s.arma2;
    if (arma == W_CLOAK && !s.can_cloak) arma = (a[7] >= 0.0f) ? s.arma2 : s.arma1;
    out[sid] = {nx, ny, rintf(flash_rotation_deg(tx - nx, ty - ny)), tx, ty, arma, 1};
  }
}

// --- Shared-memory FastRolloutPolicy [116 -> 64 -> 24] (~36.2 KB SMEM) ---
__device__ void fast_policy_eval_smem(const float* __restrict__ s_w, const float feat[116], float out_24[24]) {
  float hid[FAST_POL_HIDDEN];
  const float* w1 = s_w;
  const float* b1 = w1 + FAST_FEAT_DIM * FAST_POL_HIDDEN;
  const float* w2 = b1 + FAST_POL_HIDDEN;
  const float* b2 = w2 + FAST_POL_HIDDEN * FAST_POL_OUT;

  for (int h = 0; h < FAST_POL_HIDDEN; ++h) {
    float acc = b1[h];
    const float* row = w1 + h * FAST_FEAT_DIM;
    #pragma unroll 4
    for (int i = 0; i < FAST_FEAT_DIM; ++i) acc = fmaf(row[i], feat[i], acc);
    hid[h] = fast_tanh_dev(acc);
  }
  for (int o = 0; o < FAST_POL_OUT; ++o) {
    float acc = b2[o];
    const float* row = w2 + o * FAST_POL_HIDDEN;
    #pragma unroll 8
    for (int h = 0; h < FAST_POL_HIDDEN; ++h) acc = fmaf(row[h], hid[h], acc);
    out_24[o] = acc; // raw outputs; decoder applies fast_tanh_dev to continuous channels (0,1,5,6)
  }
}

// ============================ CUDA KERNELS ============================

__global__ void k_vec_reset(EnvSlot* envs, int N, int opp_mode, uint32_t base_seed, float* obs_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  reset_env_slot_dev(envs[i], base_seed + (uint32_t)i * 17u, opp_mode, (i % 2 == 0) ? 1 : 2);
  write_obs_12x20_dev(envs[i].st, envs[i].team, obs_out + i * OBS_FLAT);
}

__global__ void k_vec_get_opp_obs(const EnvSlot* envs, int N, float* opp_obs_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const int opp_tm = (envs[i].team == 1) ? 2 : 1;
  write_obs_12x20_dev(envs[i].st, opp_tm, opp_obs_out + i * OBS_FLAT);
}

__global__ void k_vec_step(
    EnvSlot* envs, int N, const int32_t* actions_in, int opp_mode, uint32_t next_seed_base,
    float* obs_out, float* rew_out, int32_t* done_out, int32_t* win_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  EnvSlot slot = envs[i];
  const int tm = slot.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
    if (slot.st.ships[s].team == tm) hp_own_0 += slot.st.ships[s].hp;
    else hp_opp_0 += slot.st.ships[s].hp;
  }

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_agent_actions_dev(slot.st, tm, actions_in + i * 12, combined);
  build_bot_opponent_moves_dev(slot.st, opp_tm, opp_mode, slot.rng, combined);
  resolve_turn_dev(slot.st, combined, &slot.rng);

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
    if (slot.st.ships[s].team == tm) hp_own_1 += slot.st.ships[s].hp;
    else hp_opp_1 += slot.st.ships[s].hp;
  }

  float reward = ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
  const bool done = (slot.st.outcome != 0) || (slot.st.round > 35);
  int win = 0;
  if (done) {
    if ((tm == 1 && slot.st.outcome == 1) || (tm == 2 && slot.st.outcome == 2)) { reward += 1.0f; win = 1; }
    else if ((tm == 1 && slot.st.outcome == 2) || (tm == 2 && slot.st.outcome == 1)) { reward -= 1.0f; win = -1; }
    else if (slot.st.outcome == 0) reward += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
    reset_env_slot_dev(slot, next_seed_base + (uint32_t)i * 31u, opp_mode, (tm == 1) ? 2 : 1);
  }
  envs[i] = slot;
  write_obs_12x20_dev(slot.st, slot.team, obs_out + i * OBS_FLAT);
  rew_out[i] = reward;
  done_out[i] = done ? 1 : 0;
  win_out[i] = win;
}

__global__ void k_vec_step_selfplay(
    EnvSlot* envs, int N, const int32_t* own_act_in, const int32_t* opp_act_in, uint32_t next_seed_base,
    float* obs_out, float* rew_out, int32_t* done_out, int32_t* win_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  EnvSlot slot = envs[i];
  const int tm = slot.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
    if (slot.st.ships[s].team == tm) hp_own_0 += slot.st.ships[s].hp;
    else hp_opp_0 += slot.st.ships[s].hp;
  }

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_agent_actions_dev(slot.st, tm, own_act_in + i * 12, combined);
  decode_agent_actions_dev(slot.st, opp_tm, opp_act_in + i * 12, combined);
  resolve_turn_dev(slot.st, combined, &slot.rng);

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
    if (slot.st.ships[s].team == tm) hp_own_1 += slot.st.ships[s].hp;
    else hp_opp_1 += slot.st.ships[s].hp;
  }

  float reward = ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
  const bool done = (slot.st.outcome != 0) || (slot.st.round > 35);
  int win = 0;
  if (done) {
    if ((tm == 1 && slot.st.outcome == 1) || (tm == 2 && slot.st.outcome == 2)) { reward += 1.0f; win = 1; }
    else if ((tm == 1 && slot.st.outcome == 2) || (tm == 2 && slot.st.outcome == 1)) { reward -= 1.0f; win = -1; }
    else if (slot.st.outcome == 0) reward += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
    reset_env_slot_dev(slot, next_seed_base + (uint32_t)i * 31u, 3, (tm == 1) ? 2 : 1);
  }
  envs[i] = slot;
  write_obs_12x20_dev(slot.st, slot.team, obs_out + i * OBS_FLAT);
  rew_out[i] = reward;
  done_out[i] = done ? 1 : 0;
  win_out[i] = win;
}

__global__ void k_vec_eval_pairs(
    const EnvSlot* envs, int N, int K, int M,
    const int32_t* own_act_in, const int32_t* opp_act_in,
    float* obs_own_out, float* obs_opp_out, float* rew_out, int32_t* done_out) {
  const int KM = K * M;
  const int flat_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat_idx >= N * KM) return;
  const int i = flat_idx / KM;
  const int rem = flat_idx - i * KM;
  const int k = rem / M;
  const int m = rem - k * M;

  EnvSlot tmp = envs[i];
  const int tm = tmp.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
    if (tmp.st.ships[s].team == tm) hp_own_0 += tmp.st.ships[s].hp;
    else hp_opp_0 += tmp.st.ships[s].hp;
  }

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_agent_actions_dev(tmp.st, tm, own_act_in + (i * K + k) * 12, combined);
  decode_agent_actions_dev(tmp.st, opp_tm, opp_act_in + (i * M + m) * 12, combined);
  resolve_turn_dev(tmp.st, combined, &tmp.rng);

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
    if (tmp.st.ships[s].team == tm) hp_own_1 += tmp.st.ships[s].hp;
    else hp_opp_1 += tmp.st.ships[s].hp;
  }

  float reward = ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
  const bool done = (tmp.st.outcome != 0) || (tmp.st.round > 35);
  if (done) {
    if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) reward += 1.0f;
    else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) reward -= 1.0f;
    else if (tmp.st.outcome == 0) reward += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
  }
  write_obs_12x20_dev(tmp.st, tm, obs_own_out + flat_idx * OBS_FLAT);
  write_obs_12x20_dev(tmp.st, opp_tm, obs_opp_out + flat_idx * OBS_FLAT);
  rew_out[flat_idx] = reward;
  done_out[flat_idx] = done ? 1 : 0;
}

__global__ void k_vec_eval_pairs_h2(
    const EnvSlot* envs, int N, int P,
    const int32_t* own_t1, const int32_t* opp_t1,
    const int32_t* own_t2, const int32_t* opp_t2,
    float* obs_own2_out, float* obs_opp2_out, float* rew2_out, int32_t* done2_out) {
  const int flat_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat_idx >= N * P) return;
  const int i = flat_idx / P;

  EnvSlot tmp = envs[i];
  const int tm = tmp.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_agent_actions_dev(tmp.st, tm, own_t1 + flat_idx * 12, combined);
  decode_agent_actions_dev(tmp.st, opp_tm, opp_t1 + flat_idx * 12, combined);
  resolve_turn_dev(tmp.st, combined, &tmp.rng);

  const bool done1 = (tmp.st.outcome != 0) || (tmp.st.round > 35);
  if (done1) {
    write_obs_12x20_dev(tmp.st, tm, obs_own2_out + flat_idx * OBS_FLAT);
    write_obs_12x20_dev(tmp.st, opp_tm, obs_opp2_out + flat_idx * OBS_FLAT);
    rew2_out[flat_idx] = 0.0f;
    done2_out[flat_idx] = 1;
    return;
  }

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
    if (tmp.st.ships[s].team == tm) hp_own_1 += tmp.st.ships[s].hp;
    else hp_opp_1 += tmp.st.ships[s].hp;
  }

  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_agent_actions_dev(tmp.st, tm, own_t2 + flat_idx * 12, combined);
  decode_agent_actions_dev(tmp.st, opp_tm, opp_t2 + flat_idx * 12, combined);
  resolve_turn_dev(tmp.st, combined, &tmp.rng);

  float hp_own_2 = 0.0f, hp_opp_2 = 0.0f;
  for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
    if (tmp.st.ships[s].team == tm) hp_own_2 += tmp.st.ships[s].hp;
    else hp_opp_2 += tmp.st.ships[s].hp;
  }

  float rew2 = ((hp_opp_1 - hp_opp_2) - (hp_own_1 - hp_own_2)) * (1.0f / 9600.0f);
  const bool done2 = (tmp.st.outcome != 0) || (tmp.st.round > 35);
  if (done2) {
    if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) rew2 += 1.0f;
    else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) rew2 -= 1.0f;
    else if (tmp.st.outcome == 0) rew2 += clampf((hp_own_2 - hp_opp_2) * (1.0f / 2400.0f), -0.45f, 0.45f);
  }
  write_obs_12x20_dev(tmp.st, tm, obs_own2_out + flat_idx * OBS_FLAT);
  write_obs_12x20_dev(tmp.st, opp_tm, obs_opp2_out + flat_idx * OBS_FLAT);
  rew2_out[flat_idx] = rew2;
  done2_out[flat_idx] = done2 ? 1 : 0;
}

// --- Extract 116-feature vectors for own & opp teams directly on GPU ---
__global__ void k_vec_get_features_116(
    const EnvSlot* envs, int N, float* feat_own_out, float* feat_opp_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const EnvSlot& slot = envs[i];
  const int tm = slot.team;
  const int opp_tm = (tm == 1) ? 2 : 1;
  extract_features_116_dev(slot.st, tm, feat_own_out + i * FAST_FEAT_DIM);
  extract_features_116_dev(slot.st, opp_tm, feat_opp_out + i * FAST_FEAT_DIM);
}

// --- Fused Multi-Turn (H=1..8) Continuous Rollout Kernel (100% on GPU, Shared-Mem Policy!) ---
__global__ void k_rollout_horizon_continuous(
    const EnvSlot* envs, int N, int P, int horizon, float gamma, float shaping_weight,
    const float* own_t1, const float* opp_t1, const float* policy_w,
    float* feat_own_out, float* feat_opp_out, float* ret_out, int32_t* done_out, int32_t* depth_out) {
  __shared__ float s_pol[FAST_POL_PARAMS];
  for (int idx = threadIdx.x; idx < FAST_POL_PARAMS; idx += blockDim.x) {
    s_pol[idx] = policy_w[idx];
  }
  __syncthreads();

  const int flat_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat_idx >= N * P) return;
  const int env_i = flat_idx / P;

  EnvSlot tmp = envs[env_i];
  const int tm = tmp.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float disc = 1.0f;
  float ret = 0.0f;
  bool done = false;
  int d_reached = 0;

  for (int step = 0; step < horizon; ++step) {
    float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
    if (shaping_weight > 0.0f) {
      for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
        if (tmp.st.ships[s].team == tm) hp_own_0 += tmp.st.ships[s].hp;
        else hp_opp_0 += tmp.st.ships[s].hp;
      }
    }

    Move combined[7];
    for (int s = 0; s <= 6; ++s) combined[s].present = 0;
    if (step == 0) {
      decode_continuous_actions_dev(tmp.st, tm, own_t1 + flat_idx * FAST_POL_OUT, combined);
      decode_continuous_actions_dev(tmp.st, opp_tm, opp_t1 + flat_idx * FAST_POL_OUT, combined);
    } else {
      float f_own[FAST_FEAT_DIM], f_opp[FAST_FEAT_DIM], a_own[FAST_POL_OUT], a_opp[FAST_POL_OUT];
      extract_features_116_dev(tmp.st, tm, f_own);
      extract_features_116_dev(tmp.st, opp_tm, f_opp);
      fast_policy_eval_smem(s_pol, f_own, a_own);
      fast_policy_eval_smem(s_pol, f_opp, a_opp);
      decode_continuous_actions_dev(tmp.st, tm, a_own, combined);
      decode_continuous_actions_dev(tmp.st, opp_tm, a_opp, combined);
    }
    resolve_turn_dev(tmp.st, combined, &tmp.rng);
    d_reached = step + 1;

    float r = 0.0f;
    float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
    done = (tmp.st.outcome != 0) || (tmp.st.round > 35);
    if (shaping_weight > 0.0f || (done && tmp.st.outcome == 0)) {
      for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
        if (tmp.st.ships[s].team == tm) hp_own_1 += tmp.st.ships[s].hp;
        else hp_opp_1 += tmp.st.ships[s].hp;
      }
    }
    if (shaping_weight > 0.0f) {
      r += shaping_weight * ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
    }
    if (done) {
      if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) r += 1.0f;
      else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) r -= 1.0f;
      else if (tmp.st.outcome == 0) r += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
    }
    ret += disc * r;
    disc *= gamma;
    if (done) break;
  }

  extract_features_116_dev(tmp.st, tm, feat_own_out + flat_idx * FAST_FEAT_DIM);
  extract_features_116_dev(tmp.st, opp_tm, feat_opp_out + flat_idx * FAST_FEAT_DIM);
  ret_out[flat_idx] = clampf(ret, -1.5f, 1.5f);
  done_out[flat_idx] = done ? 1 : 0;
  depth_out[flat_idx] = d_reached;
}

__global__ void k_vec_step_continuous(
    EnvSlot* envs, int N, const float* own_act_in, const float* opp_act_in,
    float shaping_weight, uint32_t next_seed_base,
    float* feat_own_out, float* feat_opp_out, float* rew_out, int32_t* done_out, int32_t* win_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  EnvSlot slot = envs[i];
  const int tm = slot.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
  if (shaping_weight > 0.0f) {
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_0 += slot.st.ships[s].hp;
      else hp_opp_0 += slot.st.ships[s].hp;
    }
  }

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_continuous_actions_dev(slot.st, tm, own_act_in + i * FAST_POL_OUT, combined);
  decode_continuous_actions_dev(slot.st, opp_tm, opp_act_in + i * FAST_POL_OUT, combined);
  resolve_turn_dev(slot.st, combined, &slot.rng);

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  const bool done = (slot.st.outcome != 0) || (slot.st.round > 35);
  if (shaping_weight > 0.0f || (done && slot.st.outcome == 0)) {
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_1 += slot.st.ships[s].hp;
      else hp_opp_1 += slot.st.ships[s].hp;
    }
  }

  float reward = 0.0f;
  if (shaping_weight > 0.0f) {
    reward += shaping_weight * ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
  }
  int win = 0;
  if (done) {
    if ((tm == 1 && slot.st.outcome == 1) || (tm == 2 && slot.st.outcome == 2)) { reward += 1.0f; win = 1; }
    else if ((tm == 1 && slot.st.outcome == 2) || (tm == 2 && slot.st.outcome == 1)) { reward -= 1.0f; win = -1; }
    else if (slot.st.outcome == 0) reward += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
    reset_env_slot_dev(slot, next_seed_base + (uint32_t)i * 31u, 3, (tm == 1) ? 2 : 1);
  }
  envs[i] = slot;
  const int new_tm = slot.team;
  const int new_opp = (new_tm == 1) ? 2 : 1;
  extract_features_116_dev(slot.st, new_tm, feat_own_out + i * FAST_FEAT_DIM);
  extract_features_116_dev(slot.st, new_opp, feat_opp_out + i * FAST_FEAT_DIM);
  rew_out[i] = reward;
  done_out[i] = done ? 1 : 0;
  win_out[i] = win;
}

struct CudaVecPool {
  int num_envs;
  EnvSlot* d_envs;
};

// ============================ THORNET-V7 (12x24 ENTITIES + 33/3/9/2 MULTIMODAL AR) ============================

static constexpr int V7_OBS_DIM = 24;
static constexpr int V7_OBS_FLAT = 12 * V7_OBS_DIM; // 288 floats

__constant__ float c_COS16[16] = {
   1.0f,  0.92387953f,  0.70710678f,  0.38268343f,
   0.0f, -0.38268343f, -0.70710678f, -0.92387953f,
  -1.0f, -0.92387953f, -0.70710678f, -0.38268343f,
   0.0f,  0.38268343f,  0.70710678f,  0.92387953f
};
__constant__ float c_SIN16[16] = {
   0.0f,  0.38268343f,  0.70710678f,  0.92387953f,
   1.0f,  0.92387953f,  0.70710678f,  0.38268343f,
   0.0f, -0.38268343f, -0.70710678f, -0.92387953f,
  -1.0f, -0.92387953f, -0.70710678f, -0.38268343f
};
__constant__ float c_LEAD9_X[9] = { 0.0f, 85.0f, 60.104f,  0.0f, -60.104f, -85.0f, -60.104f,   0.0f,  60.104f };
__constant__ float c_LEAD9_Y[9] = { 0.0f,  0.0f, 60.104f, 85.0f,  60.104f,   0.0f, -60.104f, -85.0f, -60.104f };

template <bool V8_GEOM = false, bool V10_FEAT = false>
__device__ void write_obs_v7_12x24_dev(const State& st, int team, float* out) {
  constexpr int OBS_D = V10_FEAT ? 28 : V7_OBS_DIM;
  constexpr int OBS_F = 12 * OBS_D;
  for (int i = 0; i < OBS_F; ++i) out[i] = 0.0f;
  const float flip = (team == 2) ? -1.0f : 1.0f;
  const float side_val = (team == 1) ? 1.0f : -1.0f;
  const float ship3_alive_val = st.ships[3].alive ? 1.0f : 0.0f;
  constexpr int AST_START = V10_FEAT ? 1 : 0;
  const float cx = ARENA_MIN_X + ARENA_WIDTH * 0.5f;
  const float cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5f;
  const float inv_hw = 1.0f / (ARENA_WIDTH * 0.5f);
  const float inv_hh = 1.0f / (ARENA_HEIGHT * 0.5f);
  const float rnd_n = fminf(1.0f, st.round * (1.0f / 30.0f));
  const float is_c1 = (st.cenario == 1) ? 1.0f : 0.0f;
  const float is_c2 = (st.cenario == 2) ? 1.0f : 0.0f;

  int own_idx[3], opp_idx[3];
  int no = 0, ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own_idx[no++] = i;
    else opp_idx[ne++] = i;
  }
  auto key_hp = [&](int id) -> float { return st.ships[id].alive ? st.ships[id].hp : -1.0f; };
  auto sort3 = [&](int a[3]) {
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
    if (key_hp(a[1]) < key_hp(a[2])) { int t = a[1]; a[1] = a[2]; a[2] = t; }
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
  };
  sort3(own_idx);
  sort3(opp_idx);

  auto write_ship_tok = [&](int tok_i, const Ship& s, bool is_enemy, const int opp_list[3]) {
    float* t = out + tok_i * OBS_D;
    t[21] = rnd_n;
    t[22] = is_c1;
    t[23] = is_c2;
    if constexpr (V10_FEAT) {
      t[24] = side_val;
      t[26] = ship3_alive_val;
    }
    if (!s.alive) return;
    const float sx = (is_enemy && s.cloaked) ? s.prev_x : s.x;
    const float sy = (is_enemy && s.cloaked) ? s.prev_y : s.y;
    const float sp = fmaxf(60.0f, s.speed);
    const float inv_sp = 1.0f / sp;

    t[0] = 1.0f;
    t[1] = is_enemy ? 0.0f : 1.0f;
    t[2] = fmaxf(0.0f, s.hp) / fmaxf(1.0f, s.max_hp);
    t[3] = s.max_hp * (1.0f / 1200.0f);
    t[4] = s.speed * (1.0f / 360.0f);
    t[5] = ((sx - cx) * inv_hw) * flip;
    t[6] = ((sy - cy) * inv_hh) * flip;
    if (!is_enemy || !s.cloaked) {
      t[7] = clampf(s.prev_dx * inv_sp, -1.0f, 1.0f) * flip;
      t[8] = clampf(s.prev_dy * inv_sp, -1.0f, 1.0f) * flip;
    }

    // safe_mobility (24 rays) & cover_ratio
    int free_rays = 0;
    for (int k = 0; k < 12; ++k) {
      const float ca = c_COS12[k], sa = c_SIN12[k];
      for (int d_i = 0; d_i < 2; ++d_i) {
        const float dist = (d_i == 0) ? (0.5f * sp) : sp;
        const float tx = sx + ca * dist;
        const float ty = sy + sa * dist;
        bool ok = (tx >= ARENA_MIN_X + 15.0f && tx <= ARENA_MAX_X - 15.0f &&
                   ty >= ARENA_MIN_Y + 15.0f && ty <= ARENA_MAX_Y - 15.0f);
        if (ok && st.n_asteroids > AST_START) {
          for (int a = AST_START; a < st.n_asteroids; ++a) {
            if (segment_hits_aabb_pad_dev(sx, sy, tx, ty, st.ast_aabb[a], 18.0f)) { ok = false; break; }
          }
        }
        if (ok && st.has_bh) {
          if (segment_hits_aabb_pad_dev(sx, sy, tx, ty, st.bh_aabb, 24.0f)) ok = false;
        }
        if (ok) free_rays++;
      }
    }
    t[9] = free_rays * (1.0f / 24.0f);

    if (st.n_asteroids > AST_START) {
      int blk = 0, cnt = 0;
      for (int j = 0; j < 3; ++j) {
        const Ship& o = st.ships[opp_list[j]];
        if (!o.alive) continue;
        cnt++;
        const float ox = (!is_enemy && o.cloaked) ? o.prev_x : o.x;
        const float oy = (!is_enemy && o.cloaked) ? o.prev_y : o.y;
        for (int a = AST_START; a < st.n_asteroids; ++a) {
          if (segment_hits_aabb_pad_dev(sx, sy, ox, oy, st.ast_aabb[a], 6.0f)) { blk++; break; }
        }
      }
      t[10] = cnt > 0 ? ((float)blk / (float)cnt) : 0.0f;
    }

    t[11] = s.disabled ? 1.0f : 0.0f;
    t[12] = is_enemy ? (s.cloaked ? 1.0f : 0.0f) : (s.can_cloak ? 1.0f : 0.0f);
    for (int w = 1; w <= 8; ++w) {
      if (s.arma1 == w || s.arma2 == w) t[12 + w] = 1.0f; // indices 13..20
    }
    if constexpr (V10_FEAT) {
      t[25] = (s.id == 3) ? 1.0f : 0.0f;
      const float ed = fminf(fminf(sx - ARENA_MIN_X, ARENA_MAX_X - sx), fminf(sy - ARENA_MIN_Y, ARENA_MAX_Y - sy));
      t[27] = clampf(ed * 0.01f, 0.0f, 1.0f);
    }
  };

  for (int i = 0; i < 3; ++i) {
    write_ship_tok(i,     st.ships[own_idx[i]], false, opp_idx);
    write_ship_tok(3 + i, st.ships[opp_idx[i]], true,  own_idx);
  }
  const int n_ast = (st.n_asteroids < 5) ? st.n_asteroids : 5;
  for (int a = 0; a < n_ast; ++a) {
    float* t = out + (6 + a) * OBS_D;
    const float ax = 0.5f * (st.ast_aabb[a].xmin + st.ast_aabb[a].xmax);
    const float ay = 0.5f * (st.ast_aabb[a].ymin + st.ast_aabb[a].ymax);
    t[0] = 1.0f;
    if constexpr (V8_GEOM) {
      t[2] = 1.0f;
      t[3] = 0.5f * (st.ast_aabb[a].xmax - st.ast_aabb[a].xmin) * inv_hw;
      t[4] = 0.5f * (st.ast_aabb[a].ymax - st.ast_aabb[a].ymin) * inv_hh;
    }
    t[5] = ((ax - cx) * inv_hw) * flip;
    t[6] = ((ay - cy) * inv_hh) * flip;
    t[22] = 1.0f;
  }
  if (st.has_bh) {
    float* t = out + 11 * OBS_D;
    const float bx = 0.5f * (st.bh_aabb.xmin + st.bh_aabb.xmax);
    const float by = 0.5f * (st.bh_aabb.ymin + st.bh_aabb.ymax);
    t[0] = 1.0f;
    if constexpr (V8_GEOM) {
      t[2] = 1.0f;
      t[3] = 0.5f * (st.bh_aabb.xmax - st.bh_aabb.xmin) * inv_hw;
      t[4] = 0.5f * (st.bh_aabb.ymax - st.bh_aabb.ymin) * inv_hh;
    }
    t[5] = ((bx - cx) * inv_hw) * flip;
    t[6] = ((by - cy) * inv_hh) * flip;
    t[23] = 1.0f;
  }
}

template <bool V8_AIM = false>
__device__ void decode_v7_actions_dev(const State& st, int team, const int32_t* act_12, Move out[7]) {
  const float flip = (team == 2) ? -1.0f : 1.0f;
  int own_idx[3], opp_idx[3];
  int no = 0, ne = 0;
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].team == team) own_idx[no++] = i;
    else opp_idx[ne++] = i;
  }
  auto key_hp = [&](int id) -> float { return st.ships[id].alive ? st.ships[id].hp : -1.0f; };
  auto sort3 = [&](int a[3]) {
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
    if (key_hp(a[1]) < key_hp(a[2])) { int t = a[1]; a[1] = a[2]; a[2] = t; }
    if (key_hp(a[0]) < key_hp(a[1])) { int t = a[0]; a[0] = a[1]; a[1] = t; }
  };
  sort3(own_idx);
  sort3(opp_idx);

  for (int k = 0; k < 3; ++k) {
    const int sid = own_idx[k];
    const Ship& s = st.ships[sid];
    if (!s.alive) { out[sid].present = 0; continue; }
    if (s.disabled) {
      out[sid] = {rintf(s.x), rintf(s.y), rintf(s.rotation), rintf(s.x), rintf(s.y), W_NONE, 1};
      continue;
    }
    const int mv = act_12[k * 4 + 0];
    const int tg = act_12[k * 4 + 1];
    const int ld = act_12[k * 4 + 2];
    const int wp = act_12[k * 4 + 3];

    float nx = s.x, ny = s.y;
    if (mv >= 1 && mv <= 32) {
      const float frac = (mv <= 16) ? 0.5f : 1.0f;
      const int dir = (mv - 1) & 15;
      nx = clampf(rintf(s.x + c_COS16[dir] * s.speed * frac * flip), ARENA_MIN_X, ARENA_MAX_X);
      ny = clampf(rintf(s.y + c_SIN16[dir] * s.speed * frac * flip), ARENA_MIN_Y, ARENA_MAX_Y);
    }

    int chosen_e = (tg >= 0 && tg < 3 && st.ships[opp_idx[tg]].alive) ? tg : -1;
    if (chosen_e < 0) {
      for (int j = 0; j < 3; ++j) if (st.ships[opp_idx[j]].alive) { chosen_e = j; break; }
    }
    float tx = ARENA_MIN_X + ARENA_WIDTH * 0.5f;
    float ty = ARENA_MIN_Y + ARENA_HEIGHT * 0.5f;
    if (chosen_e >= 0) {
      const Ship& e = st.ships[opp_idx[chosen_e]];
      const float ex = e.cloaked ? e.prev_x : e.x;
      const float ey = e.cloaked ? e.prev_y : e.y;
      const int li = (ld >= 0 && ld < 9) ? ld : 0;
      tx = clampf(rintf(ex + c_LEAD9_X[li] * flip), ARENA_MIN_X, ARENA_MAX_X);
      ty = clampf(rintf(ey + c_LEAD9_Y[li] * flip), ARENA_MIN_Y, ARENA_MAX_Y);
    }

    int8_t arma = (wp == 0) ? s.arma1 : s.arma2;
    if (arma == W_CLOAK && !s.can_cloak) arma = (wp == 0) ? s.arma2 : s.arma1;
    out[sid] = {nx, ny, rintf(flash_rotation_deg(tx - nx, ty - ny)), tx, ty, arma, 1};
  }
}

template <bool V8_GEOM = false, bool V10_FEAT = false>
__global__ void k_vec_get_obs_v7(const EnvSlot* envs, int N, float* obs_own_out, float* obs_opp_out) {
  constexpr int OBS_F = V10_FEAT ? (12 * 28) : V7_OBS_FLAT;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const EnvSlot& slot = envs[i];
  const int tm = slot.team;
  const int opp_tm = (tm == 1) ? 2 : 1;
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(slot.st, tm, obs_own_out + i * OBS_F);
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(slot.st, opp_tm, obs_opp_out + i * OBS_F);
}

template <bool V8_GEOM = false, bool V10_FEAT = false>
__global__ void k_vec_step_v7_selfplay(
    EnvSlot* envs, int N, const int32_t* own_act_in, const int32_t* opp_act_in,
    float shaping_weight, uint32_t next_seed_base,
    float* obs_own_out, float* obs_opp_out, float* rew_out, int32_t* done_out, int32_t* win_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  EnvSlot slot = envs[i];
  const int tm = slot.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
  if (shaping_weight > 0.0f) {
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_0 += slot.st.ships[s].hp;
      else hp_opp_0 += slot.st.ships[s].hp;
    }
  }

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_v7_actions_dev<V8_GEOM>(slot.st, tm, own_act_in + i * 12, combined);
  decode_v7_actions_dev<V8_GEOM>(slot.st, opp_tm, opp_act_in + i * 12, combined);
  resolve_turn_dev(slot.st, combined, &slot.rng);

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  const bool done = (slot.st.outcome != 0) || (slot.st.round > 35);
  if (shaping_weight > 0.0f || (done && slot.st.outcome == 0)) {
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_1 += slot.st.ships[s].hp;
      else hp_opp_1 += slot.st.ships[s].hp;
    }
  }
  float reward = 0.0f;
  if (shaping_weight > 0.0f) {
    reward += shaping_weight * ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
  }
  int win = 0;
  if (done) {
    if ((tm == 1 && slot.st.outcome == 1) || (tm == 2 && slot.st.outcome == 2)) { reward += 1.0f; win = 1; }
    else if ((tm == 1 && slot.st.outcome == 2) || (tm == 2 && slot.st.outcome == 1)) { reward -= 1.0f; win = -1; }
    else if (slot.st.outcome == 0) reward += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
    reset_env_slot_dev(slot, next_seed_base + (uint32_t)i * 31u, 3, (tm == 1) ? 2 : 1);
  }
  envs[i] = slot;
  const int new_tm = slot.team;
  const int new_opp = (new_tm == 1) ? 2 : 1;
  constexpr int OBS_F = V10_FEAT ? (12 * 28) : V7_OBS_FLAT;
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(slot.st, new_tm, obs_own_out + i * OBS_F);
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(slot.st, new_opp, obs_opp_out + i * OBS_F);
  rew_out[i] = reward;
  done_out[i] = done ? 1 : 0;
  win_out[i] = win;
}

template <bool V8_GEOM = false, bool V10_FEAT = false>
__global__ void k_vec_eval_pairs_v7(
    const EnvSlot* envs, int N, int K, int M,
    const int32_t* own_act_k, const int32_t* opp_act_m, float shaping_weight,
    float* obs_own_out, float* obs_opp_out, float* rew_out, int32_t* done_out) {
  const int flat = blockIdx.x * blockDim.x + threadIdx.x;
  const int P = K * M;
  if (flat >= N * P) return;
  const int env_i = flat / P;
  const int rem = flat % P;
  const int k = rem / M;
  const int m = rem % M;

  EnvSlot tmp = envs[env_i];
  const int tm = tmp.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  float hp_own_0 = 0.0f, hp_opp_0 = 0.0f;
  if (shaping_weight > 0.0f) {
    for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
      if (tmp.st.ships[s].team == tm) hp_own_0 += tmp.st.ships[s].hp;
      else hp_opp_0 += tmp.st.ships[s].hp;
    }
  }

  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_v7_actions_dev<V8_GEOM>(tmp.st, tm, own_act_k + (env_i * K + k) * 12, combined);
  decode_v7_actions_dev<V8_GEOM>(tmp.st, opp_tm, opp_act_m + (env_i * M + m) * 12, combined);
  resolve_turn_dev(tmp.st, combined, &tmp.rng);

  float hp_own_1 = 0.0f, hp_opp_1 = 0.0f;
  const bool done = (tmp.st.outcome != 0) || (tmp.st.round > 35);
  if (shaping_weight > 0.0f || (done && tmp.st.outcome == 0)) {
    for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
      if (tmp.st.ships[s].team == tm) hp_own_1 += tmp.st.ships[s].hp;
      else hp_opp_1 += tmp.st.ships[s].hp;
    }
  }
  float reward = 0.0f;
  if (shaping_weight > 0.0f) {
    reward += shaping_weight * ((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) * (1.0f / 9600.0f);
  }
  if (done) {
    if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) reward += 1.0f;
    else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) reward -= 1.0f;
    else if (tmp.st.outcome == 0) reward += clampf((hp_own_1 - hp_opp_1) * (1.0f / 2400.0f), -0.45f, 0.45f);
  }
  constexpr int OBS_F = V10_FEAT ? (12 * 28) : V7_OBS_FLAT;
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(tmp.st, tm, obs_own_out + flat * OBS_F);
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(tmp.st, opp_tm, obs_opp_out + flat * OBS_F);
  rew_out[flat] = reward;
  done_out[flat] = done ? 1 : 0;
}

template <bool V8_GEOM = false, bool V10_FEAT = false>
__global__ void k_vec_eval_pairs_v7_h2(
    const EnvSlot* envs, int N, int P,
    const int32_t* own_t1, const int32_t* opp_t1,
    const int32_t* own_t2, const int32_t* opp_t2,
    float shaping_weight,
    float* obs_own2_out, float* obs_opp2_out, float* rew2_out, int32_t* done2_out) {
  const int flat = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= N * P) return;
  const int env_i = flat / P;
  EnvSlot tmp = envs[env_i];
  const int tm = tmp.team;
  const int opp_tm = (tm == 1) ? 2 : 1;

  // Turn 1
  Move combined[7];
  for (int s = 0; s <= 6; ++s) combined[s].present = 0;
  decode_v7_actions_dev<V8_GEOM>(tmp.st, tm, own_t1 + flat * 12, combined);
  decode_v7_actions_dev<V8_GEOM>(tmp.st, opp_tm, opp_t1 + flat * 12, combined);
  resolve_turn_dev(tmp.st, combined, &tmp.rng);

  bool done = (tmp.st.outcome != 0) || (tmp.st.round > 35);
  float r2 = 0.0f;
  if (!done) {
    // Turn 2
    for (int s = 0; s <= 6; ++s) combined[s].present = 0;
    decode_v7_actions_dev<V8_GEOM>(tmp.st, tm, own_t2 + flat * 12, combined);
    decode_v7_actions_dev<V8_GEOM>(tmp.st, opp_tm, opp_t2 + flat * 12, combined);
    resolve_turn_dev(tmp.st, combined, &tmp.rng);
    done = (tmp.st.outcome != 0) || (tmp.st.round > 35);
    if (done) {
      if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) r2 = 1.0f;
      else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) r2 = -1.0f;
      else if (tmp.st.outcome == 0) {
        float hp1 = 0.0f, hp2 = 0.0f;
        for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
          if (tmp.st.ships[s].team == tm) hp1 += tmp.st.ships[s].hp; else hp2 += tmp.st.ships[s].hp;
        }
        r2 = clampf((hp1 - hp2) * (1.0f / 2400.0f), -0.45f, 0.45f);
      }
    }
  }
  constexpr int OBS_F = V10_FEAT ? (12 * 28) : V7_OBS_FLAT;
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(tmp.st, tm, obs_own2_out + flat * OBS_F);
  write_obs_v7_12x24_dev<V8_GEOM, V10_FEAT>(tmp.st, opp_tm, obs_opp2_out + flat * OBS_F);
  rew2_out[flat] = r2;
  done2_out[flat] = done ? 1 : 0;
}

} // namespace thorcuda

// ============================ PYTORCH BINDINGS ============================

static int64_t cuda_vec_create(int num_envs) {
  auto* pool = new thorcuda::CudaVecPool();
  pool->num_envs = std::max(1, num_envs);
  cudaMalloc(&pool->d_envs, sizeof(thorcuda::EnvSlot) * pool->num_envs);
  return reinterpret_cast<int64_t>(pool);
}

static void cuda_vec_destroy(int64_t handle) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  if (pool) {
    if (pool->d_envs) cudaFree(pool->d_envs);
    delete pool;
  }
}

static torch::Tensor cuda_vec_reset(int64_t handle, int opp_mode, int64_t base_seed) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto obs = torch::empty({pool->num_envs, 12, 20}, opts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_reset<<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, opp_mode, (uint32_t)base_seed, obs.data_ptr<float>());
  return obs;
}

static torch::Tensor cuda_vec_get_opp_obs(int64_t handle) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto obs = torch::empty({pool->num_envs, 12, 20}, opts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_get_opp_obs<<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, obs.data_ptr<float>());
  return obs;
}

static std::vector<torch::Tensor> cuda_vec_step(
    int64_t handle, torch::Tensor actions, int opp_mode, int64_t next_seed_base) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto act = actions.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto obs  = torch::empty({pool->num_envs, 12, 20}, fopts);
  auto rew  = torch::empty({pool->num_envs}, fopts);
  auto done = torch::empty({pool->num_envs}, iopts);
  auto win  = torch::empty({pool->num_envs}, iopts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_step<<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, act.data_ptr<int32_t>(), opp_mode, (uint32_t)next_seed_base,
      obs.data_ptr<float>(), rew.data_ptr<float>(), done.data_ptr<int32_t>(), win.data_ptr<int32_t>());
  return {obs, rew, done, win};
}

static std::vector<torch::Tensor> cuda_vec_step_selfplay(
    int64_t handle, torch::Tensor own_act, torch::Tensor opp_act, int64_t next_seed_base) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto own = own_act.to(torch::kCUDA, torch::kInt32).contiguous();
  auto opp = opp_act.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto obs  = torch::empty({pool->num_envs, 12, 20}, fopts);
  auto rew  = torch::empty({pool->num_envs}, fopts);
  auto done = torch::empty({pool->num_envs}, iopts);
  auto win  = torch::empty({pool->num_envs}, iopts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_step_selfplay<<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, own.data_ptr<int32_t>(), opp.data_ptr<int32_t>(), (uint32_t)next_seed_base,
      obs.data_ptr<float>(), rew.data_ptr<float>(), done.data_ptr<int32_t>(), win.data_ptr<int32_t>());
  return {obs, rew, done, win};
}

static std::vector<torch::Tensor> cuda_vec_eval_pairs(
    int64_t handle, torch::Tensor own_act, torch::Tensor opp_act) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  const int N = pool->num_envs;
  const int K = (int)own_act.size(1);
  const int M = (int)opp_act.size(1);
  auto own = own_act.to(torch::kCUDA, torch::kInt32).contiguous();
  auto opp = opp_act.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto obs_own = torch::empty({N, K, M, 12, 20}, fopts);
  auto obs_opp = torch::empty({N, K, M, 12, 20}, fopts);
  auto rew     = torch::empty({N, K, M}, fopts);
  auto done    = torch::empty({N, K, M}, iopts);
  const int total = N * K * M;
  const int threads = 128;
  const int blocks = (total + threads - 1) / threads;
  thorcuda::k_vec_eval_pairs<<<blocks, threads>>>(
      pool->d_envs, N, K, M, own.data_ptr<int32_t>(), opp.data_ptr<int32_t>(),
      obs_own.data_ptr<float>(), obs_opp.data_ptr<float>(), rew.data_ptr<float>(), done.data_ptr<int32_t>());
  return {obs_own, obs_opp, rew, done};
}

static std::vector<torch::Tensor> cuda_vec_eval_pairs_h2(
    int64_t handle, torch::Tensor own_t1, torch::Tensor opp_t1,
    torch::Tensor own_t2, torch::Tensor opp_t2) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  const int N = pool->num_envs;
  const int P = (int)own_t1.size(1);
  auto o1 = own_t1.to(torch::kCUDA, torch::kInt32).contiguous();
  auto e1 = opp_t1.to(torch::kCUDA, torch::kInt32).contiguous();
  auto o2 = own_t2.to(torch::kCUDA, torch::kInt32).contiguous();
  auto e2 = opp_t2.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto obs_own2 = torch::empty({N, P, 12, 20}, fopts);
  auto obs_opp2 = torch::empty({N, P, 12, 20}, fopts);
  auto rew2     = torch::empty({N, P}, fopts);
  auto done2    = torch::empty({N, P}, iopts);
  const int total = N * P;
  const int threads = 128;
  const int blocks = (total + threads - 1) / threads;
  thorcuda::k_vec_eval_pairs_h2<<<blocks, threads>>>(
      pool->d_envs, N, P, o1.data_ptr<int32_t>(), e1.data_ptr<int32_t>(),
      o2.data_ptr<int32_t>(), e2.data_ptr<int32_t>(),
      obs_own2.data_ptr<float>(), obs_opp2.data_ptr<float>(),
      rew2.data_ptr<float>(), done2.data_ptr<int32_t>());
  return {obs_own2, obs_opp2, rew2, done2};
}

static std::vector<torch::Tensor> cuda_vec_get_features_116(int64_t handle) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto f_own = torch::empty({pool->num_envs, thorcuda::FAST_FEAT_DIM}, fopts);
  auto f_opp = torch::empty({pool->num_envs, thorcuda::FAST_FEAT_DIM}, fopts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_get_features_116<<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, f_own.data_ptr<float>(), f_opp.data_ptr<float>());
  return {f_own, f_opp};
}

static std::vector<torch::Tensor> cuda_vec_rollout_continuous(
    int64_t handle, torch::Tensor own_t1, torch::Tensor opp_t1,
    torch::Tensor policy_w, int horizon, double gamma, double shaping_weight) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  const int N = pool->num_envs;
  const int P = (int)own_t1.size(1);
  auto o1 = own_t1.to(torch::kCUDA, torch::kFloat32).contiguous();
  auto e1 = opp_t1.to(torch::kCUDA, torch::kFloat32).contiguous();
  auto pw = policy_w.to(torch::kCUDA, torch::kFloat32).contiguous();
  TORCH_CHECK(pw.numel() == thorcuda::FAST_POL_PARAMS, "policy_w must have 9048 float32 params");
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto feat_own = torch::empty({N, P, thorcuda::FAST_FEAT_DIM}, fopts);
  auto feat_opp = torch::empty({N, P, thorcuda::FAST_FEAT_DIM}, fopts);
  auto ret      = torch::empty({N, P}, fopts);
  auto done     = torch::empty({N, P}, iopts);
  auto depth    = torch::empty({N, P}, iopts);
  const int total = N * P;
  const int threads = 128;
  const int blocks = (total + threads - 1) / threads;
  thorcuda::k_rollout_horizon_continuous<<<blocks, threads>>>(
      pool->d_envs, N, P, horizon, (float)gamma, (float)shaping_weight,
      o1.data_ptr<float>(), e1.data_ptr<float>(), pw.data_ptr<float>(),
      feat_own.data_ptr<float>(), feat_opp.data_ptr<float>(),
      ret.data_ptr<float>(), done.data_ptr<int32_t>(), depth.data_ptr<int32_t>());
  return {feat_own, feat_opp, ret, done, depth};
}

static std::vector<torch::Tensor> cuda_vec_step_continuous(
    int64_t handle, torch::Tensor own_act, torch::Tensor opp_act,
    double shaping_weight, int64_t next_seed_base) {
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto own = own_act.to(torch::kCUDA, torch::kFloat32).contiguous();
  auto opp = opp_act.to(torch::kCUDA, torch::kFloat32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto feat_own = torch::empty({pool->num_envs, thorcuda::FAST_FEAT_DIM}, fopts);
  auto feat_opp = torch::empty({pool->num_envs, thorcuda::FAST_FEAT_DIM}, fopts);
  auto rew  = torch::empty({pool->num_envs}, fopts);
  auto done = torch::empty({pool->num_envs}, iopts);
  auto win  = torch::empty({pool->num_envs}, iopts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_step_continuous<<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, own.data_ptr<float>(), opp.data_ptr<float>(),
      (float)shaping_weight, (uint32_t)next_seed_base,
      feat_own.data_ptr<float>(), feat_opp.data_ptr<float>(),
      rew.data_ptr<float>(), done.data_ptr<int32_t>(), win.data_ptr<int32_t>());
  return {feat_own, feat_opp, rew, done, win};
}

template <bool V8_GEOM, bool V10_FEAT = false>
static std::vector<torch::Tensor> cuda_vec_get_obs_v7_impl(int64_t handle) {
  constexpr int OBS_D = V10_FEAT ? 28 : thorcuda::V7_OBS_DIM;
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto o_own = torch::empty({pool->num_envs, 12, OBS_D}, fopts);
  auto o_opp = torch::empty({pool->num_envs, 12, OBS_D}, fopts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_get_obs_v7<V8_GEOM, V10_FEAT><<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, o_own.data_ptr<float>(), o_opp.data_ptr<float>());
  return {o_own, o_opp};
}

template <bool V8_GEOM, bool V10_FEAT = false>
static std::vector<torch::Tensor> cuda_vec_step_v7_selfplay_impl(
    int64_t handle, torch::Tensor own_act, torch::Tensor opp_act,
    double shaping_weight, int64_t next_seed_base) {
  constexpr int OBS_D = V10_FEAT ? 28 : thorcuda::V7_OBS_DIM;
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  auto own = own_act.to(torch::kCUDA, torch::kInt32).contiguous();
  auto opp = opp_act.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto o_own = torch::empty({pool->num_envs, 12, OBS_D}, fopts);
  auto o_opp = torch::empty({pool->num_envs, 12, OBS_D}, fopts);
  auto rew   = torch::empty({pool->num_envs}, fopts);
  auto done  = torch::empty({pool->num_envs}, iopts);
  auto win   = torch::empty({pool->num_envs}, iopts);
  const int threads = 128;
  const int blocks = (pool->num_envs + threads - 1) / threads;
  thorcuda::k_vec_step_v7_selfplay<V8_GEOM, V10_FEAT><<<blocks, threads>>>(
      pool->d_envs, pool->num_envs, own.data_ptr<int32_t>(), opp.data_ptr<int32_t>(),
      (float)shaping_weight, (uint32_t)next_seed_base,
      o_own.data_ptr<float>(), o_opp.data_ptr<float>(),
      rew.data_ptr<float>(), done.data_ptr<int32_t>(), win.data_ptr<int32_t>());
  return {o_own, o_opp, rew, done, win};
}

template <bool V8_GEOM, bool V10_FEAT = false>
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v7_impl(
    int64_t handle, torch::Tensor own_act_k, torch::Tensor opp_act_m, double shaping_weight) {
  constexpr int OBS_D = V10_FEAT ? 28 : thorcuda::V7_OBS_DIM;
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  const int N = pool->num_envs;
  const int K = (int)own_act_k.size(1);
  const int M = (int)opp_act_m.size(1);
  auto own = own_act_k.to(torch::kCUDA, torch::kInt32).contiguous();
  auto opp = opp_act_m.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto o_own = torch::empty({N, K, M, 12, OBS_D}, fopts);
  auto o_opp = torch::empty({N, K, M, 12, OBS_D}, fopts);
  auto rew   = torch::empty({N, K, M}, fopts);
  auto done  = torch::empty({N, K, M}, iopts);
  const int total = N * K * M;
  const int threads = 128;
  const int blocks = (total + threads - 1) / threads;
  thorcuda::k_vec_eval_pairs_v7<V8_GEOM, V10_FEAT><<<blocks, threads>>>(
      pool->d_envs, N, K, M, own.data_ptr<int32_t>(), opp.data_ptr<int32_t>(), (float)shaping_weight,
      o_own.data_ptr<float>(), o_opp.data_ptr<float>(), rew.data_ptr<float>(), done.data_ptr<int32_t>());
  return {o_own, o_opp, rew, done};
}

template <bool V8_GEOM, bool V10_FEAT = false>
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v7_h2_impl(
    int64_t handle, torch::Tensor own_t1, torch::Tensor opp_t1,
    torch::Tensor own_t2, torch::Tensor opp_t2, double shaping_weight) {
  constexpr int OBS_D = V10_FEAT ? 28 : thorcuda::V7_OBS_DIM;
  auto* pool = reinterpret_cast<thorcuda::CudaVecPool*>(handle);
  const int N = pool->num_envs;
  const int P = (int)own_t1.size(1);
  auto o1 = own_t1.to(torch::kCUDA, torch::kInt32).contiguous();
  auto e1 = opp_t1.to(torch::kCUDA, torch::kInt32).contiguous();
  auto o2 = own_t2.to(torch::kCUDA, torch::kInt32).contiguous();
  auto e2 = opp_t2.to(torch::kCUDA, torch::kInt32).contiguous();
  auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto o_own2 = torch::empty({N, P, 12, OBS_D}, fopts);
  auto o_opp2 = torch::empty({N, P, 12, OBS_D}, fopts);
  auto rew2   = torch::empty({N, P}, fopts);
  auto done2  = torch::empty({N, P}, iopts);
  const int total = N * P;
  const int threads = 128;
  const int blocks = (total + threads - 1) / threads;
  thorcuda::k_vec_eval_pairs_v7_h2<V8_GEOM, V10_FEAT><<<blocks, threads>>>(
      pool->d_envs, N, P, o1.data_ptr<int32_t>(), e1.data_ptr<int32_t>(),
      o2.data_ptr<int32_t>(), e2.data_ptr<int32_t>(), (float)shaping_weight,
      o_own2.data_ptr<float>(), o_opp2.data_ptr<float>(), rew2.data_ptr<float>(), done2.data_ptr<int32_t>());
  return {o_own2, o_opp2, rew2, done2};
}

static std::vector<torch::Tensor> cuda_vec_get_obs_v7(int64_t h) { return cuda_vec_get_obs_v7_impl<false, false>(h); }
static std::vector<torch::Tensor> cuda_vec_step_v7_selfplay(int64_t h, torch::Tensor a, torch::Tensor b, double s, int64_t sd) { return cuda_vec_step_v7_selfplay_impl<false, false>(h, a, b, s, sd); }
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v7(int64_t h, torch::Tensor a, torch::Tensor b, double s) { return cuda_vec_eval_pairs_v7_impl<false, false>(h, a, b, s); }
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v7_h2(int64_t h, torch::Tensor a1, torch::Tensor b1, torch::Tensor a2, torch::Tensor b2, double s) { return cuda_vec_eval_pairs_v7_h2_impl<false, false>(h, a1, b1, a2, b2, s); }

static std::vector<torch::Tensor> cuda_vec_get_obs_v8(int64_t h) { return cuda_vec_get_obs_v7_impl<true, false>(h); }
static std::vector<torch::Tensor> cuda_vec_step_v8_selfplay(int64_t h, torch::Tensor a, torch::Tensor b, double s, int64_t sd) { return cuda_vec_step_v7_selfplay_impl<true, false>(h, a, b, s, sd); }
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v8(int64_t h, torch::Tensor a, torch::Tensor b, double s) { return cuda_vec_eval_pairs_v7_impl<true, false>(h, a, b, s); }
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v8_h2(int64_t h, torch::Tensor a1, torch::Tensor b1, torch::Tensor a2, torch::Tensor b2, double s) { return cuda_vec_eval_pairs_v7_h2_impl<true, false>(h, a1, b1, a2, b2, s); }

static std::vector<torch::Tensor> cuda_vec_get_obs_v10(int64_t h) { return cuda_vec_get_obs_v7_impl<true, true>(h); }
static std::vector<torch::Tensor> cuda_vec_step_v10_selfplay(int64_t h, torch::Tensor a, torch::Tensor b, double s, int64_t sd) { return cuda_vec_step_v7_selfplay_impl<true, true>(h, a, b, s, sd); }
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v10(int64_t h, torch::Tensor a, torch::Tensor b, double s) { return cuda_vec_eval_pairs_v7_impl<true, true>(h, a, b, s); }
static std::vector<torch::Tensor> cuda_vec_eval_pairs_v10_h2(int64_t h, torch::Tensor a1, torch::Tensor b1, torch::Tensor a2, torch::Tensor b2, double s) { return cuda_vec_eval_pairs_v7_h2_impl<true, true>(h, a1, b1, a2, b2, s); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cuda_vec_create", &cuda_vec_create, "Create GPU-resident Thorvarium env pool");
  m.def("cuda_vec_destroy", &cuda_vec_destroy, "Destroy GPU-resident Thorvarium env pool");
  m.def("cuda_vec_reset", &cuda_vec_reset, "Reset GPU env pool");
  m.def("cuda_vec_get_opp_obs", &cuda_vec_get_opp_obs, "Get opponent obs on GPU");
  m.def("cuda_vec_get_features_116", &cuda_vec_get_features_116, "Get 116-dim features for own & opp teams on GPU");
  m.def("cuda_vec_step", &cuda_vec_step, "Step GPU env pool vs bot");
  m.def("cuda_vec_step_selfplay", &cuda_vec_step_selfplay, "Step GPU env pool selfplay");
  m.def("cuda_vec_eval_pairs", &cuda_vec_eval_pairs, "Eval KxM action pairs on GPU");
  m.def("cuda_vec_eval_pairs_h2", &cuda_vec_eval_pairs_h2, "Eval 2-ply H=2 pairs on GPU");
  m.def("cuda_vec_rollout_continuous", &cuda_vec_rollout_continuous, "Fused multi-turn H=1..8 continuous rollout with SMEM FastRolloutPolicy");
  m.def("cuda_vec_step_continuous", &cuda_vec_step_continuous, "Step GPU env pool with continuous actions");
  m.def("cuda_vec_get_obs_v7", &cuda_vec_get_obs_v7, "Get ThorNet-v7 12x24 entity obs on GPU");
  m.def("cuda_vec_step_v7_selfplay", &cuda_vec_step_v7_selfplay, "Step GPU env pool with ThorNet-v7 33/3/9/2 actions");
  m.def("cuda_vec_eval_pairs_v7", &cuda_vec_eval_pairs_v7, "Eval KxM ThorNet-v7 action pairs on GPU");
  m.def("cuda_vec_eval_pairs_v7_h2", &cuda_vec_eval_pairs_v7_h2, "Eval 2-ply H=2 ThorNet-v7 pairs on GPU");
  m.def("cuda_vec_get_obs_v8", &cuda_vec_get_obs_v8, "Get ThorNet-v8 12x24 entity obs (with obstacle AABB geometry) on GPU");
  m.def("cuda_vec_step_v8_selfplay", &cuda_vec_step_v8_selfplay, "Step GPU env pool with ThorNet-v8 actions");
  m.def("cuda_vec_eval_pairs_v8", &cuda_vec_eval_pairs_v8, "Eval KxM ThorNet-v8 action pairs on GPU");
  m.def("cuda_vec_eval_pairs_v8_h2", &cuda_vec_eval_pairs_v8_h2, "Eval 2-ply H=2 ThorNet-v8 pairs on GPU");
  m.def("cuda_vec_get_obs_v10", &cuda_vec_get_obs_v10, "Get ThorNet-v10 12x28 entity obs (side, ship3, edge_dist, k>=1 cover) on GPU");
  m.def("cuda_vec_step_v10_selfplay", &cuda_vec_step_v10_selfplay, "Step GPU env pool with ThorNet-v10 actions");
  m.def("cuda_vec_eval_pairs_v10", &cuda_vec_eval_pairs_v10, "Eval KxM ThorNet-v10 action pairs on GPU");
  m.def("cuda_vec_eval_pairs_v10_h2", &cuda_vec_eval_pairs_v10_h2, "Eval 2-ply H=2 ThorNet-v10 pairs on GPU");
}
