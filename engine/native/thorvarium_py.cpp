#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// Reutiliza exatamente as mesmas constantes e física v2 de thorvarium_native.cpp
namespace thorpy {

static constexpr double PI = 3.14159265358979323846;
static constexpr double DEG_TO_RAD = PI / 180.0;
static constexpr double ARENA_MIN_X = 41.0;
static constexpr double ARENA_MIN_Y = 43.0;
static constexpr double ARENA_WIDTH = 620.0;
static constexpr double ARENA_HEIGHT = 470.0;
static constexpr double ARENA_MAX_X = ARENA_MIN_X + ARENA_WIDTH;
static constexpr double ARENA_MAX_Y = ARENA_MIN_Y + ARENA_HEIGHT;

static constexpr int TOTAL_SHIPS = 6;
static constexpr int SIM_STEPS = 50;
static constexpr int MOVEMENT_FRAMES = 49;
static constexpr int LASER_START_STEP = 13;
static constexpr int LASER_END_STEP = 17;
static constexpr int POST_TURN_TICKS = 30;

static constexpr double VTORPEDO = 10.0;
static constexpr double DANOTORPEDO = 300.0;
static constexpr double DANOGRANADA = 200.0;
static constexpr double DANOASTEROIDE = 20.0;
static constexpr double DANOLASER = 20.0;
static constexpr double DANOAUTODESTRUCT = 800.0;

static constexpr int W_NONE = 0;
static constexpr int W_LASER = 1;
static constexpr int W_TORPEDO = 2;
static constexpr int W_TRIPLE_TORPEDO = 3;
static constexpr int W_SHIELD = 4;
static constexpr int W_CLOAK = 5;
static constexpr int W_AUTODESTRUCT = 6;
static constexpr int W_EMP = 7;
static constexpr int W_GRENADE = 8;

struct AABB { double xmin, xmax, ymin, ymax; };
struct ShipModelSpec { double centro_ty; AABB bounds; double speed; double max_hp; };

static constexpr ShipModelSpec MODEL_SPECS[6] = {
  {0.0, {0, 0, 0, 0}, 240.0, 800.0},
  {1.25, {-13.2, 13.25, -12.8, 12.75}, 360.0, 400.0},
  {1.25, {-14.1, 14.15, -12.05, 12.0}, 300.0, 600.0},
  {0.0, {-12.55, 12.6, -14.65, 14.6}, 240.0, 800.0},
  {0.0, {-11.95, 11.95, -13.25, 13.3}, 180.0, 1000.0},
  {1.25, {-14.0, 14.0, -14.8, 14.8}, 120.0, 1200.0},
};

static constexpr double NAVE_OFF_TX = -0.6;
static constexpr double NAVE_OFF_TY = -5.75;
static constexpr AABB CENTRO_BOUNDS = {-8.85, 8.85, -8.85, 8.85};
static constexpr AABB TORP_BOLA_BOUNDS = {-7.15, 7.15, -7.15, 7.15};
static constexpr double TRIPLE_SCALE = 0.8;
static constexpr AABB LASER_GAMBI_BOUNDS = {-1.0, 1.0, -1.0, 1.0};
static constexpr double LASER_GAMBI_TY[23] = {
  29.0, 63.8, 98.6, 133.4, 168.2, 203.0, 237.8, 272.6, 307.4, 342.2,
  377.0, 411.8, 446.6, 481.4, 516.2, 551.0, 593.05, 626.65, 660.25,
  693.85, 727.45, 761.05, 794.65
};
static constexpr AABB GRAN_FLIGHT_BOUNDS = {-3.05, 3.05, -3.05, 3.05};
static constexpr AABB GRAN_EXP_BOUNDS = {-24.8, 24.65, -24.65, 24.75};
static constexpr double GRAN_EXP_SCALES[11] = {
  0.1999969482421875, 0.5099945068359375, 0.8199920654296875,
  1.1299896240234375, 1.4399871826171875, 1.3520050048828125,
  1.264007568359375, 1.1760101318359375, 1.0880126953125,
  1.0, 0.1999969482421875
};
static constexpr AABB AUTODESTRUCT_BOUNDS = {-48.5, 48.5, -48.5, 48.5};
static constexpr AABB EMP_BOUNDS = {-50.5, 69.65, -61.2, 58.95};
static constexpr AABB BH_BOUNDS = {
  4.0002593994140625, 64.00001525878906,
  4.0002593994140625, 64.00018310546875
};
struct AstFrameSpec { double sx, sy, tx, ty; };
static constexpr AstFrameSpec AST_FRAMES[6] = {
  {1.0, 1.0, 16.05, 17.1}, {1.0, 1.0, 16.05, 17.1},
  {0.583251953125, 0.66619873046875, 0.15, 5.15},
  {0.583251953125, 0.7513275146484375, 9.05, 8.5},
  {0.4024810791015625, 0.5569000244140625, 2.95, 1.25},
  {0.7352447509765625, 0.673187255859375, 3.45, 4.05},
};

struct Rng {
  uint32_t a;
  explicit Rng(uint32_t s = 1u) : a(s ? s : 1u) {}
  double next() {
    a += 0x6D2B79F5u;
    uint32_t t = (a ^ (a >> 15)) * (1u | a);
    t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
    return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
  }
  int rand_int(int lo, int hi) {
    return lo + static_cast<int>(next() * (hi - lo + 1));
  }
};

inline double quantize_twips(double px) { return std::trunc(px * 20.0) / 20.0; }
inline double flash_rotation_deg(double dx, double dy) { return (-180.0 * std::atan2(dx, dy)) / PI; }
inline bool aabb_intersects(const AABB& a, const AABB& b) {
  return a.xmin <= b.xmax && a.xmax >= b.xmin && a.ymin <= b.ymax && a.ymax >= b.ymin;
}
inline AABB transform_rect_to_aabb_cs(const AABB& rect, double x, double y, double c, double s, double scale) {
  const double x0 = rect.xmin * scale, x1 = rect.xmax * scale;
  const double y0 = rect.ymin * scale, y1 = rect.ymax * scale;
  const double gx0 = x + x0 * c - y0 * s, gy0 = y + x0 * s + y0 * c;
  const double gx1 = x + x1 * c - y0 * s, gy1 = y + x1 * s + y0 * c;
  const double gx2 = x + x0 * c - y1 * s, gy2 = y + x0 * s + y1 * c;
  const double gx3 = x + x1 * c - y1 * s, gy3 = y + x1 * s + y1 * c;
  return {
    quantize_twips(std::min({gx0, gx1, gx2, gx3})),
    quantize_twips(std::max({gx0, gx1, gx2, gx3})),
    quantize_twips(std::min({gy0, gy1, gy2, gy3})),
    quantize_twips(std::max({gy0, gy1, gy2, gy3})),
  };
}

inline AABB transform_rect_to_aabb(const AABB& rect, double x, double y, double rotation, double scale) {
  const double rad = rotation * DEG_TO_RAD;
  return transform_rect_to_aabb_cs(rect, x, y, std::cos(rad), std::sin(rad), scale);
}

struct Ship {
  int id, team, model, arma1, arma2;
  double hp, max_hp, speed, x, y, prev_x, prev_y, rotation;
  bool alive, shield, cloaked, can_cloak, disabled;
  int exploding_ticks;
  double prev_dx, prev_dy, prev_hp;
  int last_arma;
};

struct Asteroid { double x, y; int frame; AABB aabb; };

struct State {
  int round, outcome, cenario, n_asteroids;
  bool has_bh;
  double bh_x, bh_y;
  AABB bh_aabb;
  Asteroid asteroids[6];
  Ship ships[7];
};

struct Move { int ship_id; double x, y, rotation; int arma; double tx, ty; bool present; };

inline AABB get_ship_nave_aabb(const Ship& ship) {
  const int m = (ship.model >= 1 && ship.model <= 5) ? ship.model : 3;
  const auto& ms = MODEL_SPECS[m];
  const AABB local = {
    std::min(ms.bounds.xmin, CENTRO_BOUNDS.xmin),
    std::max(ms.bounds.xmax, CENTRO_BOUNDS.xmax),
    std::min(ms.bounds.ymin, CENTRO_BOUNDS.ymin + ms.centro_ty),
    std::max(ms.bounds.ymax, CENTRO_BOUNDS.ymax + ms.centro_ty),
  };
  return transform_rect_to_aabb(local, ship.x + NAVE_OFF_TX, ship.y + NAVE_OFF_TY, ship.rotation, 1.0);
}

inline AABB get_ship_centro_aabb(const Ship& ship) {
  const int m = (ship.model >= 1 && ship.model <= 5) ? ship.model : 3;
  const auto& ms = MODEL_SPECS[m];
  const AABB local = {CENTRO_BOUNDS.xmin, CENTRO_BOUNDS.xmax, CENTRO_BOUNDS.ymin + ms.centro_ty, CENTRO_BOUNDS.ymax + ms.centro_ty};
  return transform_rect_to_aabb(local, ship.x + NAVE_OFF_TX, ship.y + NAVE_OFF_TY, ship.rotation, 1.0);
}

inline void trigger_atualiza_energia(Ship& s) {
  if (!s.alive) return;
  if (!(0.0 < (s.hp / s.max_hp) * 100.0) && s.exploding_ticks == 0) s.exploding_ticks = 1;
}

void resolve_turn(State& st, const Move moves[7], Rng* bh_rng = nullptr) {
  double dx[7] = {0}, dy[7] = {0}, ord_tx[7] = {0}, ord_ty[7] = {0};
  int ord_arma[7] = {0};
  for (int i = 1; i <= 6; ++i) {
    if (st.ships[i].alive) {
      st.ships[i].prev_dx = st.ships[i].x - st.ships[i].prev_x;
      st.ships[i].prev_dy = st.ships[i].y - st.ships[i].prev_y;
      st.ships[i].prev_hp = st.ships[i].hp;
    }
  }
  struct Torpedo { int shooter; double x, y, rotation, c, s, scale, bola_y, dano; bool active; };
  struct Granada { int shooter; double x, y, rotation, c, s, bola_y, vgranada, dano; uint8_t hit_mask; int exploding_frame; bool active; };
  struct Laser { int shooter; double x, y, p2x, p2y, rotation, dano; bool active; };

  Torpedo torps[18]; int n_torps = 0;
  Granada grans[6]; int n_grans = 0;
  Laser lasers[7]; for (int i = 1; i <= 6; ++i) lasers[i].active = false;

  AABB ship_nave_rel[7], ship_centro_rel[7], ship_nave_cache[7];
  auto precompute_ship_rel = [&](int i) {
    const Ship& s = st.ships[i];
    const int m = (s.model >= 1 && s.model <= 5) ? s.model : 3;
    const auto& ms = MODEL_SPECS[m];
    const double rad = s.rotation * DEG_TO_RAD;
    const double c = std::cos(rad), sn = std::sin(rad);
    auto rot_b = [&](const AABB& loc) -> AABB {
      const double x0 = loc.xmin, x1 = loc.xmax, y0 = loc.ymin, y1 = loc.ymax;
      const double gx0 = NAVE_OFF_TX + x0 * c - y0 * sn, gy0 = NAVE_OFF_TY + x0 * sn + y0 * c;
      const double gx1 = NAVE_OFF_TX + x1 * c - y0 * sn, gy1 = NAVE_OFF_TY + x1 * sn + y0 * c;
      const double gx2 = NAVE_OFF_TX + x0 * c - y1 * sn, gy2 = NAVE_OFF_TY + x0 * sn + y1 * c;
      const double gx3 = NAVE_OFF_TX + x1 * c - y1 * sn, gy3 = NAVE_OFF_TY + x1 * sn + y1 * c;
      return {std::min({gx0, gx1, gx2, gx3}), std::max({gx0, gx1, gx2, gx3}),
              std::min({gy0, gy1, gy2, gy3}), std::max({gy0, gy1, gy2, gy3})};
    };
    ship_nave_rel[i] = rot_b({std::min(ms.bounds.xmin, CENTRO_BOUNDS.xmin), std::max(ms.bounds.xmax, CENTRO_BOUNDS.xmax),
                              std::min(ms.bounds.ymin, CENTRO_BOUNDS.ymin + ms.centro_ty), std::max(ms.bounds.ymax, CENTRO_BOUNDS.ymax + ms.centro_ty)});
    ship_centro_rel[i] = rot_b({CENTRO_BOUNDS.xmin, CENTRO_BOUNDS.xmax, CENTRO_BOUNDS.ymin + ms.centro_ty, CENTRO_BOUNDS.ymax + ms.centro_ty});
    ship_nave_cache[i] = {quantize_twips(s.x + ship_nave_rel[i].xmin), quantize_twips(s.x + ship_nave_rel[i].xmax),
                          quantize_twips(s.y + ship_nave_rel[i].ymin), quantize_twips(s.y + ship_nave_rel[i].ymax)};
  };
  auto update_ship_nave = [&](int i) {
    const Ship& s = st.ships[i]; const AABB& r = ship_nave_rel[i];
    ship_nave_cache[i] = {quantize_twips(s.x + r.xmin), quantize_twips(s.x + r.xmax), quantize_twips(s.y + r.ymin), quantize_twips(s.y + r.ymax)};
  };
  auto fast_ship_centro = [&](int i) -> AABB {
    const Ship& s = st.ships[i]; const AABB& r = ship_centro_rel[i];
    return {quantize_twips(s.x + r.xmin), quantize_twips(s.x + r.xmax), quantize_twips(s.y + r.ymin), quantize_twips(s.y + r.ymax)};
  };

  auto advance_exp = [&]() {
    for (int i = 1; i <= 6; ++i) {
      Ship& s = st.ships[i];
      if (!s.alive || s.exploding_ticks == 0) continue;
      if (++s.exploding_ticks >= 6) { s.alive = false; if (s.hp < 0) s.hp = 0; lasers[i].active = false; }
    }
  };

  for (int i = 1; i <= 6; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    s.prev_x = s.x; s.prev_y = s.y; s.disabled = false;
    const Move& m = moves[i];
    if (!m.present) { s.shield = false; s.cloaked = false; ord_arma[i] = W_NONE; precompute_ship_rel(i); continue; }
    s.rotation = m.rotation;
    s.cloaked = (m.arma == W_CLOAK && s.can_cloak);
    s.can_cloak = !s.cloaked;
    dx[i] = m.x - s.x; dy[i] = m.y - s.y;
    ord_arma[i] = m.arma; ord_tx[i] = m.tx; ord_ty[i] = m.ty;
    precompute_ship_rel(i);
  }

  for (int i = 1; i <= 6; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    if (ord_arma[i] == W_TORPEDO) {
      const double rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y), rad = rot * DEG_TO_RAD;
      torps[n_torps++] = {i, s.x, s.y, rot, std::cos(rad), std::sin(rad), 1.0, 0.0, DANOTORPEDO, true};
    } else if (ord_arma[i] == W_GRENADE) {
      const double rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y), rad = rot * DEG_TO_RAD;
      grans[n_grans++] = {i, s.x, s.y, rot, std::cos(rad), std::sin(rad), 0.0, std::hypot(ord_tx[i] - s.x, ord_ty[i] - s.y) / SIM_STEPS, DANOGRANADA, 0, 0, true};
    } else if (ord_arma[i] == W_TRIPLE_TORPEDO) {
      const double br = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      for (int j = 0; j < 3; ++j) {
        const double rot = -30.0 + 30.0 * j + br, rad = rot * DEG_TO_RAD;
        torps[n_torps++] = {i, s.x, s.y, rot, std::cos(rad), std::sin(rad), TRIPLE_SCALE, 0.0, DANOTORPEDO / 3.0, true};
      }
    } else if (ord_arma[i] == W_SHIELD) s.shield = true;
  }

  auto step_grans = [&]() {
    for (int g = 0; g < n_grans; ++g) {
      Granada& gran = grans[g];
      if (!gran.active) continue;
      gran.bola_y = quantize_twips(gran.bola_y + gran.vgranada);
      AABB lb = GRAN_FLIGHT_BOUNDS;
      if (gran.exploding_frame >= 2) {
        if (gran.exploding_frame >= 13) { gran.active = false; continue; }
        const double sc = GRAN_EXP_SCALES[std::min(10, gran.exploding_frame - 2)];
        lb = {GRAN_EXP_BOUNDS.xmin * sc, GRAN_EXP_BOUNDS.xmax * sc, GRAN_EXP_BOUNDS.ymin * sc, GRAN_EXP_BOUNDS.ymax * sc};
      }
      const AABB ga = transform_rect_to_aabb_cs({lb.xmin, lb.xmax, lb.ymin + gran.bola_y, lb.ymax + gran.bola_y}, gran.x, gran.y, gran.c, gran.s, 1.0);
      for (int j = 1; j <= 6; ++j) {
        if (j == gran.shooter || !st.ships[j].alive || (gran.hit_mask & (1u << j))) continue;
        if (aabb_intersects(ga, ship_nave_cache[j])) {
          gran.hit_mask |= (1u << j);
          if (gran.exploding_frame == 0) gran.exploding_frame = 2;
          st.ships[j].hp -= gran.dano * (st.ships[j].shield ? 0.5 : 1.0);
          trigger_atualiza_energia(st.ships[j]);
        }
      }
      if (gran.exploding_frame >= 2 && ++gran.exploding_frame >= 13) gran.active = false;
    }
  };

  auto step_torps = [&]() {
    for (int t = 0; t < n_torps; ++t) {
      Torpedo& torp = torps[t];
      if (!torp.active) continue;
      torp.bola_y = quantize_twips(torp.bola_y + VTORPEDO);
      const AABB ta = transform_rect_to_aabb_cs({TORP_BOLA_BOUNDS.xmin, TORP_BOLA_BOUNDS.xmax, TORP_BOLA_BOUNDS.ymin + torp.bola_y, TORP_BOLA_BOUNDS.ymax + torp.bola_y}, torp.x, torp.y, torp.c, torp.s, torp.scale);
      if (ta.xmin > ARENA_MAX_X + 250.0 || ta.xmax < ARENA_MIN_X - 250.0 || ta.ymin > ARENA_MAX_Y + 250.0 || ta.ymax < ARENA_MIN_Y - 250.0) { torp.active = false; continue; }
      bool hit = false;
      for (int j = 1; j <= 6; ++j) {
        if (j == torp.shooter || !st.ships[j].alive) continue;
        if (aabb_intersects(ta, ship_nave_cache[j])) {
          st.ships[j].hp -= torp.dano * (st.ships[j].shield ? 0.5 : 1.0);
          trigger_atualiza_energia(st.ships[j]);
          torp.active = false; hit = true; break;
        }
      }
      if (!hit && st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) if (aabb_intersects(ta, st.asteroids[k].aabb)) { torp.active = false; break; }
      }
    }
  };

  for (int step = 1; step <= MOVEMENT_FRAMES; ++step) {
    if (step == LASER_START_STEP) {
      for (int i = 1; i <= 6; ++i) if (st.ships[i].alive && ord_arma[i] == W_LASER)
        lasers[i] = {i, st.ships[i].x, st.ships[i].y, ord_tx[i], ord_ty[i], flash_rotation_deg(ord_tx[i] - st.ships[i].x, ord_ty[i] - st.ships[i].y), DANOLASER, true};
    }
    if (step == LASER_END_STEP + 1) for (int i = 1; i <= 6; ++i) lasers[i].active = false;
    step_torps(); step_grans();
    for (int i = 1; i <= 6; ++i) {
      if (!lasers[i].active || !st.ships[i].alive) continue;
      lasers[i].x = st.ships[i].x; lasers[i].y = st.ships[i].y;
      lasers[i].rotation = flash_rotation_deg(lasers[i].p2x - lasers[i].x, lasers[i].p2y - lasers[i].y);
      const double lrad = lasers[i].rotation * DEG_TO_RAD, lc = std::cos(lrad), ls = std::sin(lrad);
      for (int j = 1; j <= 6; ++j) {
        if (j == i || !st.ships[j].alive) continue;
        const AABB& ta = ship_nave_cache[j];
        for (int g = 0; g < 23; ++g) {
          const double ty = LASER_GAMBI_TY[g];
          if (aabb_intersects(transform_rect_to_aabb_cs({-1, 1, ty - 1, ty + 1}, lasers[i].x, lasers[i].y, lc, ls, 1.0), ta)) {
            st.ships[j].hp -= lasers[i].dano * (st.ships[j].shield ? 0.5 : 1.0);
            trigger_atualiza_energia(st.ships[j]);
            break;
          }
        }
      }
    }
    for (int i = 1; i <= 6; ++i) {
      Ship& si = st.ships[i];
      if (!si.alive) continue;
      si.x = quantize_twips(si.x + dx[i] / SIM_STEPS);
      si.y = quantize_twips(si.y + dy[i] / SIM_STEPS);
      update_ship_nave(i);
      const AABB ci = fast_ship_centro(i);
      for (int j = 1; j <= 6; ++j) {
        if (i == j || !st.ships[j].alive) continue;
        if (aabb_intersects(ci, ship_nave_cache[j])) {
          si.hp -= st.ships[j].max_hp / 100.0; trigger_atualiza_energia(si);
          st.ships[j].hp -= si.max_hp / 100.0; trigger_atualiza_energia(st.ships[j]);
        }
      }
      if (st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) if (aabb_intersects(ci, st.asteroids[k].aabb)) { si.hp -= DANOASTEROIDE; trigger_atualiza_energia(si); }
      }
      if (st.cenario == 2 && st.has_bh && aabb_intersects(ci, st.bh_aabb)) {
        // Black hole teleport to a random safe position inside the arena
        if (bh_rng) {
          si.x = std::round(ARENA_MIN_X + 30.0 + bh_rng->next() * (ARENA_WIDTH - 60.0));
          si.y = std::round(ARENA_MIN_Y + 30.0 + bh_rng->next() * (ARENA_HEIGHT - 60.0));
        } else {
          si.x = ARENA_MIN_X + ARENA_WIDTH * 0.5;
          si.y = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
        }
        dx[i] = 0.0;
        dy[i] = 0.0;
        update_ship_nave(i);
      }
    }
    advance_exp();
  }

  struct Burst { int shooter; double x, y, dano; int frame; };
  Burst ads[6]; int n_ads = 0; Burst emps[6]; int n_emps = 0;
  for (int i = 1; i <= 6; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    if (ord_arma[i] == W_SHIELD) s.shield = false;
    else if (ord_arma[i] == W_AUTODESTRUCT) { ads[n_ads++] = {i, s.x, s.y, DANOAUTODESTRUCT, 2}; s.hp = 0; s.alive = false; }
    else if (ord_arma[i] == W_EMP) emps[n_emps++] = {i, s.x, s.y, 0.0, 2};
    else if (ord_arma[i] == W_GRENADE) for (int g = 0; g < n_grans; ++g) if (grans[g].shooter == i && grans[g].active && grans[g].exploding_frame == 0) grans[g].exploding_frame = 2;
  }
  for (int i = 1; i <= 6; ++i) {
    if (!st.ships[i].alive) continue;
    const AABB ci = fast_ship_centro(i);
    for (int j = 1; j <= 6; ++j) {
      if (i == j || !st.ships[j].alive) continue;
      if (aabb_intersects(ci, ship_nave_cache[j])) {
        const double d = st.ships[j].shield ? 0.5 : 1.0;
        st.ships[i].hp -= st.ships[j].max_hp * d; trigger_atualiza_energia(st.ships[i]);
        st.ships[j].hp -= st.ships[i].max_hp * d; trigger_atualiza_energia(st.ships[j]);
      }
    }
  }
  for (int pt = 0; pt < POST_TURN_TICKS; ++pt) {
    for (int e = 0; e < n_emps; ++e) {
      if (emps[e].frame++ == 2) {
        const AABB eb = {emps[e].x + EMP_BOUNDS.xmin, emps[e].x + EMP_BOUNDS.xmax, emps[e].y + EMP_BOUNDS.ymin, emps[e].y + EMP_BOUNDS.ymax};
        for (int j = 1; j <= 6; ++j) if (st.ships[j].alive && aabb_intersects(eb, ship_nave_cache[j])) st.ships[j].disabled = true;
      }
    }
    for (int a = 0; a < n_ads; ++a) {
      if (ads[a].frame++ == 6) {
        const AABB ab = {ads[a].x + AUTODESTRUCT_BOUNDS.xmin, ads[a].x + AUTODESTRUCT_BOUNDS.xmax, ads[a].y + AUTODESTRUCT_BOUNDS.ymin, ads[a].y + AUTODESTRUCT_BOUNDS.ymax};
        for (int j = 1; j <= 6; ++j) if (st.ships[j].alive && aabb_intersects(ab, ship_nave_cache[j])) { st.ships[j].hp -= ads[a].dano; trigger_atualiza_energia(st.ships[j]); }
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
  for (int i = 1; i <= 6; ++i) if (st.ships[i].alive && st.ships[i].exploding_ticks > 0) { st.ships[i].alive = false; if (st.ships[i].hp < 0) st.ships[i].hp = 0; }

  for (int i = 1; i <= 6; ++i) {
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

// --- Vectorized Environment Pool for PyTorch (12 entity tokens x 16 features) ---
struct EnvSlot {
  State st;
  int team;
  int opp_mode; // 0=facil, 1=medio, 2=dificil
  Rng rng;
};

struct VecPool {
  int num_envs;
  int threads;
  std::vector<EnvSlot> envs;
};

static const int PRESET_LOADOUTS[10][3][3] = {
  // 0..5: Meta competitivo padrão (75% de peso)
  {{4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}},
  {{4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_SHIELD}},
  {{2, W_EMP, W_TORPEDO}, {3, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_SHIELD}},
  {{2, W_CLOAK, W_TORPEDO}, {3, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}},
  {{3, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_SHIELD}},
  {{5, W_LASER, W_GRENADE}, {5, W_LASER, W_GRENADE}, {5, W_LASER, W_GRENADE}},
  // 6..9: Generalização (M1 kiting/EMP, Torpedo Triplo, Autodestruição e Davi vs Golias)
  {{1, W_EMP, W_LASER}, {2, W_CLOAK, W_TORPEDO}, {3, W_TORPEDO, W_GRENADE}},
  {{3, W_TRIPLE_TORPEDO, W_GRENADE}, {4, W_TORPEDO, W_GRENADE}, {4, W_TRIPLE_TORPEDO, W_SHIELD}},
  {{1, W_LASER, W_EMP}, {1, W_LASER, W_EMP}, {1, W_LASER, W_EMP}},
  {{2, W_EMP, W_AUTODESTRUCT}, {4, W_TORPEDO, W_GRENADE}, {5, W_GRENADE, W_SHIELD}},
};

static constexpr double SPAWN_X[7] = {0, ARENA_MIN_X + 61, ARENA_MIN_X, ARENA_MIN_X, ARENA_MAX_X - 61, ARENA_MAX_X, ARENA_MAX_X};
static constexpr double SPAWN_Y[7] = {0, ARENA_MIN_Y, ARENA_MIN_Y, ARENA_MIN_Y + 61, ARENA_MAX_Y - 2, ARENA_MAX_Y - 2, ARENA_MAX_Y - 63};

void reset_env_slot(EnvSlot& slot, uint32_t seed, int opp_mode, int team) {
  slot.rng = Rng(seed);
  slot.team = team;
  slot.opp_mode = opp_mode;
  State& st = slot.st;
  std::memset(&st, 0, sizeof(State));
  st.round = 1;
  st.outcome = 0;
  const double sc_u = slot.rng.next();
  st.cenario = (sc_u < 0.55) ? 0 : ((sc_u < 0.85) ? 1 : 2);
  if (st.cenario == 1) {
    st.n_asteroids = slot.rng.rand_int(3, 5);
    for (int k = 0; k < st.n_asteroids; ++k) {
      const double ax = slot.rng.rand_int(110, 520);
      const double ay = slot.rng.rand_int(100, 390);
      const int fr = slot.rng.rand_int(1, 5);
      const auto& af = AST_FRAMES[fr];
      st.asteroids[k] = {ax, ay, fr, {ax + af.tx, ax + af.tx + 95.5 * af.sx, ay + af.ty, ay + af.ty + 71.6 * af.sy}};
    }
  } else if (st.cenario == 2) {
    st.has_bh = true;
    st.bh_x = slot.rng.rand_int(145, 465);
    st.bh_y = slot.rng.rand_int(105, 355);
    st.bh_aabb = {st.bh_x + BH_BOUNDS.xmin, st.bh_x + BH_BOUNDS.xmax, st.bh_y + BH_BOUNDS.ymin, st.bh_y + BH_BOUNDS.ymax};
  }
  auto pick_loadout = [&](bool allow_m5_bias) {
    if (allow_m5_bias && slot.rng.next() < 0.35) return 5;
    return (slot.rng.next() < 0.78) ? slot.rng.rand_int(0, 5) : slot.rng.rand_int(6, 9);
  };
  const int l1 = pick_loadout(false);
  const int l2 = pick_loadout(opp_mode >= 3);
  for (int i = 1; i <= 6; ++i) {
    const int tm = (i <= 3) ? 1 : 2;
    const int idx = (i - 1) % 3;
    const int lid = (tm == 1) ? l1 : l2;
    const int m = PRESET_LOADOUTS[lid][idx][0];
    st.ships[i] = {
      i, tm, m, PRESET_LOADOUTS[lid][idx][1], PRESET_LOADOUTS[lid][idx][2],
      MODEL_SPECS[m].max_hp, MODEL_SPECS[m].max_hp, MODEL_SPECS[m].speed,
      SPAWN_X[i], SPAWN_Y[i], SPAWN_X[i], SPAWN_Y[i], (tm == 1) ? 315.0 : 135.0,
      true, false, false, true, false, 0,
      0.0, 0.0, MODEL_SPECS[m].max_hp, W_NONE
    };
  }
}

static constexpr int OBS_FEAT_DIM = 20;
static constexpr int OBS_FLAT = 12 * OBS_FEAT_DIM; // 240 floats

void write_obs_12x20(const EnvSlot& slot, float* out) {
  std::memset(out, 0, sizeof(float) * OBS_FLAT);
  const State& st = slot.st;
  const double flip = (slot.team == 2) ? -1.0 : 1.0;
  const double cx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
  const double cy = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
  const double hw = ARENA_WIDTH * 0.5;
  const double hh = ARENA_HEIGHT * 0.5;
  const float r_norm = static_cast<float>(std::min(1.0, st.round / 30.0));

  const int own_base = (slot.team == 1) ? 1 : 4;
  const int opp_base = (slot.team == 1) ? 4 : 1;

  auto write_ship = [&](int tok, const Ship& s, bool is_enemy) {
    if (!s.alive) return;
    float* p = out + tok * OBS_FEAT_DIM;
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
    p[11] = (s.arma1 == W_TORPEDO || s.arma2 == W_TORPEDO || s.arma1 == W_TRIPLE_TORPEDO || s.arma2 == W_TRIPLE_TORPEDO) ? 1.0f : 0.0f;
    p[12] = (s.arma1 == W_GRENADE || s.arma2 == W_GRENADE) ? 1.0f : 0.0f;
    p[13] = (s.arma1 == W_EMP || s.arma2 == W_EMP) ? 1.0f : 0.0f;
    p[14] = (s.arma1 == W_SHIELD || s.arma2 == W_SHIELD) ? 1.0f : 0.0f;
    p[15] = r_norm;
    // v3 temporal features: previous velocity, last weapon fired, recent HP delta
    p[16] = static_cast<float>((s.prev_dx / 360.0) * flip);
    p[17] = static_cast<float>((s.prev_dy / 360.0) * flip);
    p[18] = static_cast<float>(s.last_arma / 8.0);
    p[19] = static_cast<float>((s.hp - s.prev_hp) / std::max(1.0, s.max_hp));
  };

  for (int i = 0; i < 3; ++i) {
    write_ship(i, st.ships[own_base + i], false);
    write_ship(3 + i, st.ships[opp_base + i], true);
  }
  if (st.cenario == 1) {
    for (int k = 1; k < st.n_asteroids && k <= 5; ++k) {
      float* p = out + (6 + (k - 1)) * OBS_FEAT_DIM;
      const double ax = (st.asteroids[k].aabb.xmin + st.asteroids[k].aabb.xmax) * 0.5;
      const double ay = (st.asteroids[k].aabb.ymin + st.asteroids[k].aabb.ymax) * 0.5;
      p[0] = 1.0f;
      p[1] = 0.0f; // asteroid
      p[3] = static_cast<float>(((ax - cx) / hw) * flip);
      p[4] = static_cast<float>(((ay - cy) / hh) * flip);
      p[15] = r_norm;
    }
  } else if (st.cenario == 2 && st.has_bh) {
    // 12th token (index 11): centro exato da hitbox do Buraco Negro (100% alinhado com alphastar_cpp.hpp!)
    float* p = out + 11 * OBS_FEAT_DIM;
    const double bx = (st.bh_aabb.xmin + st.bh_aabb.xmax) * 0.5;
    const double by = (st.bh_aabb.ymin + st.bh_aabb.ymax) * 0.5;
    p[0] = 1.0f;
    p[1] = 0.5f; // distinct entity type for black hole
    p[3] = static_cast<float>(((bx - cx) / hw) * flip);
    p[4] = static_cast<float>(((by - cy) / hh) * flip);
    p[15] = r_norm;
  }
}

void build_bot_opponent_moves(const State& st, int opp_team, int mode, Rng& rng, Move out[7]) {
  const int base = (opp_team == 1) ? 1 : 4;
  const int tgt_base = (opp_team == 1) ? 4 : 1;
  const double jitter = (mode == 0) ? 85.0 : (mode == 1) ? 35.0 : (mode == 2) ? 4.0 : 1.5;
  const double lead = (mode == 0) ? 0.0 : (mode == 1) ? 0.08 : (mode == 2) ? 0.16 : 0.25;

  // Focus target for dificil / meta_m5_mix
  int focus = -1; double best_hp = 1e18;
  for (int e = 0; e < 3; ++e) {
    const Ship& es = st.ships[tgt_base + e];
    if (es.alive && es.hp < best_hp) { best_hp = es.hp; focus = tgt_base + e; }
  }

  for (int k = 0; k < 3; ++k) {
    const int sid = base + k;
    const Ship& s = st.ships[sid];
    if (!s.alive) { out[sid].present = false; continue; }
    if (s.disabled || focus < 0) {
      out[sid] = {sid, std::round(s.x), std::round(s.y), std::round(s.rotation), W_NONE, std::round(s.x), std::round(s.y), true};
      continue;
    }
    int tid = focus;
    if (mode < 2) {
      double md = 1e18;
      for (int e = 0; e < 3; ++e) {
        const Ship& es = st.ships[tgt_base + e];
        if (!es.alive) continue;
        const double d = std::hypot(es.x - s.x, es.y - s.y);
        if (d < md) { md = d; tid = tgt_base + e; }
      }
    }
    const Ship& es = st.ships[tid];
    const double ang = std::atan2(es.y - s.y, es.x - s.x);
    const double strafe = (mode == 0) ? (ang + (rng.next() - 0.5) * 2.4) : (ang + ((rng.next() < 0.5 ? 1.0 : -1.0) * 1.15));
    const double step = s.speed * ((mode == 0) ? 0.65 : 0.85);
    const double nx = std::clamp(std::round(s.x + std::cos(strafe) * step), ARENA_MIN_X + 18.0, ARENA_MAX_X - 18.0);
    const double ny = std::clamp(std::round(s.y + std::sin(strafe) * step), ARENA_MIN_Y + 18.0, ARENA_MAX_Y - 18.0);
    const double tx = std::clamp(std::round(es.x + (es.x - es.prev_x) * lead + (rng.next() - 0.5) * 2.0 * jitter), ARENA_MIN_X, ARENA_MAX_X);
    const double ty = std::clamp(std::round(es.y + (es.y - es.prev_y) * lead + (rng.next() - 0.5) * 2.0 * jitter), ARENA_MIN_Y, ARENA_MAX_Y);
    int arma = (s.arma1 == W_TORPEDO || s.arma2 == W_TORPEDO) ? W_TORPEDO : s.arma1;
    if (mode >= 3) {
      const bool has_gren = (s.arma1 == W_GRENADE || s.arma2 == W_GRENADE);
      const bool has_emp = (s.arma1 == W_EMP || s.arma2 == W_EMP);
      const double dist_end = std::hypot(es.x - nx, es.y - ny);
      if (has_emp && dist_end < 65.0) arma = W_EMP;
      else if (has_gren && (st.cenario == 1 || arma != W_TORPEDO)) arma = W_GRENADE;
    } else if (mode == 0 && rng.next() < 0.5) {
      arma = s.arma2;
    }
    if (arma == W_CLOAK && !s.can_cloak) arma = (s.arma1 == W_CLOAK) ? s.arma2 : s.arma1;
    out[sid] = {sid, nx, ny, std::round(flash_rotation_deg(tx - nx, ty - ny)), arma, tx, ty, true};
  }
}

void decode_agent_actions(const State& st, int team, const int32_t* act_12, Move out[7]) {
  // act_12: 3 ships x [move_bin(0..31), tgt_idx(0..2), weapon_slot(0..1), aim_mode(0..8)]
  const double flip = (team == 2) ? -1.0 : 1.0;
  const int base = (team == 1) ? 1 : 4;
  const int opp_base = (team == 1) ? 4 : 1;

  int fallback_opp = -1;
  for (int e = 0; e < 3; ++e) if (st.ships[opp_base + e].alive) { fallback_opp = opp_base + e; break; }

  for (int k = 0; k < 3; ++k) {
    const int sid = base + k;
    const Ship& s = st.ships[sid];
    if (!s.alive) { out[sid].present = false; continue; }
    if (s.disabled || fallback_opp < 0) {
      out[sid] = {sid, std::round(s.x), std::round(s.y), std::round(s.rotation), W_NONE, std::round(s.x), std::round(s.y), true};
      continue;
    }
    const int bin = std::clamp(act_12[k * 4 + 0], 0, 63);
    const int ti = std::clamp(act_12[k * 4 + 1], 0, 2);
    const int ws = std::clamp(act_12[k * 4 + 2], 0, 1);
    const int am = std::clamp(act_12[k * 4 + 3], 0, 8);

    // 64 polar bins: 4 rings (0.20, 0.45, 0.72, 0.96) x 16 angles
    static constexpr double RINGS[4] = {0.20, 0.45, 0.72, 0.96};
    const double rad = RINGS[bin / 16];
    const double ang = ((bin % 16) / 16.0) * 2.0 * PI;
    double nx = std::clamp(s.x + std::cos(ang) * rad * flip * s.speed, ARENA_MIN_X, ARENA_MAX_X);
    double ny = std::clamp(s.y + std::sin(ang) * rad * flip * s.speed, ARENA_MIN_Y, ARENA_MAX_Y);
    const double d = std::hypot(nx - s.x, ny - s.y);
    if (d > s.speed && d > 1e-6) {
      nx = std::clamp(s.x + (nx - s.x) * (s.speed / d), ARENA_MIN_X, ARENA_MAX_X);
      ny = std::clamp(s.y + (ny - s.y) * (s.speed / d), ARENA_MIN_Y, ARENA_MAX_Y);
    }
    nx = std::round(nx); ny = std::round(ny);

    const int tid = st.ships[opp_base + ti].alive ? (opp_base + ti) : fallback_opp;
    const Ship& tgt = st.ships[tid];
    const double ex = tgt.cloaked ? tgt.prev_x : tgt.x;
    const double ey = tgt.cloaked ? tgt.prev_y : tgt.y;
    const double vx = ex - tgt.prev_x;
    const double vy = ey - tgt.prev_y;

    // 9 modos de mira preditiva: 0..3 velocity lead, 4..7 anti-strafe perpendicular, 8 anti-kite
    double aim_x = ex, aim_y = ey;
    if (am == 1) { aim_x = ex + vx * 0.25; aim_y = ey + vy * 0.25; }
    else if (am == 2) { aim_x = ex + vx * 0.55; aim_y = ey + vy * 0.55; }
    else if (am == 3) { aim_x = ex + vx * 0.90; aim_y = ey + vy * 0.90; }
    else if (am >= 4) {
      const double los_x = ex - s.x, los_y = ey - s.y;
      const double los_d = std::max(1.0, std::hypot(los_x, los_y));
      const double ux = los_x / los_d, uy = los_y / los_d;
      const double px = -uy, py = ux; // perpendicular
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
    out[sid] = {sid, nx, ny, std::round(flash_rotation_deg(tx - nx, ty - ny)), arma, tx, ty, true};
  }
}

} // namespace thorpy

#ifdef _WIN32
#define THORPY_API __declspec(dllexport)
#else
#define THORPY_API
#endif

extern "C" {

THORPY_API void* vec_create(int num_envs, int threads) {
  auto* pool = new thorpy::VecPool();
  pool->num_envs = std::max(1, num_envs);
  pool->threads = std::max(1, std::min(16, threads));
  pool->envs.resize(pool->num_envs);
  return pool;
}

THORPY_API void vec_destroy(void* handle) {
  delete static_cast<thorpy::VecPool*>(handle);
}

THORPY_API void vec_reset(void* handle, int opp_mode, uint32_t base_seed, float* obs_out) {
  auto* pool = static_cast<thorpy::VecPool*>(handle);
  #pragma omp parallel for schedule(static) if(pool->threads > 1) num_threads(pool->threads)
  for (int i = 0; i < pool->num_envs; ++i) {
    thorpy::reset_env_slot(pool->envs[i], base_seed + static_cast<uint32_t>(i) * 17u, opp_mode, (i % 2 == 0) ? 1 : 2);
    thorpy::write_obs_12x20(pool->envs[i], obs_out + i * thorpy::OBS_FLAT);
  }
}

THORPY_API void vec_get_opp_obs(void* handle, float* opp_obs_out) {
  auto* pool = static_cast<thorpy::VecPool*>(handle);
  #pragma omp parallel for schedule(static) if(pool->threads > 1) num_threads(pool->threads)
  for (int i = 0; i < pool->num_envs; ++i) {
    thorpy::EnvSlot opp_view = pool->envs[i];
    opp_view.team = (opp_view.team == 1) ? 2 : 1;
    thorpy::write_obs_12x20(opp_view, opp_obs_out + i * thorpy::OBS_FLAT);
  }
}

THORPY_API void vec_step(
  void* handle,
  const int32_t* actions_in, // [num_envs * 12]
  int opp_mode,
  uint32_t next_seed_base,
  float* obs_out,            // [num_envs * 192]
  float* rew_out,            // [num_envs]
  int32_t* done_out,         // [num_envs]
  int32_t* win_out           // [num_envs]
) {
  auto* pool = static_cast<thorpy::VecPool*>(handle);
  #pragma omp parallel for schedule(static) if(pool->threads > 1) num_threads(pool->threads)
  for (int i = 0; i < pool->num_envs; ++i) {
    auto& slot = pool->envs[i];
    const int tm = slot.team;
    const int opp_tm = (tm == 1) ? 2 : 1;

    double hp_own_0 = 0.0, hp_opp_0 = 0.0;
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_0 += slot.st.ships[s].hp;
      else hp_opp_0 += slot.st.ships[s].hp;
    }

    thorpy::Move combined[7];
    for (int s = 0; s <= 6; ++s) combined[s].present = false;
    thorpy::decode_agent_actions(slot.st, tm, actions_in + i * 12, combined);
    thorpy::build_bot_opponent_moves(slot.st, opp_tm, opp_mode, slot.rng, combined);
    thorpy::resolve_turn(slot.st, combined, &slot.rng);

    double hp_own_1 = 0.0, hp_opp_1 = 0.0;
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_1 += slot.st.ships[s].hp;
      else hp_opp_1 += slot.st.ships[s].hp;
    }

    float reward = static_cast<float>(((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) / 9600.0);
    const bool done = (slot.st.outcome != 0) || (slot.st.round > 35);
    int win = 0;
    if (done) {
      if ((tm == 1 && slot.st.outcome == 1) || (tm == 2 && slot.st.outcome == 2)) { reward += 1.0f; win = 1; }
      else if ((tm == 1 && slot.st.outcome == 2) || (tm == 2 && slot.st.outcome == 1)) { reward -= 1.0f; win = -1; }
      else if (slot.st.outcome == 0) {
        reward += std::clamp(static_cast<float>((hp_own_1 - hp_opp_1) / 2400.0), -0.45f, 0.45f);
      }
      thorpy::reset_env_slot(slot, next_seed_base + static_cast<uint32_t>(i) * 31u, opp_mode, (tm == 1) ? 2 : 1);
    }

    thorpy::write_obs_12x20(slot, obs_out + i * thorpy::OBS_FLAT);
    rew_out[i] = reward;
    done_out[i] = done ? 1 : 0;
    win_out[i] = win;
  }
}

THORPY_API void vec_step_selfplay(
  void* handle,
  const int32_t* own_actions_in, // [num_envs * 12]
  const int32_t* opp_actions_in, // [num_envs * 12]
  uint32_t next_seed_base,
  float* obs_out,                // [num_envs * 192]
  float* rew_out,                // [num_envs]
  int32_t* done_out,             // [num_envs]
  int32_t* win_out               // [num_envs]
) {
  auto* pool = static_cast<thorpy::VecPool*>(handle);
  #pragma omp parallel for schedule(static) if(pool->threads > 1) num_threads(pool->threads)
  for (int i = 0; i < pool->num_envs; ++i) {
    auto& slot = pool->envs[i];
    const int tm = slot.team;
    const int opp_tm = (tm == 1) ? 2 : 1;

    double hp_own_0 = 0.0, hp_opp_0 = 0.0;
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_0 += slot.st.ships[s].hp;
      else hp_opp_0 += slot.st.ships[s].hp;
    }

    thorpy::Move combined[7];
    for (int s = 0; s <= 6; ++s) combined[s].present = false;
    thorpy::decode_agent_actions(slot.st, tm, own_actions_in + i * 12, combined);
    thorpy::decode_agent_actions(slot.st, opp_tm, opp_actions_in + i * 12, combined);
    thorpy::resolve_turn(slot.st, combined, &slot.rng);

    double hp_own_1 = 0.0, hp_opp_1 = 0.0;
    for (int s = 1; s <= 6; ++s) if (slot.st.ships[s].alive) {
      if (slot.st.ships[s].team == tm) hp_own_1 += slot.st.ships[s].hp;
      else hp_opp_1 += slot.st.ships[s].hp;
    }

    float reward = static_cast<float>(((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) / 9600.0);
    const bool done = (slot.st.outcome != 0) || (slot.st.round > 35);
    int win = 0;
    if (done) {
      if ((tm == 1 && slot.st.outcome == 1) || (tm == 2 && slot.st.outcome == 2)) { reward += 1.0f; win = 1; }
      else if ((tm == 1 && slot.st.outcome == 2) || (tm == 2 && slot.st.outcome == 1)) { reward -= 1.0f; win = -1; }
      else if (slot.st.outcome == 0) {
        reward += std::clamp(static_cast<float>((hp_own_1 - hp_opp_1) / 2400.0), -0.45f, 0.45f);
      }
      thorpy::reset_env_slot(slot, next_seed_base + static_cast<uint32_t>(i) * 31u, 3, (tm == 1) ? 2 : 1);
    }

    thorpy::write_obs_12x20(slot, obs_out + i * thorpy::OBS_FLAT);
    rew_out[i] = reward;
    done_out[i] = done ? 1 : 0;
    win_out[i] = win;
  }
}

THORPY_API void vec_eval_pairs(
  void* handle,
  const int32_t* own_actions_in, // [num_envs * K * 12]
  const int32_t* opp_actions_in, // [num_envs * M * 12]
  int K,
  int M,
  float* obs_own_out,            // [num_envs * K * M * OBS_FLAT]
  float* obs_opp_out,            // [num_envs * K * M * OBS_FLAT]
  float* rew_out,                // [num_envs * K * M]
  int32_t* done_out              // [num_envs * K * M]
) {
  auto* pool = static_cast<thorpy::VecPool*>(handle);
  const int N = pool->num_envs;
  const int KM = K * M;
  #pragma omp parallel for schedule(static) if(pool->threads > 1) num_threads(pool->threads)
  for (int i = 0; i < N; ++i) {
    const auto& base_slot = pool->envs[i];
    const int tm = base_slot.team;
    const int opp_tm = (tm == 1) ? 2 : 1;

    double hp_own_0 = 0.0, hp_opp_0 = 0.0;
    for (int s = 1; s <= 6; ++s) if (base_slot.st.ships[s].alive) {
      if (base_slot.st.ships[s].team == tm) hp_own_0 += base_slot.st.ships[s].hp;
      else hp_opp_0 += base_slot.st.ships[s].hp;
    }

    for (int k = 0; k < K; ++k) {
      const int32_t* own_ptr = own_actions_in + (i * K + k) * 12;
      for (int m = 0; m < M; ++m) {
        const int32_t* opp_ptr = opp_actions_in + (i * M + m) * 12;
        const int flat_idx = i * KM + k * M + m;

        thorpy::EnvSlot tmp = base_slot;
        thorpy::Move combined[7];
        for (int s = 0; s <= 6; ++s) combined[s].present = false;
        thorpy::decode_agent_actions(tmp.st, tm, own_ptr, combined);
        thorpy::decode_agent_actions(tmp.st, opp_tm, opp_ptr, combined);
        thorpy::resolve_turn(tmp.st, combined, &tmp.rng);

        double hp_own_1 = 0.0, hp_opp_1 = 0.0;
        for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
          if (tmp.st.ships[s].team == tm) hp_own_1 += tmp.st.ships[s].hp;
          else hp_opp_1 += tmp.st.ships[s].hp;
        }

        float reward = static_cast<float>(((hp_opp_0 - hp_opp_1) - (hp_own_0 - hp_own_1)) / 9600.0);
        const bool done = (tmp.st.outcome != 0) || (tmp.st.round > 35);
        if (done) {
          if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) reward += 1.0f;
          else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) reward -= 1.0f;
          else if (tmp.st.outcome == 0) {
            reward += std::clamp(static_cast<float>((hp_own_1 - hp_opp_1) / 2400.0), -0.45f, 0.45f);
          }
        }

        tmp.team = tm;
        thorpy::write_obs_12x20(tmp, obs_own_out + flat_idx * thorpy::OBS_FLAT);
        tmp.team = opp_tm;
        thorpy::write_obs_12x20(tmp, obs_opp_out + flat_idx * thorpy::OBS_FLAT);
        rew_out[flat_idx] = reward;
        done_out[flat_idx] = done ? 1 : 0;
      }
    }
  }
}

THORPY_API void vec_eval_pairs_h2(
  void* handle,
  const int32_t* own_t1_in,      // [num_envs * P * 12]
  const int32_t* opp_t1_in,      // [num_envs * P * 12]
  const int32_t* own_t2_in,      // [num_envs * P * 12]
  const int32_t* opp_t2_in,      // [num_envs * P * 12]
  int P,
  float* obs_own2_out,           // [num_envs * P * OBS_FLAT]
  float* obs_opp2_out,           // [num_envs * P * OBS_FLAT]
  float* rew2_out,               // [num_envs * P]
  int32_t* done2_out             // [num_envs * P]
) {
  auto* pool = static_cast<thorpy::VecPool*>(handle);
  const int N = pool->num_envs;
  #pragma omp parallel for schedule(static) if(pool->threads > 1) num_threads(pool->threads)
  for (int i = 0; i < N; ++i) {
    const auto& base_slot = pool->envs[i];
    const int tm = base_slot.team;
    const int opp_tm = (tm == 1) ? 2 : 1;

    for (int p = 0; p < P; ++p) {
      const int flat_idx = i * P + p;
      const int32_t* o1 = own_t1_in + flat_idx * 12;
      const int32_t* e1 = opp_t1_in + flat_idx * 12;
      const int32_t* o2 = own_t2_in + flat_idx * 12;
      const int32_t* e2 = opp_t2_in + flat_idx * 12;

      thorpy::EnvSlot tmp = base_slot;
      thorpy::Move combined[7];
      for (int s = 0; s <= 6; ++s) combined[s].present = false;
      thorpy::decode_agent_actions(tmp.st, tm, o1, combined);
      thorpy::decode_agent_actions(tmp.st, opp_tm, e1, combined);
      thorpy::resolve_turn(tmp.st, combined, &tmp.rng);

      const bool done1 = (tmp.st.outcome != 0) || (tmp.st.round > 35);
      if (done1) {
        tmp.team = tm;
        thorpy::write_obs_12x20(tmp, obs_own2_out + flat_idx * thorpy::OBS_FLAT);
        tmp.team = opp_tm;
        thorpy::write_obs_12x20(tmp, obs_opp2_out + flat_idx * thorpy::OBS_FLAT);
        rew2_out[flat_idx] = 0.0f;
        done2_out[flat_idx] = 1;
        continue;
      }

      double hp_own_1 = 0.0, hp_opp_1 = 0.0;
      for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
        if (tmp.st.ships[s].team == tm) hp_own_1 += tmp.st.ships[s].hp;
        else hp_opp_1 += tmp.st.ships[s].hp;
      }

      for (int s = 0; s <= 6; ++s) combined[s].present = false;
      thorpy::decode_agent_actions(tmp.st, tm, o2, combined);
      thorpy::decode_agent_actions(tmp.st, opp_tm, e2, combined);
      thorpy::resolve_turn(tmp.st, combined, &tmp.rng);

      double hp_own_2 = 0.0, hp_opp_2 = 0.0;
      for (int s = 1; s <= 6; ++s) if (tmp.st.ships[s].alive) {
        if (tmp.st.ships[s].team == tm) hp_own_2 += tmp.st.ships[s].hp;
        else hp_opp_2 += tmp.st.ships[s].hp;
      }

      float rew2 = static_cast<float>(((hp_opp_1 - hp_opp_2) - (hp_own_1 - hp_own_2)) / 9600.0);
      const bool done2 = (tmp.st.outcome != 0) || (tmp.st.round > 35);
      if (done2) {
        if ((tm == 1 && tmp.st.outcome == 1) || (tm == 2 && tmp.st.outcome == 2)) rew2 += 1.0f;
        else if ((tm == 1 && tmp.st.outcome == 2) || (tm == 2 && tmp.st.outcome == 1)) rew2 -= 1.0f;
        else if (tmp.st.outcome == 0) {
          rew2 += std::clamp(static_cast<float>((hp_own_2 - hp_opp_2) / 2400.0), -0.45f, 0.45f);
        }
      }

      tmp.team = tm;
      thorpy::write_obs_12x20(tmp, obs_own2_out + flat_idx * thorpy::OBS_FLAT);
      tmp.team = opp_tm;
      thorpy::write_obs_12x20(tmp, obs_opp2_out + flat_idx * thorpy::OBS_FLAT);
      rew2_out[flat_idx] = rew2;
      done2_out[flat_idx] = done2 ? 1 : 0;
    }
  }
}

} // extern "C"
