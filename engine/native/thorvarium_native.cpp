#include <node_api.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
#include <vector>
#include <chrono>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace thor {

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

struct AABB {
  double xmin, xmax, ymin, ymax;
};

struct ShipModelSpec {
  double centro_ty;
  AABB bounds;
  double speed;
  double max_hp;
};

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

struct AstFrameSpec {
  double sx, sy, tx, ty;
};
static constexpr AstFrameSpec AST_FRAMES[6] = {
  {1.0, 1.0, 16.05, 17.1},
  {1.0, 1.0, 16.05, 17.1},
  {0.583251953125, 0.66619873046875, 0.15, 5.15},
  {0.583251953125, 0.7513275146484375, 9.05, 8.5},
  {0.4024810791015625, 0.5569000244140625, 2.95, 1.25},
  {0.7352447509765625, 0.673187255859375, 3.45, 4.05},
};
static constexpr AABB BH_BOUNDS = {
  4.0002593994140625, 64.00001525878906,
  4.0002593994140625, 64.00018310546875
};

inline double quantize_twips(double px) {
  return std::trunc(px * 20.0) / 20.0;
}

inline double flash_rotation_deg(double dx, double dy) {
  return (-180.0 * std::atan2(dx, dy)) / PI;
}

inline AABB transform_rect_to_aabb_cs(const AABB& rect, double x, double y, double c, double s, double scale) {
  const double x0 = rect.xmin * scale;
  const double x1 = rect.xmax * scale;
  const double y0 = rect.ymin * scale;
  const double y1 = rect.ymax * scale;

  const double gx0 = x + x0 * c - y0 * s;
  const double gy0 = y + x0 * s + y0 * c;
  const double gx1 = x + x1 * c - y0 * s;
  const double gy1 = y + x1 * s + y0 * c;
  const double gx2 = x + x0 * c - y1 * s;
  const double gy2 = y + x0 * s + y1 * c;
  const double gx3 = x + x1 * c - y1 * s;
  const double gy3 = y + x1 * s + y1 * c;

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

inline bool aabb_intersects(const AABB& a, const AABB& b) {
  return a.xmin <= b.xmax && a.xmax >= b.xmin && a.ymin <= b.ymax && a.ymax >= b.ymin;
}

struct Ship {
  int id;
  int team;
  int model;
  int arma1;
  int arma2;
  double hp;
  double max_hp;
  double speed;
  double x;
  double y;
  double prev_x;
  double prev_y;
  double rotation;
  bool alive;
  bool shield;
  bool cloaked;
  bool can_cloak;
  bool disabled;
  int exploding_ticks;
  double prev_dx;
  double prev_dy;
  double prev_hp;
  int last_arma;
};

struct Asteroid {
  double x, y;
  int frame;
  AABB aabb;
};

struct State {
  int round;
  int outcome; // 0=none, 1=team1, 2=team2, 3=draw
  int cenario;
  int n_asteroids;
  Asteroid asteroids[12];
  bool has_bh;
  double bh_x, bh_y;
  AABB bh_aabb;
  double bh_dest_x[7];
  double bh_dest_y[7];
  Ship ships[7]; // 1..6
};

struct Move {
  int ship_id;
  double x, y;
  double rotation;
  int arma;
  double tx, ty;
  bool present;
};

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
  const AABB local = {
    CENTRO_BOUNDS.xmin,
    CENTRO_BOUNDS.xmax,
    CENTRO_BOUNDS.ymin + ms.centro_ty,
    CENTRO_BOUNDS.ymax + ms.centro_ty,
  };
  return transform_rect_to_aabb(local, ship.x + NAVE_OFF_TX, ship.y + NAVE_OFF_TY, ship.rotation, 1.0);
}

inline void trigger_atualiza_energia(Ship& ship) {
  if (!ship.alive) return;
  const double pct = (ship.hp / ship.max_hp) * 100.0;
  if (!(0.0 < pct) && ship.exploding_ticks == 0) {
    ship.exploding_ticks = 1;
  }
}

void resolve_turn(State& st, const Move moves[7]) {
  double dx[7] = {0};
  double dy[7] = {0};
  int ord_arma[7] = {0};
  double ord_tx[7] = {0};
  double ord_ty[7] = {0};

  struct Torpedo {
    int shooter;
    double x, y, rotation, c, s, scale, bola_y, dano;
    bool active;
  };
  struct Granada {
    int shooter;
    double x, y, rotation, c, s, bola_y, vgranada, dano;
    uint8_t hit_mask;
    int exploding_frame;
    bool active;
  };
  struct Laser {
    int shooter;
    double x, y, p2x, p2y, rotation, dano;
    bool active;
  };

  Torpedo torps[18];
  int n_torps = 0;
  Granada grans[6];
  int n_grans = 0;
  Laser lasers[7];
  for (int i = 1; i <= 6; ++i) lasers[i].active = false;

  auto advance_ship_explosions = [&]() {
    for (int i = 1; i <= TOTAL_SHIPS; ++i) {
      Ship& s = st.ships[i];
      if (!s.alive || s.exploding_ticks == 0) continue;
      s.exploding_ticks += 1;
      if (s.exploding_ticks >= 6) {
        s.alive = false;
        if (s.hp < 0.0) s.hp = 0.0;
        lasers[i].active = false;
      }
    }
  };

  // Precomputed per-ship rotated relative AABB offsets (rotation is constant for the entire turn!)
  AABB ship_nave_rel[7];
  AABB ship_centro_rel[7];
  AABB ship_nave_cache[7];

  auto precompute_ship_rel = [&](int i) {
    const Ship& s = st.ships[i];
    const int m = (s.model >= 1 && s.model <= 5) ? s.model : 3;
    const auto& ms = MODEL_SPECS[m];
    const double rad = s.rotation * DEG_TO_RAD;
    const double c = std::cos(rad);
    const double sn = std::sin(rad);
    auto rot_bounds = [&](const AABB& local) -> AABB {
      const double x0 = local.xmin, x1 = local.xmax, y0 = local.ymin, y1 = local.ymax;
      const double gx0 = NAVE_OFF_TX + x0 * c - y0 * sn;
      const double gy0 = NAVE_OFF_TY + x0 * sn + y0 * c;
      const double gx1 = NAVE_OFF_TX + x1 * c - y0 * sn;
      const double gy1 = NAVE_OFF_TY + x1 * sn + y0 * c;
      const double gx2 = NAVE_OFF_TX + x0 * c - y1 * sn;
      const double gy2 = NAVE_OFF_TY + x0 * sn + y1 * c;
      const double gx3 = NAVE_OFF_TX + x1 * c - y1 * sn;
      const double gy3 = NAVE_OFF_TY + x1 * sn + y1 * c;
      return {std::min({gx0, gx1, gx2, gx3}), std::max({gx0, gx1, gx2, gx3}),
              std::min({gy0, gy1, gy2, gy3}), std::max({gy0, gy1, gy2, gy3})};
    };
    const AABB nave_local = {
      std::min(ms.bounds.xmin, CENTRO_BOUNDS.xmin),
      std::max(ms.bounds.xmax, CENTRO_BOUNDS.xmax),
      std::min(ms.bounds.ymin, CENTRO_BOUNDS.ymin + ms.centro_ty),
      std::max(ms.bounds.ymax, CENTRO_BOUNDS.ymax + ms.centro_ty),
    };
    const AABB centro_local = {
      CENTRO_BOUNDS.xmin, CENTRO_BOUNDS.xmax,
      CENTRO_BOUNDS.ymin + ms.centro_ty, CENTRO_BOUNDS.ymax + ms.centro_ty,
    };
    ship_nave_rel[i] = rot_bounds(nave_local);
    ship_centro_rel[i] = rot_bounds(centro_local);
    ship_nave_cache[i] = {
      quantize_twips(s.x + ship_nave_rel[i].xmin), quantize_twips(s.x + ship_nave_rel[i].xmax),
      quantize_twips(s.y + ship_nave_rel[i].ymin), quantize_twips(s.y + ship_nave_rel[i].ymax),
    };
  };

  auto update_ship_nave_cache = [&](int i) {
    const Ship& s = st.ships[i];
    const AABB& r = ship_nave_rel[i];
    ship_nave_cache[i] = {
      quantize_twips(s.x + r.xmin), quantize_twips(s.x + r.xmax),
      quantize_twips(s.y + r.ymin), quantize_twips(s.y + r.ymax),
    };
  };

  auto fast_ship_centro_aabb = [&](int i) -> AABB {
    const Ship& s = st.ships[i];
    const AABB& r = ship_centro_rel[i];
    return {
      quantize_twips(s.x + r.xmin), quantize_twips(s.x + r.xmax),
      quantize_twips(s.y + r.ymin), quantize_twips(s.y + r.ymax),
    };
  };

  // Frame 2
  for (int i = 1; i <= TOTAL_SHIPS; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    s.prev_dx = s.x - s.prev_x;
    s.prev_dy = s.y - s.prev_y;
    s.prev_hp = s.hp;
    s.prev_x = s.x;
    s.prev_y = s.y;
    s.disabled = false;

    const Move& m = moves[i];
    if (!m.present) {
      s.shield = false;
      s.cloaked = false;
      s.last_arma = W_NONE;
      dx[i] = 0.0;
      dy[i] = 0.0;
      ord_arma[i] = W_NONE;
      ord_tx[i] = s.x;
      ord_ty[i] = s.y;
      precompute_ship_rel(i);
      continue;
    }
    s.rotation = m.rotation;
    s.last_arma = m.arma;
    s.cloaked = (m.arma == W_CLOAK && s.can_cloak);
    s.can_cloak = !s.cloaked;
    dx[i] = m.x - s.x;
    dy[i] = m.y - s.y;
    ord_arma[i] = m.arma;
    ord_tx[i] = m.tx;
    ord_ty[i] = m.ty;
    precompute_ship_rel(i);
  }

  // Frame 3: spawn projectiles & shield
  for (int i = 1; i <= TOTAL_SHIPS; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    const int arma = ord_arma[i];
    if (arma == W_TORPEDO) {
      const double rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      const double rad = rot * DEG_TO_RAD;
      torps[n_torps++] = {i, s.x, s.y, rot, std::cos(rad), std::sin(rad), 1.0, 0.0, DANOTORPEDO, true};
    } else if (arma == W_GRENADE) {
      const double dist = std::hypot(ord_tx[i] - s.x, ord_ty[i] - s.y);
      const double rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      const double rad = rot * DEG_TO_RAD;
      grans[n_grans++] = {i, s.x, s.y, rot, std::cos(rad), std::sin(rad), 0.0, dist / SIM_STEPS, DANOGRANADA, 0, 0, true};
    } else if (arma == W_TRIPLE_TORPEDO) {
      const double base_rot = flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y);
      for (int j = 0; j < 3; ++j) {
        const double rot = -30.0 + 30.0 * j + base_rot;
        const double rad = rot * DEG_TO_RAD;
        torps[n_torps++] = {i, s.x, s.y, rot, std::cos(rad), std::sin(rad), TRIPLE_SCALE, 0.0, DANOTORPEDO / 3.0, true};
      }
    } else if (arma == W_SHIELD) {
      s.shield = true;
    }
  }

  auto step_granadas = [&]() {
    for (int g = 0; g < n_grans; ++g) {
      Granada& gran = grans[g];
      if (!gran.active) continue;
      gran.bola_y = quantize_twips(gran.bola_y + gran.vgranada);

      AABB local_b = GRAN_FLIGHT_BOUNDS;
      if (gran.exploding_frame >= 2) {
        if (gran.exploding_frame >= 13) {
          gran.active = false;
          continue;
        }
        const int idx = std::min(10, gran.exploding_frame - 2);
        const double sc = GRAN_EXP_SCALES[idx];
        local_b = {
          GRAN_EXP_BOUNDS.xmin * sc, GRAN_EXP_BOUNDS.xmax * sc,
          GRAN_EXP_BOUNDS.ymin * sc, GRAN_EXP_BOUNDS.ymax * sc
        };
      }
      const AABB shifted = {local_b.xmin, local_b.xmax, local_b.ymin + gran.bola_y, local_b.ymax + gran.bola_y};
      const AABB gran_aabb = transform_rect_to_aabb_cs(shifted, gran.x, gran.y, gran.c, gran.s, 1.0);

      for (int j = 1; j <= TOTAL_SHIPS; ++j) {
        if (j == gran.shooter) continue;
        Ship& target = st.ships[j];
        if (!target.alive || (gran.hit_mask & (1u << j))) continue;
        if (aabb_intersects(gran_aabb, ship_nave_cache[j])) {
          gran.hit_mask |= (1u << j);
          if (gran.exploding_frame == 0) gran.exploding_frame = 2;
          const double mult = target.shield ? 0.5 : 1.0;
          target.hp -= gran.dano * mult;
          trigger_atualiza_energia(target);
        }
      }
      if (gran.exploding_frame >= 2) {
        gran.exploding_frame += 1;
        if (gran.exploding_frame >= 13) gran.active = false;
      }
    }
  };

  auto step_torpedoes = [&]() {
    for (int t = 0; t < n_torps; ++t) {
      Torpedo& torp = torps[t];
      if (!torp.active) continue;
      torp.bola_y = quantize_twips(torp.bola_y + VTORPEDO);
      const AABB shifted = {
        TORP_BOLA_BOUNDS.xmin, TORP_BOLA_BOUNDS.xmax,
        TORP_BOLA_BOUNDS.ymin + torp.bola_y, TORP_BOLA_BOUNDS.ymax + torp.bola_y
      };
      const AABB torp_aabb = transform_rect_to_aabb_cs(shifted, torp.x, torp.y, torp.c, torp.s, torp.scale);

      if (torp_aabb.xmin > ARENA_MAX_X + 250.0 || torp_aabb.xmax < ARENA_MIN_X - 250.0 ||
          torp_aabb.ymin > ARENA_MAX_Y + 250.0 || torp_aabb.ymax < ARENA_MIN_Y - 250.0) {
        torp.active = false;
        continue;
      }

      bool hit = false;
      for (int j = 1; j <= TOTAL_SHIPS; ++j) {
        if (j == torp.shooter) continue;
        Ship& target = st.ships[j];
        if (!target.alive) continue;
        if (aabb_intersects(torp_aabb, ship_nave_cache[j])) {
          const double mult = target.shield ? 0.5 : 1.0;
          target.hp -= torp.dano * mult;
          trigger_atualiza_energia(target);
          torp.active = false;
          hit = true;
          break;
        }
      }
      if (hit) continue;

      if (st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) {
          if (aabb_intersects(torp_aabb, st.asteroids[k].aabb)) {
            torp.active = false;
            break;
          }
        }
      }
    }
  };

  // Frames 4..52 (49 ticks)
  for (int step = 1; step <= MOVEMENT_FRAMES; ++step) {
    if (step == LASER_START_STEP) {
      for (int i = 1; i <= TOTAL_SHIPS; ++i) {
        const Ship& s = st.ships[i];
        if (!s.alive || ord_arma[i] != W_LASER) continue;
        lasers[i] = {i, s.x, s.y, ord_tx[i], ord_ty[i], flash_rotation_deg(ord_tx[i] - s.x, ord_ty[i] - s.y), DANOLASER, true};
      }
    }
    if (step == LASER_END_STEP + 1) {
      for (int i = 1; i <= TOTAL_SHIPS; ++i) lasers[i].active = false;
    }

    step_torpedoes();
    step_granadas();

    for (int i = 1; i <= TOTAL_SHIPS; ++i) {
      if (!lasers[i].active) continue;
      Laser& laser = lasers[i];
      const Ship& shooter = st.ships[laser.shooter];
      if (!shooter.alive) continue;
      laser.x = shooter.x;
      laser.y = shooter.y;
      laser.rotation = flash_rotation_deg(laser.p2x - laser.x, laser.p2y - laser.y);
      const double lrad = laser.rotation * DEG_TO_RAD;
      const double lc = std::cos(lrad), ls = std::sin(lrad);

      for (int j = 1; j <= TOTAL_SHIPS; ++j) {
        if (j == laser.shooter) continue;
        Ship& target = st.ships[j];
        if (!target.alive) continue;
        const AABB& target_aabb = ship_nave_cache[j];
        for (int g = 0; g < 23; ++g) {
          const double ty = LASER_GAMBI_TY[g];
          const AABB shifted = {LASER_GAMBI_BOUNDS.xmin, LASER_GAMBI_BOUNDS.xmax, LASER_GAMBI_BOUNDS.ymin + ty, LASER_GAMBI_BOUNDS.ymax + ty};
          if (aabb_intersects(transform_rect_to_aabb_cs(shifted, laser.x, laser.y, lc, ls, 1.0), target_aabb)) {
            const double mult = target.shield ? 0.5 : 1.0;
            target.hp -= laser.dano * mult;
            trigger_atualiza_energia(target);
            break;
          }
        }
      }
    }

    for (int i = 1; i <= TOTAL_SHIPS; ++i) {
      Ship& si = st.ships[i];
      if (!si.alive) continue;
      si.x = quantize_twips(si.x + dx[i] / SIM_STEPS);
      si.y = quantize_twips(si.y + dy[i] / SIM_STEPS);
      update_ship_nave_cache(i);

      const AABB centro_i = fast_ship_centro_aabb(i);

      for (int j = 1; j <= TOTAL_SHIPS; ++j) {
        if (i == j) continue;
        Ship& sj = st.ships[j];
        if (!sj.alive) continue;
        if (aabb_intersects(centro_i, ship_nave_cache[j])) {
          si.hp -= sj.max_hp / 100.0;
          trigger_atualiza_energia(si);
          sj.hp -= si.max_hp / 100.0;
          trigger_atualiza_energia(sj);
        }
      }

      if (st.cenario == 1 && st.n_asteroids > 1) {
        for (int k = 1; k < st.n_asteroids; ++k) {
          if (aabb_intersects(centro_i, st.asteroids[k].aabb)) {
            si.hp -= DANOASTEROIDE;
            trigger_atualiza_energia(si);
          }
        }
      }

      if (st.cenario == 2 && st.has_bh) {
        if (aabb_intersects(centro_i, st.bh_aabb)) {
          if (!std::isnan(st.bh_dest_x[i]) && !std::isnan(st.bh_dest_y[i])) {
            si.x = st.bh_dest_x[i];
            si.y = st.bh_dest_y[i];
            dx[i] = 0.0;
            dy[i] = 0.0;
            update_ship_nave_cache(i);
          }
        }
      }
    }

    advance_ship_explosions();
  }

  // Frame 52: end-of-turn
  struct Burst { int shooter; double x, y, dano; int frame; };
  Burst ads[6]; int n_ads = 0;
  Burst emps[6]; int n_emps = 0;

  for (int i = 1; i <= TOTAL_SHIPS; ++i) {
    Ship& s = st.ships[i];
    if (!s.alive) continue;
    const int arma = ord_arma[i];
    if (arma == W_SHIELD) {
      s.shield = false;
    } else if (arma == W_AUTODESTRUCT) {
      ads[n_ads++] = {i, s.x, s.y, DANOAUTODESTRUCT, 2};
      s.hp = 0.0;
      s.alive = false;
    } else if (arma == W_EMP) {
      emps[n_emps++] = {i, s.x, s.y, 0.0, 2};
    } else if (arma == W_GRENADE) {
      for (int g = 0; g < n_grans; ++g) {
        if (grans[g].shooter == i && grans[g].active && grans[g].exploding_frame == 0) {
          grans[g].exploding_frame = 2;
        }
      }
    }
  }

  // Frame 1 wrap collision
  for (int i = 1; i <= TOTAL_SHIPS; ++i) {
    Ship& si = st.ships[i];
    if (!si.alive) continue;
    const AABB centro_i = fast_ship_centro_aabb(i);
    for (int j = 1; j <= TOTAL_SHIPS; ++j) {
      if (i == j) continue;
      Ship& sj = st.ships[j];
      if (!sj.alive) continue;
      if (aabb_intersects(centro_i, ship_nave_cache[j])) {
        const double desconto = sj.shield ? 0.5 : 1.0;
        si.hp -= sj.max_hp * desconto;
        trigger_atualiza_energia(si);
        sj.hp -= si.max_hp * desconto;
        trigger_atualiza_energia(sj);
      }
    }
  }

  // Post-turn ticks
  for (int pt = 0; pt < POST_TURN_TICKS; ++pt) {
    for (int e = 0; e < n_emps; ++e) {
      if (emps[e].frame == 2) {
        const AABB eb = {emps[e].x + EMP_BOUNDS.xmin, emps[e].x + EMP_BOUNDS.xmax,
                         emps[e].y + EMP_BOUNDS.ymin, emps[e].y + EMP_BOUNDS.ymax};
        for (int j = 1; j <= TOTAL_SHIPS; ++j) {
          if (!st.ships[j].alive) continue;
          if (aabb_intersects(eb, ship_nave_cache[j])) {
            st.ships[j].disabled = true;
          }
        }
      }
      emps[e].frame += 1;
    }
    for (int a = 0; a < n_ads; ++a) {
      if (ads[a].frame == 6) {
        const AABB ab = {ads[a].x + AUTODESTRUCT_BOUNDS.xmin, ads[a].x + AUTODESTRUCT_BOUNDS.xmax,
                         ads[a].y + AUTODESTRUCT_BOUNDS.ymin, ads[a].y + AUTODESTRUCT_BOUNDS.ymax};
        for (int j = 1; j <= TOTAL_SHIPS; ++j) {
          if (!st.ships[j].alive) continue;
          if (aabb_intersects(ab, ship_nave_cache[j])) {
            st.ships[j].hp -= ads[a].dano;
            trigger_atualiza_energia(st.ships[j]);
          }
        }
      }
      ads[a].frame += 1;
    }
    step_torpedoes();
    step_granadas();
    advance_ship_explosions();
    if (pt >= 6) {
      bool any_act = false;
      for (int t = 0; t < n_torps; ++t) if (torps[t].active) { any_act = true; break; }
      if (!any_act) for (int g = 0; g < n_grans; ++g) if (grans[g].active) { any_act = true; break; }
      if (!any_act) for (int i = 1; i <= TOTAL_SHIPS; ++i) if (st.ships[i].alive && st.ships[i].exploding_ticks > 0) { any_act = true; break; }
      if (!any_act) break;
    }
  }

  for (int i = 1; i <= TOTAL_SHIPS; ++i) {
    Ship& s = st.ships[i];
    if (s.alive && s.exploding_ticks > 0) {
      s.alive = false;
      if (s.hp < 0.0) s.hp = 0.0;
    }
  }

  int mortas1 = 0, mortas2 = 0;
  for (int i = 1; i <= 3; ++i) if (!st.ships[i].alive) mortas1++;
  for (int i = 3; i <= 6; ++i) if (!st.ships[i].alive) mortas2++;

  if (mortas1 >= 3 && mortas2 >= 3) st.outcome = 3;
  else if (mortas1 >= 3) st.outcome = 2;
  else if (mortas2 >= 3) st.outcome = 1;
  else {
    st.outcome = 0;
    st.round += 1;
  }
}

// --- Fast tactical evaluator + optional NNUE MLP forward pass ---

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

double evaluate_state_cpp(const State& st, int team, const EvalWeights& w, const NnueNet& nn) {
  if (st.outcome == 1) return (team == 1) ? 10000.0 : -10000.0;
  if (st.outcome == 2) return (team == 2) ? 10000.0 : -10000.0;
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
struct Rng {
  uint32_t a;
  explicit Rng(uint32_t seed) : a(seed ? seed : 1u) {}
  double next() {
    a += 0x6D2B79F5u;
    uint32_t t = (a ^ (a >> 15)) * (1u | a);
    t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
    return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
  }
  double gauss() {
    const double u1 = std::max(1e-9, next());
    const double u2 = next();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
  }
};

struct TeamPlan {
  Move m[3]; // 3 slots for team (team 1 -> ids 1..3, team 2 -> ids 4..6)
};

void sanitize_team_plan(const State& st, int team, TeamPlan& plan) {
  const int base_id = (team == 1) ? 1 : 4;
  for (int k = 0; k < 3; ++k) {
    const int sid = base_id + k;
    const Ship& s = st.ships[sid];
    Move& mv = plan.m[k];
    mv.ship_id = sid;
    if (!s.alive) {
      mv.present = false;
      continue;
    }
    mv.present = true;
    if (s.disabled) {
      mv.x = std::round(s.x);
      mv.y = std::round(s.y);
      mv.rotation = std::round(s.rotation);
      mv.arma = W_NONE;
      mv.tx = mv.x;
      mv.ty = mv.y;
      continue;
    }
    double nx = std::clamp(mv.x, ARENA_MIN_X, ARENA_MAX_X);
    double ny = std::clamp(mv.y, ARENA_MIN_Y, ARENA_MAX_Y);
    const double d = std::hypot(nx - s.x, ny - s.y);
    if (d > s.speed && d > 1e-6) {
      const double r = s.speed / d;
      nx = std::clamp(s.x + (nx - s.x) * r, ARENA_MIN_X, ARENA_MAX_X);
      ny = std::clamp(s.y + (ny - s.y) * r, ARENA_MIN_Y, ARENA_MAX_Y);
    }
    mv.x = std::round(nx);
    mv.y = std::round(ny);
    mv.tx = std::round(std::clamp(mv.tx, ARENA_MIN_X, ARENA_MAX_X));
    mv.ty = std::round(std::clamp(mv.ty, ARENA_MIN_Y, ARENA_MAX_Y));
    if (mv.arma != s.arma1 && mv.arma != s.arma2) mv.arma = W_NONE;
    if (mv.arma == W_CLOAK && !s.can_cloak) mv.arma = W_NONE;
    mv.rotation = std::round(flash_rotation_deg(mv.tx - mv.x, mv.ty - mv.y));
  }
}

TeamPlan mutate_plan(const State& st, int team, const TeamPlan& base, double sigma_pos, double sigma_aim, Rng& rng) {
  TeamPlan out = base;
  const int base_id = (team == 1) ? 1 : 4;
  const int opp_base = (team == 1) ? 4 : 1;

  // Coleta inimigos vivos para mutações táticas (focus-fire e strafe perpendicular)
  int opp_ids[3], n_opp = 0;
  int weakest_opp = -1;
  double weakest_hp = 1e18;
  for (int k = 0; k < 3; ++k) {
    const Ship& e = st.ships[opp_base + k];
    if (!e.alive) continue;
    opp_ids[n_opp++] = opp_base + k;
    const double eff_hp = e.disabled ? (e.hp + 2000.0) : e.hp;
    if (eff_hp < weakest_hp) {
      weakest_hp = eff_hp;
      weakest_opp = opp_base + k;
    }
  }

  // 14% de chance: mutação coordenada de Focus-Fire (concentra mira das naves no alvo de abate)
  const bool do_focus = (n_opp > 0 && rng.next() < 0.14);
  int focus_id = weakest_opp;
  if (do_focus && n_opp > 1 && rng.next() < 0.30) {
    focus_id = opp_ids[static_cast<int>(rng.next() * n_opp) % n_opp];
  }
  const double lead = 0.25 + rng.next() * 0.55;

  for (int k = 0; k < 3; ++k) {
    const Ship& s = st.ships[base_id + k];
    if (!s.alive || s.disabled) continue;

    if (n_opp > 0 && rng.next() < 0.10) {
      // Strafe perpendicular instantâneo ao inimigo mais próximo (esquiva de torpedo)
      int near_id = opp_ids[0];
      double best_d = 1e18;
      for (int oi = 0; oi < n_opp; ++oi) {
        const Ship& e = st.ships[opp_ids[oi]];
        const double d = std::hypot(e.x - s.x, e.y - s.y);
        if (d < best_d) { best_d = d; near_id = opp_ids[oi]; }
      }
      const Ship& e = st.ships[near_id];
      const double ang = std::atan2(e.y - s.y, e.x - s.x) + ((rng.next() < 0.5) ? (PI * 0.5) : (-PI * 0.5));
      const double step = s.speed * (0.45 + rng.next() * 0.45);
      out.m[k].x = s.x + std::cos(ang) * step;
      out.m[k].y = s.y + std::sin(ang) * step;
    } else {
      out.m[k].x += rng.gauss() * sigma_pos;
      out.m[k].y += rng.gauss() * sigma_pos;
    }

    if (do_focus && focus_id > 0 && rng.next() < 0.78) {
      const Ship& tgt = st.ships[focus_id];
      out.m[k].tx = tgt.x + tgt.prev_dx * lead + rng.gauss() * (sigma_aim * 0.45);
      out.m[k].ty = tgt.y + tgt.prev_dy * lead + rng.gauss() * (sigma_aim * 0.45);
    } else {
      out.m[k].tx += rng.gauss() * sigma_aim;
      out.m[k].ty += rng.gauss() * sigma_aim;
    }

    if (rng.next() < 0.20) {
      int opts[2], n_opts = 0;
      if (s.arma1 > 0 && (s.arma1 != W_CLOAK || s.can_cloak)) opts[n_opts++] = s.arma1;
      if (s.arma2 > 0 && (s.arma2 != W_CLOAK || s.can_cloak)) opts[n_opts++] = s.arma2;
      if (n_opts > 0) out.m[k].arma = opts[static_cast<int>(rng.next() * n_opts) % n_opts];
    }
  }
  sanitize_team_plan(st, team, out);
  return out;
}

TeamPlan crossover_plan(const TeamPlan& a, const TeamPlan& b, Rng& rng) {
  TeamPlan out;
  for (int k = 0; k < 3; ++k) out.m[k] = (rng.next() < 0.5) ? a.m[k] : b.m[k];
  return out;
}

// --- Buffer deserialization helpers ---
// State buffer layout (Float64Array):
// [0]=round, [1]=outcome, [2]=cenario, [3]=n_asteroids, [4]=has_bh, [5]=bh_x, [6]=bh_y
// [7..18] = bh_dest_x[1..6], bh_dest_y[1..6] (12 doubles)
// [19..120] = 6 ships * 17 doubles:
//   id, team, model, arma1, arma2, hp, max_hp, speed, x, y, prev_x, prev_y, rotation, alive, shield, cloaked, can_cloak, disabled? -> 18 doubles!
// Let's use 18 doubles per ship: [19..126] (6 * 18 = 108)
// [127..162] = up to 12 asteroids * 3 doubles (x, y, frame)
// [163..186] = 6 ships * 4 temporal doubles (prev_dx, prev_dy, prev_hp, last_arma) -> total 187 doubles!

static constexpr int STATE_DOUBLES = 163;
static constexpr int STATE_DOUBLES_V3 = 187;
static constexpr int MOVE_DOUBLES = 7; // ship_id, x, y, rotation, arma, tx, ty

State unpack_state(const double* buf, size_t len = STATE_DOUBLES) {
  State st{};
  st.round = static_cast<int>(buf[0]);
  st.outcome = static_cast<int>(buf[1]);
  st.cenario = static_cast<int>(buf[2]);
  st.n_asteroids = std::min(12, std::max(0, static_cast<int>(buf[3])));
  st.has_bh = (buf[4] > 0.5);
  st.bh_x = buf[5];
  st.bh_y = buf[6];
  st.bh_aabb = {st.bh_x + BH_BOUNDS.xmin, st.bh_x + BH_BOUNDS.xmax, st.bh_y + BH_BOUNDS.ymin, st.bh_y + BH_BOUNDS.ymax};
  for (int i = 1; i <= 6; ++i) {
    st.bh_dest_x[i] = buf[7 + (i - 1) * 2];
    st.bh_dest_y[i] = buf[8 + (i - 1) * 2];
  }
  for (int i = 1; i <= 6; ++i) {
    const double* p = buf + 19 + (i - 1) * 18;
    Ship& s = st.ships[i];
    s.id = static_cast<int>(p[0]);
    s.team = static_cast<int>(p[1]);
    s.model = static_cast<int>(p[2]);
    s.arma1 = static_cast<int>(p[3]);
    s.arma2 = static_cast<int>(p[4]);
    s.hp = p[5];
    s.max_hp = p[6];
    s.speed = p[7];
    s.x = p[8];
    s.y = p[9];
    s.prev_x = p[10];
    s.prev_y = p[11];
    s.rotation = p[12];
    s.alive = (p[13] > 0.5);
    s.shield = (p[14] > 0.5);
    s.cloaked = (p[15] > 0.5);
    s.can_cloak = (p[16] > 0.5);
    s.disabled = (p[17] > 0.5);
    s.exploding_ticks = 0;
    if (len >= static_cast<size_t>(STATE_DOUBLES_V3)) {
      const double* tp = buf + 163 + (i - 1) * 4;
      s.prev_dx = tp[0];
      s.prev_dy = tp[1];
      s.prev_hp = tp[2];
      s.last_arma = static_cast<int>(tp[3]);
    } else {
      s.prev_dx = 0.0;
      s.prev_dy = 0.0;
      s.prev_hp = s.hp;
      s.last_arma = 0;
    }
  }
  for (int k = 0; k < st.n_asteroids; ++k) {
    const double* p = buf + 127 + k * 3;
    const double ax = p[0], ay = p[1];
    const int fr = std::clamp(static_cast<int>(p[2]), 1, 5);
    const auto& af = AST_FRAMES[fr];
    st.asteroids[k] = {
      ax, ay, fr,
      {ax + af.tx, ax + af.tx + 95.5 * af.sx, ay + af.ty, ay + af.ty + 71.6 * af.sy}
    };
  }
  return st;
}

void pack_state(const State& st, double* buf) {
  buf[0] = st.round;
  buf[1] = st.outcome;
  buf[2] = st.cenario;
  buf[3] = st.n_asteroids;
  buf[4] = st.has_bh ? 1.0 : 0.0;
  buf[5] = st.bh_x;
  buf[6] = st.bh_y;
  for (int i = 1; i <= 6; ++i) {
    double* p = buf + 19 + (i - 1) * 18;
    const Ship& s = st.ships[i];
    p[0] = s.id; p[1] = s.team; p[2] = s.model; p[3] = s.arma1; p[4] = s.arma2;
    p[5] = s.hp; p[6] = s.max_hp; p[7] = s.speed;
    p[8] = s.x; p[9] = s.y; p[10] = s.prev_x; p[11] = s.prev_y; p[12] = s.rotation;
    p[13] = s.alive ? 1.0 : 0.0;
    p[14] = s.shield ? 1.0 : 0.0;
    p[15] = s.cloaked ? 1.0 : 0.0;
    p[16] = s.can_cloak ? 1.0 : 0.0;
    p[17] = s.disabled ? 1.0 : 0.0;
  }
}

TeamPlan unpack_team_plan(const double* buf, int team) {
  TeamPlan tp{};
  const int base_id = (team == 1) ? 1 : 4;
  for (int k = 0; k < 3; ++k) {
    const double* p = buf + k * MOVE_DOUBLES;
    const int sid = static_cast<int>(p[0]);
    tp.m[k] = {sid > 0 ? sid : (base_id + k), p[1], p[2], p[3], static_cast<int>(p[4]), p[5], p[6], sid > 0};
  }
  return tp;
}

void pack_team_plan(const TeamPlan& tp, double* buf) {
  for (int k = 0; k < 3; ++k) {
    double* p = buf + k * MOVE_DOUBLES;
    p[0] = tp.m[k].present ? tp.m[k].ship_id : 0.0;
    p[1] = tp.m[k].x;
    p[2] = tp.m[k].y;
    p[3] = tp.m[k].rotation;
    p[4] = tp.m[k].arma;
    p[5] = tp.m[k].tx;
    p[6] = tp.m[k].ty;
  }
}

inline void combine_moves(const TeamPlan& t1, const TeamPlan& t2, Move out[7]) {
  for (int i = 0; i <= 6; ++i) out[i].present = false;
  for (int k = 0; k < 3; ++k) {
    if (t1.m[k].present && t1.m[k].ship_id >= 1 && t1.m[k].ship_id <= 6) out[t1.m[k].ship_id] = t1.m[k];
    if (t2.m[k].present && t2.m[k].ship_id >= 1 && t2.m[k].ship_id <= 6) out[t2.m[k].ship_id] = t2.m[k];
  }
}

} // namespace thor

#include "alphastar_cpp.hpp"
#include "v6_net_cpp.hpp"
#include "v7_net_cpp.hpp"
#include "sm_mcts.hpp"
#include "super_hybrid.hpp"

// ---------------- N-API Bindings ----------------

static bool get_f64_ptr(napi_env env, napi_value val, double** ptr, size_t* len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t offset;
  void* data = nullptr;
  if (napi_get_typedarray_info(env, val, &type, len, &data, &ab, &offset) != napi_ok) return false;
  if (type != napi_float64_array) return false;
  *ptr = static_cast<double*>(data);
  return true;
}

static bool get_f32_ptr(napi_env env, napi_value val, float** ptr, size_t* len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t offset;
  void* data = nullptr;
  if (napi_get_typedarray_info(env, val, &type, len, &data, &ab, &offset) != napi_ok) return false;
  if (type != napi_float32_array) return false;
  *ptr = static_cast<float*>(data);
  return true;
}

static bool get_i32_ptr(napi_env env, napi_value val, int32_t** ptr, size_t* len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t offset;
  void* data = nullptr;
  if (napi_get_typedarray_info(env, val, &type, len, &data, &ab, &offset) != napi_ok) return false;
  if (type != napi_int32_array) return false;
  *ptr = static_cast<int32_t*>(data);
  return true;
}

// simulateTurn(stateF64, moves1F64, moves2F64) -> mutates stateF64 in place
static napi_value napi_simulate_turn(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *m1_ptr, *m2_ptr;
  size_t st_len, m1_len, m2_len;
  if (argc < 3 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &m1_ptr, &m1_len) ||
      !get_f64_ptr(env, args[2], &m2_ptr, &m2_len) ||
      st_len < thor::STATE_DOUBLES) {
    napi_throw_type_error(env, nullptr, "Invalid typed array arguments to simulateTurn");
    return nullptr;
  }

  thor::State st = thor::unpack_state(st_ptr);
  thor::TeamPlan t1 = thor::unpack_team_plan(m1_ptr, 1);
  thor::TeamPlan t2 = thor::unpack_team_plan(m2_ptr, 2);
  thor::Move combined[7];
  thor::combine_moves(t1, t2, combined);
  thor::resolve_turn(st, combined);
  thor::pack_state(st, st_ptr);
  return args[0];
}

// runDoubleOracle(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend, team, budgetMs, seed, popSize, topK, [threads])
// Returns { plans: Float64Array(topK*21), matrix: Float64Array(topK*topM), topK, topM, evals }
static napi_value napi_run_double_oracle(napi_env env, napi_callback_info info) {
  size_t argc = 13;
  napi_value args[13];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;

  if (argc < 12 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runDoubleOracle");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  int32_t team = 1, seed = 1, pop_size = 16, top_k = 6, threads = 1;
  double budget_ms = 50.0;
  napi_get_value_int32(env, args[7], &team);
  napi_get_value_double(env, args[8], &budget_ms);
  napi_get_value_int32(env, args[9], &seed);
  napi_get_value_int32(env, args[10], &pop_size);
  napi_get_value_int32(env, args[11], &top_k);
  if (argc >= 13) napi_get_value_int32(env, args[12], &threads);
  threads = std::max(1, std::min(16, threads));

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / (3 * thor::MOVE_DOUBLES));
  const int n_opp_seeds = static_cast<int>(opp_len / (3 * thor::MOVE_DOUBLES));

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  const double deadline_ms = std::max(8.0, budget_ms * 0.85);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int evals = 0;
  auto sim_score_pure = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    thor::State sim = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim, combined);
    return thor::evaluate_state_cpp(sim, team, w, nn);
  };
  auto sim_score = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    evals += 1;
    return sim_score_pure(my_p, opp_p);
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  // Phase 1: Evolve our population against initial opponent pool
  std::vector<ScoredPlan> pop;
  pop.reserve(pop_size);
  auto eval_my_pure = [&](const thor::TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_pure(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.65 * mn + 0.35 * (sm / std::max<size_t>(1, opp_pool.size()));
  };
  auto eval_my = [&](const thor::TeamPlan& p) {
    evals += static_cast<int>(opp_pool.size());
    return eval_my_pure(p);
  };

  std::vector<thor::TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 52.0, 32.0, rng);
  }
  pop.resize(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_pure(init_plans[i])};
  }
  evals += pop_size * static_cast<int>(opp_pool.size());
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  // Alternating Double Oracle waves: evolve our plans, then evolve best counter-response for opponent!
  const int max_waves = (threads > 1) ? 4 : 3;
  for (int wave = 0; wave < max_waves && elapsed_ms() < deadline_ms * 0.78; ++wave) {
    for (int gen = 0; gen < 3 && elapsed_ms() < deadline_ms * 0.75; ++gen) {
      const double sp = std::max(10.0, 48.0 * std::pow(0.78, wave * 3 + gen));
      const double sa = std::max(6.0, 30.0 * std::pow(0.78, wave * 3 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<thor::TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) {
        child_fit[c] = eval_my_pure(children[c]);
      }
      evals += n_children * static_cast<int>(opp_pool.size());
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    // 2b: Double Oracle opponent counter-search (find continuous counter-plan that minimizes our top-3 plans!)
    if (wave < 2 && elapsed_ms() < deadline_ms * 0.78 && opp_pool.size() < 7) {
      const int check_n = std::min<int>(3, pop.size());
      thor::TeamPlan best_counter = opp_pool[0];
      double best_counter_val = 1e18;
      for (int c = 0; c < 8 && elapsed_ms() < deadline_ms * 0.80; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        auto cand_op = thor::mutate_plan(base_st, enemy_team, base_op, 42.0, 26.0, rng);
        double avg_v = 0.0;
        for (int k = 0; k < check_n; ++k) avg_v += sim_score(pop[k].plan, cand_op);
        avg_v /= check_n;
        if (avg_v < best_counter_val) {
          best_counter_val = avg_v;
          best_counter = cand_op;
        }
      }
      opp_pool.push_back(best_counter);
      // Re-score top elites against expanded opponent pool
      for (auto& item : pop) item.fitness = eval_my(item.plan);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
  }

  // Build final exact payoff matrix of topK x topM
  const int final_k = std::min<int>(top_k, pop.size());
  const int final_m = static_cast<int>(opp_pool.size());

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, final_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, final_k * final_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * final_m, mat_ab, 0, &mat_ta);
  double* mat_out = static_cast<double*>(mat_data);

  for (int i = 0; i < final_k; ++i) {
    thor::pack_team_plan(pop[i].plan, plans_out + i * 21);
    for (int j = 0; j < final_m; ++j) {
      mat_out[i * final_m + j] = sim_score(pop[i].plan, opp_pool[j]);
    }
  }

  napi_value v_k, v_m, v_evals;
  napi_create_int32(env, final_k, &v_k);
  napi_create_int32(env, final_m, &v_m);
  napi_create_int32(env, evals, &v_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  return out_obj;
}

// evalMatrix(stateF64, myPlansF64, oppPlansF64, weightsF64, team) -> Float64Array(K * M)
static napi_value napi_eval_matrix(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  if (argc < 5 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in evalMatrix");
    return nullptr;
  }

  int32_t team = 1;
  napi_get_value_int32(env, args[4], &team);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };
  const thor::NnueNet nn{};

  const int K = static_cast<int>(my_len / 21);
  const int M = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_plans(K), opp_plans(M);
  for (int i = 0; i < K; ++i) {
    my_plans[i] = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, my_plans[i]);
  }
  for (int j = 0; j < M; ++j) {
    opp_plans[j] = thor::unpack_team_plan(opp_ptr + j * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, opp_plans[j]);
  }

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, K * M * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, K * M, mat_ab, 0, &mat_ta);
  double* out = static_cast<double*>(mat_data);

  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < M; ++j) {
      thor::State sim = base_st;
      thor::Move combined[7];
      if (team == 1) thor::combine_moves(my_plans[i], opp_plans[j], combined);
      else thor::combine_moves(opp_plans[j], my_plans[i], combined);
      thor::resolve_turn(sim, combined);
      out[i * M + j] = thor::evaluate_state_cpp(sim, team, w, nn);
    }
  }
  return mat_ta;
}

// runSmMcts(stateF64, myPlansF64, oppPlansF64, weightsF64, team, budgetMs, seed, maxDepth, cExplore)
// Multi-turn DUCT SM-MCTS inside C++ (returns { bestIndex, visits, sims })
static napi_value napi_run_sm_mcts(napi_env env, napi_callback_info info) {
  size_t argc = 9;
  napi_value args[9];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  if (argc < 9 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSmMcts");
    return nullptr;
  }

  int32_t team = 1, seed = 1, max_depth = 3;
  double budget_ms = 50.0, c_explore = 0.85;
  napi_get_value_int32(env, args[4], &team);
  napi_get_value_double(env, args[5], &budget_ms);
  napi_get_value_int32(env, args[6], &seed);
  napi_get_value_int32(env, args[7], &max_depth);
  napi_get_value_double(env, args[8], &c_explore);

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State root_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };
  const thor::NnueNet nn{};

  const int K = static_cast<int>(my_len / 21);
  const int M = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_root(K), opp_root(M);
  for (int i = 0; i < K; ++i) {
    my_root[i] = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(root_st, team, my_root[i]);
  }
  for (int j = 0; j < M; ++j) {
    opp_root[j] = thor::unpack_team_plan(opp_ptr + j * 21, enemy_team);
    thor::sanitize_team_plan(root_st, enemy_team, opp_root[j]);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  const double deadline_ms = std::max(8.0, budget_ms * 0.85);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // Root DUCT stats + 2-ply rollout with mutated continuations
  std::vector<int> my_visits(K, 0), opp_visits(M, 0);
  std::vector<double> my_sum(K, 0.0), opp_sum(M, 0.0);
  int total_visits = 0;
  int sims = 0;

  auto select_ucb = [&](const std::vector<int>& vis, const std::vector<double>& sm) {
    const int n = static_cast<int>(vis.size());
    for (int i = 0; i < n; ++i) if (vis[i] == 0) return i;
    const double log_n = std::log(total_visits + 1.0);
    int best = 0;
    double best_v = -1e18;
    for (int i = 0; i < n; ++i) {
      const double u = (sm[i] / vis[i]) + c_explore * std::sqrt(log_n / vis[i]) + rng.next() * 1e-6;
      if (u > best_v) { best_v = u; best = i; }
    }
    return best;
  };

  // Quick tactical continuation for depth >= 2 inside C++ (aim at closest enemy + advance/strafe)
  auto make_rollout_plan = [&](const thor::State& st, int tm) {
    thor::TeamPlan tp{};
    const int base_id = (tm == 1) ? 1 : 4;
    const int opp_base = (tm == 1) ? 4 : 1;
    for (int k = 0; k < 3; ++k) {
      const int sid = base_id + k;
      const thor::Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) { tp.m[k].present = false; continue; }
      tp.m[k].present = true;
      int tgt = -1; double best_d = 1e18;
      for (int e = 0; e < 3; ++e) {
        const thor::Ship& es = st.ships[opp_base + e];
        if (!es.alive) continue;
        const double d = std::hypot(es.x - s.x, es.y - s.y);
        if (d < best_d) { best_d = d; tgt = opp_base + e; }
      }
      if (tgt < 0) {
        tp.m[k] = {sid, s.x, s.y, s.rotation, thor::W_NONE, s.x, s.y, true};
        continue;
      }
      const thor::Ship& es = st.ships[tgt];
      const double ang = std::atan2(es.y - s.y, es.x - s.x) + (rng.next() - 0.5) * 1.4;
      const double step = s.speed * (0.45 + 0.45 * rng.next());
      tp.m[k].x = s.x + std::cos(ang) * step;
      tp.m[k].y = s.y + std::sin(ang) * step;
      tp.m[k].tx = es.x + (rng.next() - 0.5) * 40.0;
      tp.m[k].ty = es.y + (rng.next() - 0.5) * 40.0;
      tp.m[k].arma = (rng.next() < 0.55) ? s.arma1 : s.arma2;
    }
    thor::sanitize_team_plan(st, tm, tp);
    return tp;
  };

  while (elapsed_ms() < deadline_ms && sims < 3000) {
    const int i = select_ucb(my_visits, my_sum);
    const int j = select_ucb(opp_visits, opp_sum);

    thor::State sim = root_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_root[i], opp_root[j], combined);
    else thor::combine_moves(opp_root[j], my_root[i], combined);
    thor::resolve_turn(sim, combined);
    sims += 1;

    for (int d = 1; d < max_depth && sim.outcome == 0; ++d) {
      auto r_my = make_rollout_plan(sim, team);
      auto r_opp = make_rollout_plan(sim, enemy_team);
      if (team == 1) thor::combine_moves(r_my, r_opp, combined);
      else thor::combine_moves(r_opp, r_my, combined);
      thor::resolve_turn(sim, combined);
      sims += 1;
    }

    const double v = std::tanh(thor::evaluate_state_cpp(sim, team, w, nn) / 1200.0);
    total_visits += 1;
    my_visits[i] += 1;
    my_sum[i] += v;
    opp_visits[j] += 1;
    opp_sum[j] -= v;
  }

  int best_i = 0;
  double best_score = -1e18;
  for (int i = 0; i < K; ++i) {
    const double s = my_visits[i] > 0 ? (my_sum[i] / my_visits[i]) : -1e9;
    if (s > best_score) { best_score = s; best_i = i; }
  }

  napi_value out_obj, v_best, v_vis, v_sims;
  napi_create_object(env, &out_obj);
  napi_create_int32(env, best_i, &v_best);
  napi_create_int32(env, total_visits, &v_vis);
  napi_create_int32(env, sims, &v_sims);
  napi_set_named_property(env, out_obj, "bestIndex", v_best);
  napi_set_named_property(env, out_obj, "visits", v_vis);
  napi_set_named_property(env, out_obj, "sims", v_sims);
  return out_obj;
}

// runDoubleOracleH2: 2-turn horizon (H=2) + EMP-setup lookahead + human-like evasive opponent modeling
static napi_value napi_run_double_oracle_h2(napi_env env, napi_callback_info info) {
  size_t argc = 12;
  napi_value args[12];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;

  if (argc < 12 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runDoubleOracleH2");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  int32_t team = 1, seed = 1, pop_size = 18, top_k = 6;
  double budget_ms = 50.0;
  napi_get_value_int32(env, args[7], &team);
  napi_get_value_double(env, args[8], &budget_ms);
  napi_get_value_int32(env, args[9], &seed);
  napi_get_value_int32(env, args[10], &pop_size);
  napi_get_value_int32(env, args[11], &top_k);

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));

  // Inject 2 human-like lateral-juke/kiting plans into opp_pool so bot doesn't overfit to predictable bot movement
  auto make_evasive_plan = [&](const thor::State& st, int tm, double side_sign) {
    thor::TeamPlan tp{};
    const int base_id = (tm == 1) ? 1 : 4;
    const int opp_base = (tm == 1) ? 4 : 1;
    for (int k = 0; k < 3; ++k) {
      const int sid = base_id + k;
      const thor::Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) { tp.m[k].present = false; continue; }
      tp.m[k].present = true;
      int tgt = -1; double best_hp = 1e18;
      for (int e = 0; e < 3; ++e) {
        const thor::Ship& es = st.ships[opp_base + e];
        if (!es.alive) continue;
        if (es.hp < best_hp) { best_hp = es.hp; tgt = opp_base + e; }
      }
      if (tgt < 0) {
        tp.m[k] = {sid, s.x, s.y, s.rotation, thor::W_NONE, s.x, s.y, true};
        continue;
      }
      const thor::Ship& es = st.ships[tgt];
      const double ang = std::atan2(es.y - s.y, es.x - s.x);
      // Perpendicular kiting (90 deg + slight retreat)
      const double move_ang = ang + side_sign * (thor::PI * 0.58);
      const double step = s.speed * 0.88;
      tp.m[k].x = s.x + std::cos(move_ang) * step;
      tp.m[k].y = s.y + std::sin(move_ang) * step;
      tp.m[k].tx = es.x;
      tp.m[k].ty = es.y;
      if (s.arma1 == thor::W_LASER || s.arma2 == thor::W_LASER) tp.m[k].arma = thor::W_LASER;
      else if (s.arma1 == thor::W_TORPEDO || s.arma2 == thor::W_TORPEDO) tp.m[k].arma = thor::W_TORPEDO;
      else tp.m[k].arma = s.arma1;
    }
    thor::sanitize_team_plan(st, tm, tp);
    return tp;
  };
  opp_pool.push_back(make_evasive_plan(base_st, enemy_team, 1.0));
  opp_pool.push_back(make_evasive_plan(base_st, enemy_team, -1.0));

  // Fast tactical turn-2 continuation (with EMP-rush & finish-kill awareness)
  auto make_tactical_t2 = [&](const thor::State& st, int tm) {
    thor::TeamPlan tp{};
    const int base_id = (tm == 1) ? 1 : 4;
    const int opp_base = (tm == 1) ? 4 : 1;
    for (int k = 0; k < 3; ++k) {
      const int sid = base_id + k;
      const thor::Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) { tp.m[k].present = false; continue; }
      tp.m[k].present = true;
      int tgt = -1; double best_score = 1e18;
      for (int e = 0; e < 3; ++e) {
        const thor::Ship& es = st.ships[opp_base + e];
        if (!es.alive) continue;
        const double sc = es.hp + std::hypot(es.x - s.x, es.y - s.y) * 0.6;
        if (sc < best_score) { best_score = sc; tgt = opp_base + e; }
      }
      if (tgt < 0) {
        tp.m[k] = {sid, s.x, s.y, s.rotation, thor::W_NONE, s.x, s.y, true};
        continue;
      }
      const thor::Ship& es = st.ships[tgt];
      const double d = std::hypot(es.x - s.x, es.y - s.y);
      const double ang = std::atan2(es.y - s.y, es.x - s.x);
      const bool has_emp = (s.arma1 == thor::W_EMP || s.arma2 == thor::W_EMP);
      const bool has_laser = (s.arma1 == thor::W_LASER || s.arma2 == thor::W_LASER);
      const bool has_torp = (s.arma1 == thor::W_TORPEDO || s.arma2 == thor::W_TORPEDO);
      const bool has_gran = (s.arma1 == thor::W_GRENADE || s.arma2 == thor::W_GRENADE);

      if (has_emp && !es.disabled && d <= s.speed + 55.0) {
        // Rush into EMP range and stun!
        const double step = std::min(s.speed, std::max(0.0, d - 28.0));
        tp.m[k].x = s.x + std::cos(ang) * step;
        tp.m[k].y = s.y + std::sin(ang) * step;
        tp.m[k].tx = es.x;
        tp.m[k].ty = es.y;
        tp.m[k].arma = thor::W_EMP;
      } else {
        const double strafe = ang + ((k % 2 == 0) ? 1.25 : -1.25);
        const double step = s.speed * 0.80;
        tp.m[k].x = s.x + std::cos(strafe) * step;
        tp.m[k].y = s.y + std::sin(strafe) * step;
        tp.m[k].tx = es.x;
        tp.m[k].ty = es.y;
        if (st.cenario == 1 && has_gran) tp.m[k].arma = thor::W_GRENADE;
        else if (has_laser) tp.m[k].arma = thor::W_LASER;
        else if (has_torp && d < 380.0 && st.cenario != 1) tp.m[k].arma = thor::W_TORPEDO;
        else if (has_gran) tp.m[k].arma = thor::W_GRENADE;
        else if (has_torp && d < 380.0) tp.m[k].arma = thor::W_TORPEDO;
        else tp.m[k].arma = s.arma1;
      }
    }
    thor::sanitize_team_plan(st, tm, tp);
    return tp;
  };

  const auto t0 = std::chrono::steady_clock::now();
  const double deadline_ms = std::max(10.0, budget_ms * 0.85);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int evals = 0;
  auto sim_score_h2 = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p, bool do_h2) {
    thor::State sim1 = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim1, combined);
    evals += 1;
    const double v1 = thor::evaluate_state_cpp(sim1, team, w, nn);
    if (!do_h2 || sim1.outcome != 0) return v1;

    thor::State sim2 = sim1;
    auto my_t2 = make_tactical_t2(sim1, team);
    auto opp_t2 = make_tactical_t2(sim1, enemy_team);
    if (team == 1) thor::combine_moves(my_t2, opp_t2, combined);
    else thor::combine_moves(opp_t2, my_t2, combined);
    thor::resolve_turn(sim2, combined);
    evals += 1;
    const double v2 = thor::evaluate_state_cpp(sim2, team, w, nn);
    return 0.62 * v1 + 0.38 * v2;
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  auto eval_my = [&](const thor::TeamPlan& p, bool do_h2) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_h2(p, op, do_h2);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.60 * mn + 0.40 * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  // Phase 1: Fast 1-ply exploration + H=2 refinement
  std::vector<ScoredPlan> pop;
  pop.reserve(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    if (i >= 3 && elapsed_ms() > deadline_ms * 0.55) break;
    thor::TeamPlan p = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 55.0, 34.0, rng);
    pop.push_back({p, eval_my(p, false)});
  }
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; wave < 2 && elapsed_ms() < deadline_ms * 0.72; ++wave) {
    for (int gen = 0; gen < 3 && elapsed_ms() < deadline_ms * 0.68; ++gen) {
      const double sp = std::max(10.0, 48.0 * std::pow(0.78, wave * 3 + gen));
      const double sa = std::max(6.0, 30.0 * std::pow(0.78, wave * 3 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      while (static_cast<int>(next_pop.size()) < pop_size && elapsed_ms() < deadline_ms * 0.68) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        auto child = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
        next_pop.push_back({child, eval_my(child, wave >= 1)});
      }
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    if (wave == 0 && elapsed_ms() < deadline_ms * 0.72 && opp_pool.size() < 8) {
      const int check_n = std::min<int>(3, pop.size());
      thor::TeamPlan best_counter = opp_pool[0];
      double best_counter_val = 1e18;
      for (int c = 0; c < 8 && elapsed_ms() < deadline_ms * 0.75; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        auto cand_op = thor::mutate_plan(base_st, enemy_team, base_op, 44.0, 28.0, rng);
        double avg_v = 0.0;
        for (int k = 0; k < check_n; ++k) avg_v += sim_score_h2(pop[k].plan, cand_op, false);
        avg_v /= check_n;
        if (avg_v < best_counter_val) {
          best_counter_val = avg_v;
          best_counter = cand_op;
        }
      }
      opp_pool.push_back(best_counter);
    }
  }

  // Final H=2 exact payoff matrix on top-K x opp_pool
  const int final_k = std::min<int>(top_k, pop.size());
  const int final_m = static_cast<int>(opp_pool.size());

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, final_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, final_k * final_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * final_m, mat_ab, 0, &mat_ta);
  double* mat_out = static_cast<double*>(mat_data);

  for (int i = 0; i < final_k; ++i) {
    thor::pack_team_plan(pop[i].plan, plans_out + i * 21);
    for (int j = 0; j < final_m; ++j) {
      mat_out[i * final_m + j] = sim_score_h2(pop[i].plan, opp_pool[j], true);
    }
  }

  napi_value v_k, v_m, v_evals;
  napi_create_int32(env, final_k, &v_k);
  napi_create_int32(env, final_m, &v_m);
  napi_create_int32(env, evals, &v_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  return out_obj;
}

// alphastarForward(stateF64, asWeightsF32, team) -> { move_logits, tgt_logits, wep_logits, aim_logits, value }
static napi_value napi_alphastar_forward(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;
  int32_t team = 1;
  if (argc < 3 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &as_ptr, &as_len) ||
      st_len < thor::STATE_DOUBLES || as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid arguments to alphastarForward");
    return nullptr;
  }
  napi_get_value_int32(env, args[2], &team);

  const thor::State st = thor::unpack_state(st_ptr, st_len);
  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  thor::AlphaStarNetCPP::Output out{};
  as_net.forward_state(st, team, out, true);

  auto make_f32 = [&](const float* src, size_t n) {
    napi_value ab, ta;
    void* data = nullptr;
    napi_create_arraybuffer(env, n * sizeof(float), &data, &ab);
    std::memcpy(data, src, n * sizeof(float));
    napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta);
    return ta;
  };

  napi_value obj, v_val, v_coord;
  napi_create_object(env, &obj);
  napi_create_double(env, static_cast<double>(out.value), &v_val);
  napi_get_boolean(env, as_net.use_coord, &v_coord);
  napi_set_named_property(env, obj, "move_logits", make_f32(out.move_logits, static_cast<size_t>(3 * as_net.move_bins)));
  napi_set_named_property(env, obj, "tgt_logits", make_f32(out.tgt_logits, 9));
  napi_set_named_property(env, obj, "wep_logits", make_f32(out.wep_logits, 6));
  napi_set_named_property(env, obj, "aim_logits", make_f32(out.aim_logits, 27));
  napi_set_named_property(env, obj, "own_h", make_f32(out.own_h, static_cast<size_t>(3 * as_net.d_model)));
  napi_set_named_property(env, obj, "use_coord", v_coord);
  napi_set_named_property(env, obj, "value", v_val);
  return obj;
}

// runDoubleOracleAlphaStar(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                          asWeightsF32, asValueBlend, h2Weight, team, budgetMs, seed, popSize, topK, threads)
static napi_value napi_run_double_oracle_alphastar(napi_env env, napi_callback_info info) {
  size_t argc = 16;
  napi_value args[16];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;

  if (argc < 16 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &as_ptr, &as_len) ||
      as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runDoubleOracleAlphaStar");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0, as_value_blend = 0.65, h2_weight = 0.45, budget_ms = 80.0;
  int32_t team = 1, seed = 1, pop_size = 20, top_k = 6, threads = 1;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  napi_get_value_double(env, args[8], &as_value_blend);
  napi_get_value_double(env, args[9], &h2_weight);
  napi_get_value_int32(env, args[10], &team);
  napi_get_value_double(env, args[11], &budget_ms);
  napi_get_value_int32(env, args[12], &seed);
  napi_get_value_int32(env, args[13], &pop_size);
  napi_get_value_int32(env, args[14], &top_k);
  napi_get_value_int32(env, args[15], &threads);
  threads = std::max(1, std::min(16, threads));

  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();

  // Detecta regime de Endgame (<= 2 naves vivas por lado) para aprofundar horizonte e precisão fina
  int my_alive_cnt = 0, opp_alive_cnt = 0;
  for (int i = 1; i <= 6; ++i) {
    if (!base_st.ships[i].alive) continue;
    if (base_st.ships[i].team == team) my_alive_cnt += 1;
    else opp_alive_cnt += 1;
  }
  const bool is_endgame_duel = (my_alive_cnt <= 2 && opp_alive_cnt <= 2);

  // True arbitrary-time anytime scaling (works for 100ms, 500ms, 2s, 5s, 10s, 20s, 42s+ with no fixed wave cap!)
  const int t2_samples = (h2_weight > 0.0)
    ? ((budget_ms >= 7500.0) ? 4 : ((budget_ms >= 1100.0) ? 3 : ((budget_ms >= 350.0) ? 2 : 1)))
    : 0;
  // Com tiling 4x FMA (0.29ms/fwd) + Sequential Halving + H=3 seletivo (~65% menos forwards H=3),
  // destrava H=3 global em >= 3500ms (sobra +1.2s para Stage 1 em 5s!) e em Endgame <=2v2 já em >= 1200ms (H=4 em >= 4500ms)!
  const bool do_h3_cfg = (h2_weight > 0.0 && (budget_ms >= 3500.0 || (is_endgame_duel && budget_ms >= 1200.0)));
  const bool do_h4_cfg = (do_h3_cfg && is_endgame_duel && budget_ms >= 4500.0);
  const double h3_weight = do_h3_cfg ? (do_h4_cfg ? 0.32 : 0.25) : 0.0;
  const int max_opp_pool = (budget_ms >= 15000.0) ? 26
    : (budget_ms >= 8000.0) ? 22
    : (budget_ms >= 4000.0) ? 18
    : (budget_ms >= 1100.0) ? 16
    : (budget_ms >= 350.0) ? 12 : 9;

  // Calibração dinâmica do custo de forward após batch duplo + AVX2 2x4 FMA intrínseco (v3 ~0.24ms/eval em par!)
  const double net_cost_scale = (static_cast<double>(as_net.d_model) / 128.0) *
                                (static_cast<double>(as_net.d_model) / 128.0) *
                                (static_cast<double>(as_net.n_layers) / 3.0);
  const double est_fwd_ms = 0.118 * net_cost_scale;
  // Expansão H=3/H=4 seletiva roda apenas nos ~2 pares ativos do mini-Nash de Turno 2 (em vez de todos os R*R!)
  const double extra_h3_fwds = do_h4_cfg ? 8.0 : (do_h3_cfg ? 4.5 : 0.0);
  const double eff_k_h2 = (top_k >= 6) ? std::max(4.0, std::ceil(top_k * 0.55)) : static_cast<double>(top_k);
  const double est_h1_ms = (top_k * max_opp_pool * 2.0 * est_fwd_ms) / threads;
  const double est_h2_ms = (t2_samples > 0)
    ? (eff_k_h2 * max_opp_pool * (2.0 * t2_samples * t2_samples + extra_h3_fwds) * est_fwd_ms) / threads
    : 0.0;
  const double est_stage2_ms = std::min(budget_ms * 0.58, est_h1_ms + est_h2_ms);
  const double stage1_deadline = std::max(10.0, budget_ms * 0.90 - est_stage2_ms);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int evals = 0;
  auto sim_score_fast = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    thor::State sim = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim, combined);
    return thor::evaluate_state_cpp(sim, team, w, nn);
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  auto eval_my_fast = [&](const thor::TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_fast(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.65 * mn + 0.35 * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  // Stage 1: Full-budget clock-driven C++ Double Oracle evolution (no fixed wave cap!)
  std::vector<thor::TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 50.0, 30.0, rng);
  }
  std::vector<ScoredPlan> pop(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_fast(init_plans[i])};
  }
  evals += pop_size * static_cast<int>(opp_pool.size());
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; elapsed_ms() < stage1_deadline; ++wave) {
    // Cyclic annealing so long budgets (>2s) keep exploring fresh basins as well as fine-tuning!
    const int phase = wave % 10;
    for (int gen = 0; gen < 3 && elapsed_ms() < stage1_deadline; ++gen) {
      const double sp = std::max(6.0, 48.0 * std::pow(0.84, phase * 2 + gen));
      const double sa = std::max(4.0, 28.0 * std::pow(0.84, phase * 2 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<thor::TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) {
        child_fit[c] = eval_my_fast(children[c]);
      }
      evals += n_children * static_cast<int>(opp_pool.size());
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    if (elapsed_ms() < stage1_deadline && static_cast<int>(opp_pool.size()) < max_opp_pool) {
      const int check_n = std::min<int>(8, pop.size());
      // Softmax / Nash-like weights over top elites so opponent counter-search targets our strongest plans!
      double pw[8], pw_sum = 0.0;
      const double f_max = pop[0].fitness;
      for (int k = 0; k < check_n; ++k) {
        pw[k] = std::exp(std::max(-6.0, (pop[k].fitness - f_max) / 220.0));
        pw_sum += pw[k];
      }
      for (int k = 0; k < check_n; ++k) pw[k] /= std::max(1e-9, pw_sum);

      const int counter_cands = (budget_ms >= 4000.0) ? 24 : ((budget_ms >= 350.0) ? 16 : 10);
      std::vector<thor::TeamPlan> cand_ops(counter_cands);
      for (int c = 0; c < counter_cands; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        cand_ops[c] = thor::mutate_plan(base_st, enemy_team, base_op, 44.0, 28.0, rng);
      }
      std::vector<double> cand_vals(counter_cands, 1e18);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < counter_cands; ++c) {
        double w_v = 0.0;
        for (int k = 0; k < check_n; ++k) w_v += pw[k] * sim_score_fast(pop[k].plan, cand_ops[c]);
        cand_vals[c] = w_v;
      }
      evals += counter_cands * check_n;
      int best_c = 0;
      for (int c = 1; c < counter_cands; ++c) {
        if (cand_vals[c] < cand_vals[best_c]) best_c = c;
      }
      opp_pool.push_back(cand_ops[best_c]);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int i = 0; i < static_cast<int>(pop.size()); ++i) {
        pop[i].fitness = eval_my_fast(pop[i].plan);
      }
      evals += static_cast<int>(pop.size()) * static_cast<int>(opp_pool.size());
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
  }

  // Pick diverse top-K elites from evolved population
  std::vector<thor::TeamPlan> final_plans;
  final_plans.reserve(top_k);
  for (int i = 0; i < static_cast<int>(pop.size()) && static_cast<int>(final_plans.size()) < top_k; ++i) {
    bool dup = false;
    for (const auto& fp : final_plans) {
      double diff = 0.0;
      for (int k = 0; k < 3; ++k) {
        diff += std::abs(fp.m[k].x - pop[i].plan.m[k].x) + std::abs(fp.m[k].y - pop[i].plan.m[k].y) +
                std::abs(fp.m[k].tx - pop[i].plan.m[k].tx) + std::abs(fp.m[k].ty - pop[i].plan.m[k].ty) +
                (fp.m[k].arma != pop[i].plan.m[k].arma ? 50.0 : 0.0);
      }
      if (diff < 18.0) { dup = true; break; }
    }
    if (!dup) final_plans.push_back(pop[i].plan);
  }
  while (static_cast<int>(final_plans.size()) < std::min<int>(top_k, pop.size())) {
    final_plans.push_back(pop[final_plans.size()].plan);
  }
  // Protege a semente neural greedy pura (my_seeds[0]) contra descarte prematuro pelo filtro raso H=1 do Stage 1,
  // MAS apenas quando não for um erro tático óbvio no Turno 1 (ex.: bater em asteroide/Buraco Negro):
  if (n_my_seeds > 0 && !final_plans.empty() && !pop.empty()) {
    bool has_greedy = false;
    for (const auto& fp : final_plans) {
      double diff = 0.0;
      for (int k = 0; k < 3; ++k) {
        diff += std::abs(fp.m[k].x - my_seeds[0].m[k].x) + std::abs(fp.m[k].y - my_seeds[0].m[k].y) +
                std::abs(fp.m[k].tx - my_seeds[0].m[k].tx) + std::abs(fp.m[k].ty - my_seeds[0].m[k].ty) +
                (fp.m[k].arma != my_seeds[0].m[k].arma ? 50.0 : 0.0);
      }
      if (diff < 28.0) { has_greedy = true; break; }
    }
    if (!has_greedy && eval_my_fast(my_seeds[0]) >= pop[0].fitness - 220.0) {
      final_plans.back() = my_seeds[0];
    }
  }

  const int final_k = static_cast<int>(final_plans.size());
  const int final_m = static_cast<int>(opp_pool.size());

  std::vector<double> mat_buf(static_cast<size_t>(final_k * final_m), 0.0);

  // Fast R x R (up to 4x4) zero-sum Nash value + strategies via regret matching (for Turn-2 subgame)
  auto solve_mini_nash = [](const double sub[4][4], int R, double rp_out[4] = nullptr, double cp_out[4] = nullptr) -> double {
    if (R == 1) {
      if (rp_out) rp_out[0] = 1.0;
      if (cp_out) cp_out[0] = 1.0;
      return sub[0][0];
    }
    double r_reg[4] = {0, 0, 0, 0}, c_reg[4] = {0, 0, 0, 0};
    double r_sum[4] = {0, 0, 0, 0}, c_sum[4] = {0, 0, 0, 0};
    const int iters = 50;
    for (int it = 0; it < iters; ++it) {
      double rp[4], cp[4], rs = 0.0, cs = 0.0;
      for (int a = 0; a < R; ++a) { rp[a] = std::max(0.0, r_reg[a]); rs += rp[a]; }
      for (int b = 0; b < R; ++b) { cp[b] = std::max(0.0, c_reg[b]); cs += cp[b]; }
      for (int a = 0; a < R; ++a) rp[a] = (rs > 1e-9) ? (rp[a] / rs) : (1.0 / R);
      for (int b = 0; b < R; ++b) cp[b] = (cs > 1e-9) ? (cp[b] / cs) : (1.0 / R);
      for (int a = 0; a < R; ++a) r_sum[a] += rp[a];
      for (int b = 0; b < R; ++b) c_sum[b] += cp[b];
      double ev = 0.0;
      double row_u[4] = {0, 0, 0, 0}, col_u[4] = {0, 0, 0, 0};
      for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
          row_u[a] += sub[a][b] * cp[b];
          col_u[b] += sub[a][b] * rp[a];
          ev += rp[a] * sub[a][b] * cp[b];
        }
      }
      for (int a = 0; a < R; ++a) r_reg[a] += (row_u[a] - ev);
      for (int b = 0; b < R; ++b) c_reg[b] += (ev - col_u[b]);
    }
    double val = 0.0;
    for (int a = 0; a < R; ++a) {
      const double ra = r_sum[a] / iters;
      if (rp_out) rp_out[a] = ra;
      for (int b = 0; b < R; ++b) {
        const double cb = c_sum[b] / iters;
        if (cp_out && a == 0) cp_out[b] = cb;
        val += ra * sub[a][b] * cb;
      }
    }
    return val;
  };

  // Stage 2A: Exact Turn-1 Physics + Neural V(sim1) screen across ALL final_k x final_m cells
  int as_evals = 0;
  const int total_cells = final_k * final_m;
  const bool do_h2_cfg = (h2_weight > 0.0 && t2_samples >= 1);
  const double v1_blend = do_h2_cfg ? (as_value_blend * 0.25) : as_value_blend;
  const double hard_deadline = budget_ms * 0.96;

  std::vector<thor::State> sim1_cache(total_cells);
  std::vector<thor::AlphaStarNetCPP::Output> out1_my_cache(total_cells);
  std::vector<thor::AlphaStarNetCPP::Output> out1_opp_cache(total_cells);
  std::vector<uint8_t> out1_valid(total_cells, 0);
  std::vector<double> score1_cache(total_cells, 0.0);
  std::vector<uint8_t> sim1_terminal(total_cells, 0);

  #pragma omp parallel for schedule(dynamic) reduction(+:as_evals,evals) if(threads > 1) num_threads(threads)
  for (int idx = 0; idx < total_cells; ++idx) {
    const int i = idx / final_m;
    const int j = idx % final_m;

    thor::State sim1 = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(final_plans[i], opp_pool[j], combined);
    else thor::combine_moves(opp_pool[j], final_plans[i], combined);
    thor::resolve_turn(sim1, combined);
    evals += 1;
    sim1_cache[idx] = sim1;

    if (sim1.outcome != 0) {
      sim1_terminal[idx] = 1;
      const double tv = (sim1.outcome == 3) ? 0.0 : ((sim1.outcome == team) ? 10000.0 : -10000.0);
      score1_cache[idx] = tv;
      mat_buf[idx] = tv;
      continue;
    }

    const double v1_tac = thor::evaluate_state_cpp(sim1, team, w, nn);
    const double now_ms = elapsed_ms();
    if (now_ms > hard_deadline) {
      score1_cache[idx] = v1_tac;
      mat_buf[idx] = v1_tac;
      continue;
    }

    // Batch duplo (team + enemy_team em 1 única passagem pelos pesos L2/L3 + cache Stage 2A->2B!)
    as_net.forward_state_pair(sim1, team, out1_my_cache[idx], enemy_team, out1_opp_cache[idx], do_h2_cfg);
    out1_valid[idx] = 1;
    as_evals += 2;

    const double v1_as = 0.5 * (static_cast<double>(out1_my_cache[idx].value) - static_cast<double>(out1_opp_cache[idx].value)) * 1800.0;
    const double s1 = (1.0 - v1_blend) * v1_tac + v1_blend * v1_as;
    score1_cache[idx] = s1;
    mat_buf[idx] = s1;
  }

  // Stage 2B: Sequential Halving (Gumbel AlphaZero-inspired) — poda linhas dominadas e concentra H=2/H=3/H=4 nos finalistas!
  std::vector<int> returned_rows(final_k);
  for (int i = 0; i < final_k; ++i) returned_rows[i] = i;

  if (do_h2_cfg && elapsed_ms() < budget_ms * 0.90) {
    std::vector<int> row_order(final_k);
    std::vector<double> row_rank(final_k, 0.0);
    for (int i = 0; i < final_k; ++i) {
      row_order[i] = i;
      double mn = 1e18, sm = 0.0;
      for (int j = 0; j < final_m; ++j) {
        const double v = score1_cache[i * final_m + j];
        if (v < mn) mn = v;
        sm += v;
      }
      row_rank[i] = 0.65 * mn + 0.35 * (sm / std::max(1, final_m));
    }
    std::sort(row_order.begin(), row_order.end(), [&](int a, int b) { return row_rank[a] > row_rank[b]; });
    const int survive_k = (final_k >= 6) ? std::max(4, static_cast<int>(std::ceil(final_k * 0.55))) : final_k;

    std::vector<int> deep_cells;
    deep_cells.reserve(survive_k * final_m);
    for (int ri = 0; ri < survive_k; ++ri) {
      const int row_i = row_order[ri];
      for (int j = 0; j < final_m; ++j) {
        const int idx = row_i * final_m + j;
        if (!sim1_terminal[idx] && out1_valid[idx]) deep_cells.push_back(idx);
      }
    }

    std::vector<uint8_t> cell_h2_done(total_cells, 0);
    const int n_deep = static_cast<int>(deep_cells.size());
    #pragma omp parallel for schedule(dynamic) reduction(+:as_evals,evals) if(threads > 1) num_threads(threads)
    for (int di = 0; di < n_deep; ++di) {
      const int idx = deep_cells[di];
      const double now_ms = elapsed_ms();
      if (now_ms >= budget_ms * 0.94) continue;

      const thor::State& sim1 = sim1_cache[idx];
      const double score1 = score1_cache[idx];
      const thor::AlphaStarNetCPP::Output& out1_my = out1_my_cache[idx];
      const thor::AlphaStarNetCPP::Output& out1_opp = out1_opp_cache[idx];

      const int R = (now_ms < budget_ms * 0.85) ? t2_samples : 1;
      const bool do_h3 = do_h3_cfg && (now_ms < budget_ms * 0.83);
      const bool do_h4 = do_h4_cfg && do_h3 && (now_ms < budget_ms * 0.78);
      thor::Rng local_rng(static_cast<uint32_t>(seed * 131 + idx * 17 + 7));
      thor::TeamPlan my_t2[4], opp_t2[4];
      my_t2[0] = thor::AlphaStarNetCPP::decode_greedy(sim1, team, out1_my);
      opp_t2[0] = thor::AlphaStarNetCPP::decode_greedy(sim1, enemy_team, out1_opp);
      for (int r = 1; r < R; ++r) {
        const double temp = (r == 1) ? 0.55 : ((r == 2) ? 0.85 : 1.05);
        my_t2[r] = as_net.decode_plan_ar(sim1, team, out1_my, temp, &local_rng);
        opp_t2[r] = as_net.decode_plan_ar(sim1, enemy_team, out1_opp, temp, &local_rng);
      }

      thor::Move combined[7];
      double sub_mat[4][4];
      thor::State sim2_arr[4][4];
      thor::AlphaStarNetCPP::Output out2_my_arr[4][4];
      thor::AlphaStarNetCPP::Output out2_opp_arr[4][4];
      uint8_t sim2_nonterm[4][4] = {};

      for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
          thor::State sim2 = sim1;
          if (team == 1) thor::combine_moves(my_t2[a], opp_t2[b], combined);
          else thor::combine_moves(opp_t2[b], my_t2[a], combined);
          thor::resolve_turn(sim2, combined);
          evals += 1;

          if (sim2.outcome != 0) {
            sub_mat[a][b] = (sim2.outcome == 3) ? 0.0 : ((sim2.outcome == team) ? 10000.0 : -10000.0);
          } else {
            thor::AlphaStarNetCPP::Output out2_my{}, out2_opp{};
            as_net.forward_state_pair(sim2, team, out2_my, enemy_team, out2_opp, do_h3);
            as_evals += 2;
            const double v2_as = 0.5 * (static_cast<double>(out2_my.value) - static_cast<double>(out2_opp.value)) * 1800.0;
            const double v2_tac = thor::evaluate_state_cpp(sim2, team, w, nn);
            sub_mat[a][b] = (1.0 - as_value_blend) * v2_tac + as_value_blend * v2_as;
            if (do_h3) {
              sim2_arr[a][b] = sim2;
              out2_my_arr[a][b] = out2_my;
              out2_opp_arr[a][b] = out2_opp;
              sim2_nonterm[a][b] = 1;
            }
          }
        }
      }

      // Expansão H=3/H=4 seletiva APENAS nos pares ativos do mini-Nash de Turno 2 (corta ~65% dos forwards H=3!)
      double score2 = 0.0;
      if (do_h3) {
        double rp2[4] = {0, 0, 0, 0}, cp2[4] = {0, 0, 0, 0};
        solve_mini_nash(sub_mat, R, rp2, cp2);
        int best_a = 0, best_b = 0;
        double best_prob = -1.0;
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            const double p_ab = rp2[a] * cp2[b];
            if (p_ab > best_prob) { best_prob = p_ab; best_a = a; best_b = b; }
          }
        }
        uint8_t h3_exp[4][4] = {};
        double h3_delta_sum = 0.0;
        int h3_cnt = 0;
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            if (!sim2_nonterm[a][b]) continue;
            const double p_ab = rp2[a] * cp2[b];
            if (p_ab < 0.12 && !(a == best_a && b == best_b)) continue;
            const thor::State& sim2 = sim2_arr[a][b];
            const thor::TeamPlan my_t3 = thor::AlphaStarNetCPP::decode_greedy(sim2, team, out2_my_arr[a][b]);
            const thor::TeamPlan opp_t3 = thor::AlphaStarNetCPP::decode_greedy(sim2, enemy_team, out2_opp_arr[a][b]);
            thor::State sim3 = sim2;
            if (team == 1) thor::combine_moves(my_t3, opp_t3, combined);
            else thor::combine_moves(opp_t3, my_t3, combined);
            thor::resolve_turn(sim3, combined);
            evals += 1;

            double s3 = 0.0;
            if (sim3.outcome != 0) {
              s3 = (sim3.outcome == 3) ? 0.0 : ((sim3.outcome == team) ? 10000.0 : -10000.0);
            } else {
              thor::AlphaStarNetCPP::Output out3_my{}, out3_opp{};
              as_net.forward_state_pair(sim3, team, out3_my, enemy_team, out3_opp, do_h4);
              as_evals += 2;
              const double v3_as = 0.5 * (static_cast<double>(out3_my.value) - static_cast<double>(out3_opp.value)) * 1800.0;
              const double v3_tac = thor::evaluate_state_cpp(sim3, team, w, nn);
              s3 = (1.0 - as_value_blend) * v3_tac + as_value_blend * v3_as;

              if (do_h4) {
                const thor::TeamPlan my_t4 = thor::AlphaStarNetCPP::decode_greedy(sim3, team, out3_my);
                const thor::TeamPlan opp_t4 = thor::AlphaStarNetCPP::decode_greedy(sim3, enemy_team, out3_opp);
                thor::State sim4 = sim3;
                if (team == 1) thor::combine_moves(my_t4, opp_t4, combined);
                else thor::combine_moves(opp_t4, my_t4, combined);
                thor::resolve_turn(sim4, combined);
                evals += 1;
                double s4 = 0.0;
                if (sim4.outcome != 0) {
                  s4 = (sim4.outcome == 3) ? 0.0 : ((sim4.outcome == team) ? 10000.0 : -10000.0);
                } else {
                  thor::AlphaStarNetCPP::Output out4_my{}, out4_opp{};
                  as_net.forward_state_pair(sim4, team, out4_my, enemy_team, out4_opp, false);
                  as_evals += 2;
                  const double v4_as = 0.5 * (static_cast<double>(out4_my.value) - static_cast<double>(out4_opp.value)) * 1800.0;
                  const double v4_tac = thor::evaluate_state_cpp(sim4, team, w, nn);
                  s4 = (1.0 - as_value_blend) * v4_tac + as_value_blend * v4_as;
                }
                s3 = 0.65 * s3 + 0.35 * s4;
              }
            }
            const double prev_s2 = sub_mat[a][b];
            sub_mat[a][b] = (1.0 - h3_weight) * prev_s2 + h3_weight * s3;
            h3_delta_sum += (sub_mat[a][b] - prev_s2);
            h3_cnt += 1;
            h3_exp[a][b] = 1;
          }
        }
        if (h3_cnt > 0) {
          const double mean_h3_d = h3_delta_sum / h3_cnt;
          for (int a = 0; a < R; ++a) {
            for (int b = 0; b < R; ++b) {
              if (sim2_nonterm[a][b] && !h3_exp[a][b]) sub_mat[a][b] += mean_h3_d;
            }
          }
        }
        score2 = solve_mini_nash(sub_mat, R);
      } else {
        score2 = solve_mini_nash(sub_mat, R);
      }
      mat_buf[idx] = (1.0 - h2_weight) * score1 + h2_weight * score2;
      cell_h2_done[idx] = 1;
    }

    // Calibração de escala H=1 -> H=2 nas linhas podadas quando há Mini-Nash no Turno 2 (t2_samples >= 2):
    // Impede que linhas podadas vençam o Nash por ilusão de horizonte quando o Turno 2 tem perda global!
    if (t2_samples >= 2) {
      double global_d_sum = 0.0;
      int global_d_cnt = 0;
      std::vector<double> col_d_sum(final_m, 0.0);
      std::vector<int> col_d_cnt(final_m, 0);
      for (int idx = 0; idx < total_cells; ++idx) {
        if (!cell_h2_done[idx]) continue;
        const int j = idx % final_m;
        const double d = mat_buf[idx] - score1_cache[idx];
        col_d_sum[j] += d;
        col_d_cnt[j] += 1;
        global_d_sum += d;
        global_d_cnt += 1;
      }
      if (global_d_cnt > 0) {
        const double global_mean = global_d_sum / global_d_cnt;
        for (int idx = 0; idx < total_cells; ++idx) {
          if (cell_h2_done[idx] || sim1_terminal[idx]) continue;
          const int j = idx % final_m;
          const double cd = (col_d_cnt[j] > 0) ? (col_d_sum[j] / col_d_cnt[j]) : global_mean;
          mat_buf[idx] = score1_cache[idx] + cd - 12.0;
        }
      }
    }
  }

  const int out_k = static_cast<int>(returned_rows.size());
  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, out_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, out_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, out_k * final_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, out_k * final_m, mat_ab, 0, &mat_ta);
  double* mat_out = static_cast<double*>(mat_data);

  for (int ri = 0; ri < out_k; ++ri) {
    const int src_i = returned_rows[ri];
    thor::pack_team_plan(final_plans[src_i], plans_out + ri * 21);
    std::memcpy(mat_out + ri * final_m, mat_buf.data() + src_i * final_m, sizeof(double) * final_m);
  }

  napi_value v_k, v_m, v_evals, v_as_evals;
  napi_create_int32(env, out_k, &v_k);
  napi_create_int32(env, final_m, &v_m);
  napi_create_int32(env, evals, &v_evals);
  napi_create_int32(env, as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

// runSmMctsAlphaStar(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                    asWeightsF32, asValueBlend, team, budgetMs, seed, rootK, maxDepth, threads)
static napi_value napi_run_sm_mcts_alphastar(napi_env env, napi_callback_info info) {
  size_t argc = 15;
  napi_value args[15];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;

  if (argc < 15 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &as_ptr, &as_len) ||
      as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSmMctsAlphaStar");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0, as_value_blend = 0.35, budget_ms = 500.0;
  int32_t team = 1, seed = 1, root_k = 10, max_depth = 8, threads = 1;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  napi_get_value_double(env, args[8], &as_value_blend);
  napi_get_value_int32(env, args[9], &team);
  napi_get_value_double(env, args[10], &budget_ms);
  napi_get_value_int32(env, args[11], &seed);
  napi_get_value_int32(env, args[12], &root_k);
  napi_get_value_int32(env, args[13], &max_depth);
  napi_get_value_int32(env, args[14], &threads);
  threads = std::max(1, std::min(16, threads));
  root_k = std::max(3, std::min(16, root_k));
  max_depth = std::max(2, std::min(12, max_depth));

  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // Stage 1 (28% of budget): Fast NNUE-guided Double Oracle warmup to sharpen continuous root micro-tactics
  const double warmup_deadline = std::max(10.0, std::min(budget_ms * 0.28, 650.0));
  const int pop_size = std::max(root_k * 2 + 8, 28);
  const int max_opp_root = std::max(6, std::min(12, root_k));

  auto sim_score_fast = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    thor::State sim = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim, combined);
    return thor::evaluate_state_cpp(sim, team, w, nn);
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  auto eval_my_fast = [&](const thor::TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_fast(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.65 * mn + 0.35 * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  std::vector<thor::TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 46.0, 28.0, rng);
  }
  std::vector<ScoredPlan> pop(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_fast(init_plans[i])};
  }
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; elapsed_ms() < warmup_deadline; ++wave) {
    for (int gen = 0; gen < 2 && elapsed_ms() < warmup_deadline; ++gen) {
      const double sp = std::max(6.0, 44.0 * std::pow(0.84, (wave % 8) * 2 + gen));
      const double sa = std::max(4.0, 26.0 * std::pow(0.84, (wave % 8) * 2 + gen));
      const int elite = std::max(2, pop_size / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<thor::TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) child_fit[c] = eval_my_fast(children[c]);
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
    if (elapsed_ms() < warmup_deadline && static_cast<int>(opp_pool.size()) < max_opp_root) {
      const int check_n = std::min<int>(6, pop.size());
      const int counter_cands = 12;
      std::vector<thor::TeamPlan> cand_ops(counter_cands);
      for (int c = 0; c < counter_cands; ++c) {
        cand_ops[c] = thor::mutate_plan(base_st, enemy_team, opp_pool[c % opp_pool.size()], 42.0, 26.0, rng);
      }
      std::vector<double> cand_vals(counter_cands, 1e18);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < counter_cands; ++c) {
        double sm = 0.0;
        for (int k = 0; k < check_n; ++k) sm += sim_score_fast(pop[k].plan, cand_ops[c]);
        cand_vals[c] = sm / check_n;
      }
      int best_c = 0;
      for (int c = 1; c < counter_cands; ++c) if (cand_vals[c] < cand_vals[best_c]) best_c = c;
      opp_pool.push_back(cand_ops[best_c]);
    }
  }

  // Build diverse root action set: neural greedy seed + top evolved elites (deduplicated)
  std::vector<thor::TeamPlan> root_my;
  auto plan_dist = [](const thor::TeamPlan& a, const thor::TeamPlan& b) {
    double d = 0.0;
    for (int i = 0; i < 3; ++i) {
      d += std::hypot(a.m[i].x - b.m[i].x, a.m[i].y - b.m[i].y);
      if (a.m[i].arma != b.m[i].arma) d += 35.0;
    }
    return d;
  };
  if (!my_seeds.empty()) root_my.push_back(my_seeds[0]);
  for (const auto& sp : pop) {
    if (static_cast<int>(root_my.size()) >= root_k) break;
    bool dup = false;
    for (const auto& ex : root_my) {
      if (plan_dist(sp.plan, ex) < 18.0) { dup = true; break; }
    }
    if (!dup) root_my.push_back(sp.plan);
  }
  if (static_cast<int>(root_my.size()) < std::min<int>(root_k, pop.size())) {
    for (const auto& sp : pop) {
      if (static_cast<int>(root_my.size()) >= root_k) break;
      root_my.push_back(sp.plan);
    }
  }
  std::vector<thor::TeamPlan> root_opp;
  for (const auto& op : opp_pool) {
    if (static_cast<int>(root_opp.size()) >= max_opp_root) break;
    bool dup = false;
    for (const auto& ex : root_opp) {
      if (plan_dist(op, ex) < 18.0) { dup = true; break; }
    }
    if (!dup) root_opp.push_back(op);
  }
  if (root_opp.empty() && !opp_pool.empty()) root_opp.push_back(opp_pool[0]);

  // Stage 2 (80%+ of budget): Growing-tree Simultaneous-Move MCTS with RM+ & Progressive Widening
  const double mcts_budget = std::max(10.0, budget_ms - elapsed_ms());
  thor::SmMctsConfig cfg;
  cfg.budget_ms = mcts_budget;
  cfg.as_value_blend = as_value_blend;
  cfg.max_depth = max_depth;
  cfg.threads = threads;
  cfg.seed = static_cast<uint32_t>(seed);

  auto res = thor::run_sm_mcts_rm_plus(
      base_st, team, root_my, root_opp, as_net, cfg,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); });

  const int out_k = static_cast<int>(res.plans.size());
  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, out_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, out_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value strat_ab, strat_ta;
  void* strat_data = nullptr;
  napi_create_arraybuffer(env, out_k * sizeof(double), &strat_data, &strat_ab);
  napi_create_typedarray(env, napi_float64_array, out_k, strat_ab, 0, &strat_ta);
  double* strat_out = static_cast<double*>(strat_data);

  napi_value q_ab, q_ta;
  void* q_data = nullptr;
  napi_create_arraybuffer(env, out_k * sizeof(double), &q_data, &q_ab);
  napi_create_typedarray(env, napi_float64_array, out_k, q_ab, 0, &q_ta);
  double* q_out = static_cast<double*>(q_data);

  napi_value vis_ab, vis_ta;
  void* vis_data = nullptr;
  napi_create_arraybuffer(env, out_k * sizeof(int32_t), &vis_data, &vis_ab);
  napi_create_typedarray(env, napi_int32_array, out_k, vis_ab, 0, &vis_ta);
  int32_t* vis_out = static_cast<int32_t*>(vis_data);

  for (int i = 0; i < out_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
    strat_out[i] = res.strategy[i];
    q_out[i] = res.q_values[i];
    vis_out[i] = res.visits[i];
  }

  napi_value v_k, v_sims, v_nodes, v_depth, v_as_evals;
  napi_create_int32(env, out_k, &v_k);
  napi_create_int32(env, res.total_sims, &v_sims);
  napi_create_int32(env, res.total_nodes, &v_nodes);
  napi_create_int32(env, res.max_depth_reached, &v_depth);
  napi_create_int32(env, res.as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "strategy", strat_ta);
  napi_set_named_property(env, out_obj, "qValues", q_ta);
  napi_set_named_property(env, out_obj, "visits", vis_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "totalSims", v_sims);
  napi_set_named_property(env, out_obj, "totalNodes", v_nodes);
  napi_set_named_property(env, out_obj, "maxDepth", v_depth);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

// testRmPlusMatrix(matrixF64, rows, cols, iters, seed) -> Float64Array(rows) average strategy
static napi_value napi_test_rm_plus_matrix(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  double* mat_ptr = nullptr; size_t mat_len = 0;
  int32_t rows = 0, cols = 0, iters = 20000, seed = 42;
  if (argc < 5 || !get_f64_ptr(env, args[0], &mat_ptr, &mat_len)) {
    napi_throw_type_error(env, nullptr, "Invalid args in testRmPlusMatrix");
    return nullptr;
  }
  napi_get_value_int32(env, args[1], &rows);
  napi_get_value_int32(env, args[2], &cols);
  napi_get_value_int32(env, args[3], &iters);
  napi_get_value_int32(env, args[4], &seed);

  std::vector<double> reg_r(rows, 0.0), strat_r(rows, 0.0), sig_r, prob_r;
  std::vector<double> reg_c(cols, 0.0), strat_c(cols, 0.0), sig_c, prob_c;
  thor::Rng rng(static_cast<uint32_t>(seed));

  auto sample_p = [&](const std::vector<double>& p) {
    double u = rng.next(), acc = 0.0;
    for (int i = 0; i < static_cast<int>(p.size()); ++i) {
      acc += p[i];
      if (u <= acc) return i;
    }
    return static_cast<int>(p.size()) - 1;
  };

  for (int t = 1; t <= iters; ++t) {
    const double gamma = std::max(0.04, 0.25 / std::sqrt(1.0 + 0.005 * t));
    thor::rm_plus_compute_strategy(reg_r, gamma, sig_r, prob_r);
    thor::rm_plus_compute_strategy(reg_c, gamma, sig_c, prob_c);
    const int i = sample_p(prob_r);
    const int j = sample_p(prob_c);
    const double v = mat_ptr[i * cols + j]; // assumed in [-1, 1]
    const double r_r = std::max(0.0, std::min(1.0, 0.5 * (v + 1.0)));
    const double r_c = 1.0 - r_r;
    thor::rm_plus_bandit_update(reg_r, strat_r, sig_r, prob_r, i, r_r, static_cast<double>(t));
    thor::rm_plus_bandit_update(reg_c, strat_c, sig_c, prob_c, j, r_c, static_cast<double>(t));
  }

  double sum = 0.0;
  for (double x : strat_r) sum += x;
  napi_value ab, ta;
  void* data = nullptr;
  napi_create_arraybuffer(env, rows * sizeof(double), &data, &ab);
  napi_create_typedarray(env, napi_float64_array, rows, ab, 0, &ta);
  double* out = static_cast<double*>(data);
  for (int i = 0; i < rows; ++i) out[i] = (sum > 1e-12) ? (strat_r[i] / sum) : (1.0 / rows);
  return ta;
}

// runSuperHybridAlphaStar(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                         asWeightsF32, asWeights2F32, ensBlend, asValueBlend, h2Weight, team, budgetMs, seed,
//                         popSize, topK, threads, flags)
static napi_value napi_run_super_hybrid_alphastar(napi_env env, napi_callback_info info) {
  size_t argc = 19;
  napi_value args[19];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;
  float* as2_ptr = nullptr; size_t as2_len = 0;

  if (argc < 19 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &as_ptr, &as_len) ||
      as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSuperHybridAlphaStar");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0, ens_blend = 0.0, as_value_blend = 0.35, h2_weight = 0.32, budget_ms = 500.0;
  int32_t team = 1, seed = 1, pop_size = 28, top_k = 8, threads = 1, flags = 0;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  thor::AlphaStarNetCPP as_net2{};
  if (get_f32_ptr(env, args[8], &as2_ptr, &as2_len) && as2_len >= thor::AlphaStarNetCPP::EXPECTED_LEN) {
    as_net2 = thor::AlphaStarNetCPP::from_weights(as2_ptr, as2_len);
  }
  napi_get_value_double(env, args[9], &ens_blend);
  napi_get_value_double(env, args[10], &as_value_blend);
  napi_get_value_double(env, args[11], &h2_weight);
  napi_get_value_int32(env, args[12], &team);
  napi_get_value_double(env, args[13], &budget_ms);
  napi_get_value_int32(env, args[14], &seed);
  napi_get_value_int32(env, args[15], &pop_size);
  napi_get_value_int32(env, args[16], &top_k);
  napi_get_value_int32(env, args[17], &threads);
  napi_get_value_int32(env, args[18], &flags);
  threads = std::max(1, std::min(16, threads));

  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  auto res = thor::run_super_hybrid_search(
      base_st, team, my_seeds, opp_pool, as_net, as_net2, ens_blend,
      as_value_blend, h2_weight, budget_ms, seed, pop_size, top_k, threads, flags,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); },
      [&](const thor::State& s, int tm, const thor::TeamPlan& p, double sp, double sa, thor::Rng& r) {
        return thor::mutate_plan(s, tm, p, sp, sa, r);
      },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Rng& r) {
        return thor::crossover_plan(p1, p2, r);
      });

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);
  for (int i = 0; i < res.top_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
  }

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * res.top_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * res.top_m, mat_ab, 0, &mat_ta);
  std::memcpy(mat_data, res.matrix.data(), sizeof(double) * res.top_k * res.top_m);

  napi_value v_k, v_m, v_evals, v_as_evals;
  napi_create_int32(env, res.top_k, &v_k);
  napi_create_int32(env, res.top_m, &v_m);
  napi_create_int32(env, res.evals, &v_evals);
  napi_create_int32(env, res.as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

// v6Forward(stateF64, v6WeightsF32, v6CfgI32, team)
static napi_value napi_v6_forward(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 6) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v6Forward");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);

  const thor::V6NetCPP net = thor::V6NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V6NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  thor::V6NetCPP::Output out{};
  net.forward_state(st, team, out, true);

  napi_value obj;
  napi_create_object(env, &obj);
  auto mk_f32 = [&](const float* src, size_t n) {
    napi_value ab, ta;
    void* dst = nullptr;
    napi_create_arraybuffer(env, n * sizeof(float), &dst, &ab);
    napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta);
    std::memcpy(dst, src, n * sizeof(float));
    return ta;
  };
  napi_set_named_property(env, obj, "move_logits", mk_f32(out.move_logits, 3 * thor::V6NetCPP::MOVE_BINS));
  napi_set_named_property(env, obj, "tgt_logits", mk_f32(out.tgt_logits, 9));
  napi_set_named_property(env, obj, "wep_logits", mk_f32(out.wep_logits, 6));
  napi_set_named_property(env, obj, "aim_logits", mk_f32(out.aim_logits, 27));
  napi_set_named_property(env, obj, "own_h", mk_f32(out.own_h, 3 * net.d_model));
  napi_set_named_property(env, obj, "pooled", mk_f32(out.pooled, net.d_model));
  napi_value val_v;
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "value", val_v);

  napi_value oa, ea;
  napi_create_array_with_length(env, 3, &oa);
  napi_create_array_with_length(env, 3, &ea);
  for (int k = 0; k < 3; ++k) {
    napi_value b1, b2;
    napi_get_boolean(env, out.own_alive[k], &b1);
    napi_get_boolean(env, out.enemy_alive[k], &b2);
    napi_set_element(env, oa, k, b1);
    napi_set_element(env, ea, k, b2);
  }
  napi_set_named_property(env, obj, "own_alive", oa);
  napi_set_named_property(env, obj, "enemy_alive", ea);
  return obj;
}

// v6SampleK(stateF64, v6WeightsF32, v6CfgI32, team, k, temp, seed)
static napi_value napi_v6_sample_k(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value args[7];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1, k_samples = 4, seed = 1;
  double temp = 1.0;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 6) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v6SampleK");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);
  napi_get_value_int32(env, args[4], &k_samples);
  napi_get_value_double(env, args[5], &temp);
  napi_get_value_int32(env, args[6], &seed);
  k_samples = std::max(1, std::min(32, k_samples));

  const thor::V6NetCPP net = thor::V6NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V6NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  thor::V6NetCPP::Output out{};
  net.forward_state(st, team, out, true);

  thor::Rng rng(static_cast<uint32_t>(seed));
  static constexpr double TEMP_LADDER[5] = {0.0, 0.70, 1.05, 1.40, 1.75};

  napi_value plans_ab, plans_ta, acts_ab, acts_ta, pool_ab, pool_ta;
  void *plans_data = nullptr, *acts_data = nullptr, *pool_data = nullptr;
  napi_create_arraybuffer(env, k_samples * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, k_samples * 21, plans_ab, 0, &plans_ta);
  napi_create_arraybuffer(env, k_samples * 12 * sizeof(int32_t), &acts_data, &acts_ab);
  napi_create_typedarray(env, napi_int32_array, k_samples * 12, acts_ab, 0, &acts_ta);
  napi_create_arraybuffer(env, net.d_model * sizeof(float), &pool_data, &pool_ab);
  napi_create_typedarray(env, napi_float32_array, net.d_model, pool_ab, 0, &pool_ta);
  std::memcpy(pool_data, out.pooled, net.d_model * sizeof(float));

  double* plans_out = static_cast<double*>(plans_data);
  int32_t* acts_out = static_cast<int32_t*>(acts_data);
  for (int i = 0; i < k_samples; ++i) {
    const double t_eff = (i == 0) ? 0.0 : (temp * TEMP_LADDER[std::min(i, 4)]);
    int acts[3][4];
    net.sample_action_ar(out, t_eff, (t_eff > 1e-4) ? &rng : nullptr, acts);
    for (int s = 0; s < 3; ++s) {
      for (int c = 0; c < 4; ++c) acts_out[i * 12 + s * 4 + c] = acts[s][c];
    }
    const thor::TeamPlan tp = thor::V6NetCPP::actions_to_plan(st, team, acts);
    thor::pack_team_plan(tp, plans_out + i * 21);
  }

  napi_value obj, val_v;
  napi_create_object(env, &obj);
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "plans", plans_ta);
  napi_set_named_property(env, obj, "actions", acts_ta);
  napi_set_named_property(env, obj, "pooled", pool_ta);
  napi_set_named_property(env, obj, "value", val_v);
  return obj;
}

// v6PredictQMatrix(v6WeightsF32, v6CfgI32, pooledF32, myActionsI32, K, oppActionsI32, M)
static napi_value napi_v6_predict_q_matrix(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value args[7];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  float* pool_ptr = nullptr; size_t pool_len = 0;
  int32_t* my_ptr = nullptr; size_t my_len = 0;
  int32_t* opp_ptr = nullptr; size_t opp_len = 0;
  int32_t K = 0, M = 0;
  if (!get_f32_ptr(env, args[0], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[1], &cfg_ptr, &cfg_len) || cfg_len < 6 ||
      !get_f32_ptr(env, args[2], &pool_ptr, &pool_len) ||
      !get_i32_ptr(env, args[3], &my_ptr, &my_len) ||
      !get_i32_ptr(env, args[5], &opp_ptr, &opp_len)) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v6PredictQMatrix");
    return nullptr;
  }
  napi_get_value_int32(env, args[4], &K);
  napi_get_value_int32(env, args[6], &M);

  const thor::V6NetCPP net = thor::V6NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!net.enabled || K <= 0 || M <= 0 || pool_len < static_cast<size_t>(net.d_model) ||
      my_len < static_cast<size_t>(K * 12) || opp_len < static_cast<size_t>(M * 12)) {
    napi_throw_error(env, nullptr, "Invalid dimensions in v6PredictQMatrix");
    return nullptr;
  }

  napi_value q_ab, q_ta;
  void* q_data = nullptr;
  napi_create_arraybuffer(env, K * M * sizeof(float), &q_data, &q_ab);
  napi_create_typedarray(env, napi_float32_array, K * M, q_ab, 0, &q_ta);
  net.predict_q_matrix(pool_ptr, my_ptr, K, opp_ptr, M, static_cast<float*>(q_data));
  return q_ta;
}

// runSuperHybridV6(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                  v6WeightsF32, v6CfgI32, as2WeightsF32, ensBlend, asValueBlend, h2Weight,
//                  team, budgetMs, seed, popSize, topK, threads, flags)
static napi_value napi_run_super_hybrid_v6(napi_env env, napi_callback_info info) {
  size_t argc = 20;
  napi_value args[20];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr = nullptr, *my_ptr = nullptr, *opp_ptr = nullptr, *w_ptr = nullptr;
  size_t st_len = 0, my_len = 0, opp_len = 0, w_len = 0;
  int32_t *nn_sizes_ptr = nullptr, *cfg_ptr = nullptr;
  size_t nn_sizes_len = 0, cfg_len = 0;
  float *nn_params_ptr = nullptr, *v6_ptr = nullptr, *as2_ptr = nullptr;
  size_t nn_params_len = 0, v6_len = 0, as2_len = 0;
  double nn_blend = 0.0, ens_blend = 0.0, as_value_blend = 0.45, h2_weight = 0.32, budget_ms = 500.0;
  int32_t team = 1, seed = 1, pop_size = 28, top_k = 8, threads = 1, flags = 0;

  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &v6_ptr, &v6_len) ||
      !get_i32_ptr(env, args[8], &cfg_ptr, &cfg_len) || cfg_len < 6) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSuperHybridV6");
    return nullptr;
  }

  napi_get_value_double(env, args[6], &nn_blend);
  thor::NnueNet nn{};
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2 && nn_params_len > 0) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  thor::AlphaStarNetCPP as_net2{};
  if (get_f32_ptr(env, args[9], &as2_ptr, &as2_len) && as2_len >= thor::AlphaStarNetCPP::EXPECTED_LEN) {
    as_net2 = thor::AlphaStarNetCPP::from_weights(as2_ptr, as2_len);
  }
  napi_get_value_double(env, args[10], &ens_blend);
  napi_get_value_double(env, args[11], &as_value_blend);
  napi_get_value_double(env, args[12], &h2_weight);
  napi_get_value_int32(env, args[13], &team);
  napi_get_value_double(env, args[14], &budget_ms);
  napi_get_value_int32(env, args[15], &seed);
  napi_get_value_int32(env, args[16], &pop_size);
  napi_get_value_int32(env, args[17], &top_k);
  napi_get_value_int32(env, args[18], &threads);
  napi_get_value_int32(env, args[19], &flags);
  threads = std::max(1, std::min(16, threads));

  const thor::V6NetCPP v6_net = thor::V6NetCPP::from_weights(
      v6_ptr, v6_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!v6_net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V6NetCPP weights or config in runSuperHybridV6");
    return nullptr;
  }

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  auto res = thor::run_super_hybrid_search(
      base_st, team, my_seeds, opp_pool, v6_net, as_net2, ens_blend,
      as_value_blend, h2_weight, budget_ms, seed, pop_size, top_k, threads, flags,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); },
      [&](const thor::State& s, int tm, const thor::TeamPlan& p, double sp, double sa, thor::Rng& r) {
        return thor::mutate_plan(s, tm, p, sp, sa, r);
      },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Rng& r) {
        return thor::crossover_plan(p1, p2, r);
      });

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);
  for (int i = 0; i < res.top_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
  }

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * res.top_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * res.top_m, mat_ab, 0, &mat_ta);
  std::memcpy(mat_data, res.matrix.data(), sizeof(double) * res.top_k * res.top_m);

  napi_value v_k, v_m, v_evals, v_as_evals;
  napi_create_int32(env, res.top_k, &v_k);
  napi_create_int32(env, res.top_m, &v_m);
  napi_create_int32(env, res.evals, &v_evals);
  napi_create_int32(env, res.as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

static napi_value napi_set_fast_rollout_policy(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    thor::g_fast_policy.clear();
  } else {
    napi_valuetype vt;
    napi_typeof(env, argv[0], &vt);
    if (vt == napi_null || vt == napi_undefined) {
      thor::g_fast_policy.clear();
    } else {
      napi_typedarray_type t;
      size_t len = 0, byte_off = 0;
      void* data = nullptr;
      napi_value ab;
      if (napi_get_typedarray_info(env, argv[0], &t, &len, &data, &ab, &byte_off) == napi_ok &&
          t == napi_float32_array && len == thor::FastRolloutPolicyCpp::TOTAL_PARAMS) {
        thor::g_fast_policy.load(static_cast<const float*>(data), len);
      } else {
        thor::g_fast_policy.clear();
      }
    }
  }
  napi_value res;
  napi_get_boolean(env, thor::g_fast_policy.enabled, &res);
  return res;
}

static napi_value napi_set_stage2_nnue(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value argv[3];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  thor::g_stage2_nnue = thor::NnueNet();
  thor::g_stage2_blend = 0.0;
  if (argc >= 3) {
    napi_valuetype vt0, vt1;
    napi_typeof(env, argv[0], &vt0);
    napi_typeof(env, argv[1], &vt1);
    if (vt0 != napi_null && vt0 != napi_undefined && vt1 != napi_null && vt1 != napi_undefined) {
      napi_typedarray_type t0, t1;
      size_t len0 = 0, len1 = 0, off0 = 0, off1 = 0;
      void* d0 = nullptr;
      void* d1 = nullptr;
      napi_value ab0, ab1;
      double blend = 0.0;
      napi_get_value_double(env, argv[2], &blend);
      if (napi_get_typedarray_info(env, argv[0], &t0, &len0, &d0, &ab0, &off0) == napi_ok &&
          napi_get_typedarray_info(env, argv[1], &t1, &len1, &d1, &ab1, &off1) == napi_ok &&
          t0 == napi_int32_array && t1 == napi_float32_array && len0 >= 2 && len0 <= 5 && len1 > 0 && blend > 0.0) {
        const int32_t* s_ptr = static_cast<const int32_t*>(d0);
        const float* p_ptr = static_cast<const float*>(d1);
        thor::g_stage2_nnue_buf.assign(p_ptr, p_ptr + len1);
        thor::g_stage2_nnue.n_layers = static_cast<int>(len0) - 1;
        for (size_t k = 0; k < len0; ++k) thor::g_stage2_nnue.sizes[k] = s_ptr[k];
        thor::g_stage2_nnue.params = thor::g_stage2_nnue_buf.data();
        thor::g_stage2_nnue.total_params = static_cast<int>(len1);
        thor::g_stage2_nnue.blend = 1.0;
        thor::g_stage2_nnue.enabled = true;
        thor::g_stage2_blend = std::clamp(blend, 0.0, 1.0);
      }
    }
  }
  napi_value res;
  napi_get_boolean(env, thor::g_stage2_nnue.enabled && thor::g_stage2_blend > 0.0, &res);
  return res;
}

static napi_value napi_v7_forward(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 5) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v7Forward");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);

  const int v_bins = (cfg_len >= 6 && cfg_ptr[5] > 0) ? cfg_ptr[5] : 1;
  const bool v8_g = (cfg_len >= 7 && cfg_ptr[6] != 0);
  const thor::V7NetCPP net = thor::V7NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], v_bins, v8_g);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V7NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  float obs[thor::V7NetCPP::OBS_FLAT];
  thor::V7NetCPP::encode_obs_v7(st, team, obs, net.v8_geom);
  thor::V7NetCPP::Output out{};
  net.forward_obs(obs, out, true);

  napi_value obj;
  napi_create_object(env, &obj);
  auto mk_f32 = [&](const float* src, size_t n) {
    napi_value ab, ta;
    void* dst = nullptr;
    napi_create_arraybuffer(env, n * sizeof(float), &dst, &ab);
    napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta);
    std::memcpy(dst, src, n * sizeof(float));
    return ta;
  };
  napi_set_named_property(env, obj, "obs", mk_f32(obs, thor::V7NetCPP::OBS_FLAT));
  napi_set_named_property(env, obj, "move_logits", mk_f32(out.move_logits, 3 * thor::V7NetCPP::MOVE_BINS));
  napi_set_named_property(env, obj, "tgt_logits", mk_f32(out.tgt_logits, 3 * thor::V7NetCPP::TGT_BINS));
  napi_set_named_property(env, obj, "lead_logits", mk_f32(out.lead_logits, 3 * thor::V7NetCPP::LEAD_BINS));
  napi_set_named_property(env, obj, "wep_logits", mk_f32(out.wep_logits, 3 * thor::V7NetCPP::WEP_BINS));
  napi_set_named_property(env, obj, "pooled", mk_f32(out.pooled, net.d_model));
  napi_value val_v;
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "value", val_v);

  napi_value oa, ea;
  napi_create_array_with_length(env, 3, &oa);
  napi_create_array_with_length(env, 3, &ea);
  for (int k = 0; k < 3; ++k) {
    napi_value b1, b2;
    napi_get_boolean(env, out.own_alive[k], &b1);
    napi_get_boolean(env, out.enemy_alive[k], &b2);
    napi_set_element(env, oa, k, b1);
    napi_set_element(env, ea, k, b2);
  }
  napi_set_named_property(env, obj, "own_alive", oa);
  napi_set_named_property(env, obj, "enemy_alive", ea);
  return obj;
}

// v7SampleK(stateF64, v7WeightsF32, v7CfgI32, team, k, temp, seed)
static napi_value napi_v7_sample_k(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value args[7];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1, k_samples = 4, seed = 1;
  double temp = 1.0;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 5) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v7SampleK");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);
  napi_get_value_int32(env, args[4], &k_samples);
  napi_get_value_double(env, args[5], &temp);
  napi_get_value_int32(env, args[6], &seed);
  k_samples = std::max(1, std::min(32, k_samples));

  const int v_bins = (cfg_len >= 6 && cfg_ptr[5] > 0) ? cfg_ptr[5] : 1;
  const bool v8_g = (cfg_len >= 7 && cfg_ptr[6] != 0);
  const thor::V7NetCPP net = thor::V7NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], v_bins, v8_g);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V7NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  thor::V7NetCPP::Output out{};
  net.forward_state(st, team, out, false);

  thor::Rng rng(static_cast<uint32_t>(seed));
  static constexpr double TEMP_LADDER[5] = {0.0, 0.70, 1.05, 1.40, 1.75};

  napi_value plans_ab, plans_ta, acts_ab, acts_ta;
  void *plans_data = nullptr, *acts_data = nullptr;
  napi_create_arraybuffer(env, k_samples * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, k_samples * 21, plans_ab, 0, &plans_ta);
  napi_create_arraybuffer(env, k_samples * 12 * sizeof(int32_t), &acts_data, &acts_ab);
  napi_create_typedarray(env, napi_int32_array, k_samples * 12, acts_ab, 0, &acts_ta);

  double* plans_out = static_cast<double*>(plans_data);
  int32_t* acts_out = static_cast<int32_t*>(acts_data);
  for (int i = 0; i < k_samples; ++i) {
    const double t_eff = (i == 0) ? 0.0 : (temp * TEMP_LADDER[std::min(i, 4)]);
    int acts[3][4];
    net.sample_action_ar(out, t_eff, (t_eff > 1e-4) ? &rng : nullptr, acts);
    for (int s = 0; s < 3; ++s) {
      for (int c = 0; c < 4; ++c) acts_out[i * 12 + s * 4 + c] = acts[s][c];
    }
    const thor::TeamPlan tp = thor::V7NetCPP::actions_to_plan(st, team, acts, net.v8_geom);
    thor::pack_team_plan(tp, plans_out + i * 21);
  }

  napi_value obj, val_v;
  napi_create_object(env, &obj);
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "plans", plans_ta);
  napi_set_named_property(env, obj, "actions", acts_ta);
  napi_set_named_property(env, obj, "value", val_v);
  return obj;
}

// runSuperHybridV7(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                  v7WeightsF32, v7CfgI32, as2WeightsF32, ensBlend, asValueBlend, h2Weight,
//                  team, budgetMs, seed, popSize, topK, threads, flags)
static napi_value napi_run_super_hybrid_v7(napi_env env, napi_callback_info info) {
  size_t argc = 20;
  napi_value args[20];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr = nullptr, *my_ptr = nullptr, *opp_ptr = nullptr, *w_ptr = nullptr;
  size_t st_len = 0, my_len = 0, opp_len = 0, w_len = 0;
  int32_t *nn_sizes_ptr = nullptr, *cfg_ptr = nullptr;
  size_t nn_sizes_len = 0, cfg_len = 0;
  float *nn_params_ptr = nullptr, *v7_ptr = nullptr, *as2_ptr = nullptr;
  size_t nn_params_len = 0, v7_len = 0, as2_len = 0;
  double nn_blend = 0.0, ens_blend = 0.0, as_value_blend = 0.45, h2_weight = 0.32, budget_ms = 500.0;
  int32_t team = 1, seed = 1, pop_size = 28, top_k = 8, threads = 1, flags = 0;

  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &v7_ptr, &v7_len) ||
      !get_i32_ptr(env, args[8], &cfg_ptr, &cfg_len) || cfg_len < 5) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSuperHybridV7");
    return nullptr;
  }

  napi_get_value_double(env, args[6], &nn_blend);
  thor::NnueNet nn{};
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2 && nn_params_len > 0) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  thor::AlphaStarNetCPP as_net2{};
  if (get_f32_ptr(env, args[9], &as2_ptr, &as2_len) && as2_len >= thor::AlphaStarNetCPP::EXPECTED_LEN) {
    as_net2 = thor::AlphaStarNetCPP::from_weights(as2_ptr, as2_len);
  }
  napi_get_value_double(env, args[10], &ens_blend);
  napi_get_value_double(env, args[11], &as_value_blend);
  napi_get_value_double(env, args[12], &h2_weight);
  napi_get_value_int32(env, args[13], &team);
  napi_get_value_double(env, args[14], &budget_ms);
  napi_get_value_int32(env, args[15], &seed);
  napi_get_value_int32(env, args[16], &pop_size);
  napi_get_value_int32(env, args[17], &top_k);
  napi_get_value_int32(env, args[18], &threads);
  napi_get_value_int32(env, args[19], &flags);
  threads = std::max(1, std::min(16, threads));

  const int v_bins = (cfg_len >= 6 && cfg_ptr[5] > 0) ? cfg_ptr[5] : 1;
  const bool v8_g = (cfg_len >= 7 && cfg_ptr[6] != 0);
  const thor::V7NetCPP v7_net = thor::V7NetCPP::from_weights(
      v7_ptr, v7_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], v_bins, v8_g);
  if (!v7_net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V7NetCPP weights or config in runSuperHybridV7");
    return nullptr;
  }

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  auto res = thor::run_super_hybrid_search(
      base_st, team, my_seeds, opp_pool, v7_net, as_net2, ens_blend,
      as_value_blend, h2_weight, budget_ms, seed, pop_size, top_k, threads, flags,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); },
      [&](const thor::State& s, int tm, const thor::TeamPlan& p, double sp, double sa, thor::Rng& r) {
        return thor::mutate_plan(s, tm, p, sp, sa, r);
      },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Rng& r) {
        return thor::crossover_plan(p1, p2, r);
      });

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);
  for (int i = 0; i < res.top_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
  }

  const size_t mat_len = static_cast<size_t>(res.top_k * res.top_m);
  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, mat_len * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, mat_len, mat_ab, 0, &mat_ta);
  std::memcpy(mat_data, res.matrix.data(), mat_len * sizeof(double));

  napi_value tk_v, tm_v, ev_v, asev_v;
  napi_create_int32(env, res.top_k, &tk_v);
  napi_create_int32(env, res.top_m, &tm_v);
  napi_create_int32(env, res.evals, &ev_v);
  napi_create_int32(env, res.as_evals, &asev_v);
  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", tk_v);
  napi_set_named_property(env, out_obj, "topM", tm_v);
  napi_set_named_property(env, out_obj, "evals", ev_v);
  napi_set_named_property(env, out_obj, "asEvals", asev_v);
  return out_obj;
}

static napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor props[] = {
    {"simulateTurn", nullptr, napi_simulate_turn, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runDoubleOracle", nullptr, napi_run_double_oracle, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runDoubleOracleH2", nullptr, napi_run_double_oracle_h2, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runDoubleOracleAlphaStar", nullptr, napi_run_double_oracle_alphastar, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSuperHybridAlphaStar", nullptr, napi_run_super_hybrid_alphastar, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSuperHybridV6", nullptr, napi_run_super_hybrid_v6, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSuperHybridV7", nullptr, napi_run_super_hybrid_v7, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSmMctsAlphaStar", nullptr, napi_run_sm_mcts_alphastar, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"testRmPlusMatrix", nullptr, napi_test_rm_plus_matrix, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"alphastarForward", nullptr, napi_alphastar_forward, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v6Forward", nullptr, napi_v6_forward, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v6SampleK", nullptr, napi_v6_sample_k, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v6PredictQMatrix", nullptr, napi_v6_predict_q_matrix, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v7Forward", nullptr, napi_v7_forward, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v7SampleK", nullptr, napi_v7_sample_k, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"evalMatrix", nullptr, napi_eval_matrix, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSmMcts", nullptr, napi_run_sm_mcts, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setFastRolloutPolicy", nullptr, napi_set_fast_rollout_policy, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setStage2Nnue", nullptr, napi_set_stage2_nnue, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(props) / sizeof(props[0]), props);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
