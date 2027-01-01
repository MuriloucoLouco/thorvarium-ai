#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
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


} // namespace thor
