#pragma once
#include "types.hpp"

namespace thor {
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


} // namespace thor
