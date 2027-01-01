#pragma once
#include "types.hpp"

namespace thor {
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


inline void combine_moves(const TeamPlan& t1, const TeamPlan& t2, Move out[7]) {
  for (int i = 0; i <= 6; ++i) out[i].present = false;
  for (int k = 0; k < 3; ++k) {
    if (t1.m[k].present && t1.m[k].ship_id >= 1 && t1.m[k].ship_id <= 6) out[t1.m[k].ship_id] = t1.m[k];
    if (t2.m[k].present && t2.m[k].ship_id >= 1 && t2.m[k].ship_id <= 6) out[t2.m[k].ship_id] = t2.m[k];
  }
}


} // namespace thor
