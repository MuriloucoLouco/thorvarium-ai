'use strict';

const {
  ARENA,
  WEAPONS,
  segment_hits_asteroid,
  clamp,
  flash_rotation_deg,
} = require('../../engine/js/index.js');

const ASTEROID_RADIUS_APPROX = 34;

function clamp_arena(x, y, margin = 22) {
  return {
    x: clamp(x, ARENA.min_x + margin, ARENA.max_x - margin),
    y: clamp(y, ARENA.min_y + margin, ARENA.max_y - margin),
  };
}

function move_within_speed(sx, sy, tx, ty, speed) {
  const dx = tx - sx;
  const dy = ty - sy;
  const d = Math.hypot(dx, dy);
  if (d <= speed || d < 1e-6) return clamp_arena(tx, ty);
  const k = speed / d;
  return clamp_arena(sx + dx * k, sy + dy * k);
}

function is_los_blocked(ax, ay, bx, by, asteroids) {
  if (!asteroids || asteroids.length === 0) return false;
  for (let i = 0; i < asteroids.length; i += 1) {
    const ast = asteroids[i];
    if (segment_hits_asteroid(ax, ay, bx, by, ast.x, ast.y, ASTEROID_RADIUS_APPROX)) {
      return true;
    }
  }
  return false;
}

function count_clear_enemies(x, y, enemies, asteroids) {
  let c = 0;
  for (let i = 0; i < enemies.length; i += 1) {
    if (!is_los_blocked(x, y, enemies[i].x, enemies[i].y, asteroids)) c += 1;
  }
  return c;
}

function pick_offensive_weapon(ship) {
  if (ship.arma1 === WEAPONS.TORPEDO || ship.arma2 === WEAPONS.TORPEDO) return WEAPONS.TORPEDO;
  if (ship.arma1 === WEAPONS.GRENADE || ship.arma2 === WEAPONS.GRENADE) return WEAPONS.GRENADE;
  return ship.arma1;
}

function lead_aim(ship_x, ship_y, enemy, wep) {
  const vx = enemy.prev_dx || (enemy.x - (enemy.prev_x ?? enemy.x)) || 0;
  const vy = enemy.prev_dy || (enemy.y - (enemy.prev_y ?? enemy.y)) || 0;
  const d = Math.hypot(enemy.x - ship_x, enemy.y - ship_y);
  // Torpedo is projectile with flight time; Grenade detonates near target; EMP/other immediate-ish
  const lead_k =
    wep === WEAPONS.TORPEDO
      ? clamp(0.45 + d / 750, 0.35, 0.95)
      : wep === WEAPONS.GRENADE
        ? clamp(0.35 + d / 900, 0.25, 0.75)
        : 0.35;
  return clamp_arena(enemy.x + vx * lead_k, enemy.y + vy * lead_k, 12);
}

/**
 * Gera até 4 sementes táticas cirúrgicas fora da grade neural 64x9.
 * NUNCA altera a função de avaliação — apenas injeta candidatos extras no Stage 1.
 */
function generate_surgical_tactical_seeds(eng, team) {
  const own = [];
  const enemies = [];
  for (const s of eng.ships.values()) {
    if (!s.alive) continue;
    if (s.team === team) own.push(s);
    else enemies.push(s);
  }
  if (own.length === 0 || enemies.length === 0) return [];

  const sc = eng.scenario || { cenario: 0, asteroids: [], black_hole: null };
  const asteroids = Array.isArray(sc.asteroids) ? sc.asteroids : [];
  const bh = sc.black_hole || null;
  const seeds = [];

  // Target priority: lowest HP (finish kill!), weighted by proximity to own centroid
  let ox = 0, oy = 0;
  for (const s of own) { ox += s.x; oy += s.y; }
  ox /= own.length; oy /= own.length;

  const ranked_enemies = enemies.slice().sort((a, b) => {
    const scoreA = a.hp + 0.35 * Math.hypot(a.x - ox, a.y - oy) + (a.shield ? 260 : 0) + (a.cloaked ? 400 : 0);
    const scoreB = b.hp + 0.35 * Math.hypot(b.x - ox, b.y - oy) + (b.shield ? 260 : 0) + (b.cloaked ? 400 : 0);
    return scoreA - scoreB;
  });
  const focus = ranked_enemies[0];

  // 1) Focus-Fire Guaranteed-Kill Seed (exact lead + lateral spread to avoid AoE)
  {
    const plan = own.map((s, idx) => {
      const ang_to = Math.atan2(focus.y - s.y, focus.x - s.x);
      const spread = (idx - (own.length - 1) * 0.5) * 0.55;
      const goal_dist = 200;
      const desired_x = focus.x - Math.cos(ang_to + spread) * goal_dist;
      const desired_y = focus.y - Math.sin(ang_to + spread) * goal_dist;
      let pos = move_within_speed(s.x, s.y, desired_x, desired_y, s.speed);
      if (bh) {
        const bdx = pos.x - bh.x;
        const bdy = pos.y - bh.y;
        const bd = Math.hypot(bdx, bdy);
        if (bd < 95 && bd > 1e-3) {
          pos = move_within_speed(s.x, s.y, bh.x + (bdx / bd) * 115, bh.y + (bdy / bd) * 115, s.speed);
        }
      }
      const wep = pick_offensive_weapon(s);
      const aim = lead_aim(pos.x, pos.y, focus, wep);
      return {
        ship_id: s.id,
        x: pos.x,
        y: pos.y,
        rotation: flash_rotation_deg(pos.x, pos.y, aim.x, aim.y),
        arma: wep,
        tx: aim.x,
        ty: aim.y,
      };
    });
    seeds.push(plan);
  }

  // 2) Asteroid Cover + Clean-LoS Peek Seed (specialist for Cen 1)
  if (asteroids.length > 0) {
    const plan = own.map((s) => {
      let best_pos = { x: s.x, y: s.y };
      let best_score = -1e9;
      for (let k = 0; k < 12; k += 1) {
        const ang = (k / 12) * Math.PI * 2;
        const r = k < 8 ? s.speed * 0.92 : s.speed * 0.52;
        const cand = clamp_arena(s.x + Math.cos(ang) * r, s.y + Math.sin(ang) * r);
        const focus_clear = !is_los_blocked(cand.x, cand.y, focus.x, focus.y, asteroids);
        const exposed = count_clear_enemies(cand.x, cand.y, enemies, asteroids);
        const d_focus = Math.hypot(cand.x - focus.x, cand.y - focus.y);
        const d_pen = Math.abs(d_focus - 220) * 0.35;
        // Prefer having LoS on focus while breaking LoS against the OTHER enemies
        const score = (focus_clear ? 220 : 0) - exposed * 85 - d_pen;
        if (score > best_score) {
          best_score = score;
          best_pos = cand;
        }
      }
      const wep = pick_offensive_weapon(s);
      const aim = lead_aim(best_pos.x, best_pos.y, focus, wep);
      return {
        ship_id: s.id,
        x: best_pos.x,
        y: best_pos.y,
        rotation: flash_rotation_deg(best_pos.x, best_pos.y, aim.x, aim.y),
        arma: wep,
        tx: aim.x,
        ty: aim.y,
      };
    });
    seeds.push(plan);
  }

  // 3) Defensive Shield / EMP Counter + Perpendicular Juke + Anti-EMP Spread Seed
  {
    const emp_enemies = enemies.filter((e) => e.arma1 === WEAPONS.EMP || e.arma2 === WEAPONS.EMP);
    const placed = [];
    const plan = own.map((s) => {
      let nearest = enemies[0];
      let min_d = Math.hypot(nearest.x - s.x, nearest.y - s.y);
      for (let i = 1; i < enemies.length; i += 1) {
        const d = Math.hypot(enemies[i].x - s.x, enemies[i].y - s.y);
        if (d < min_d) { min_d = d; nearest = enemies[i]; }
      }
      const emp_danger = emp_enemies.some((e) => Math.hypot(e.x - s.x, e.y - s.y) < 220);
      const ang_away = Math.atan2(s.y - nearest.y, s.x - nearest.x);
      let juke_ang = ang_away + ((s.id & 1) ? 1.15 : -1.15);
      let pos = clamp_arena(s.x + Math.cos(juke_ang) * s.speed * 0.9, s.y + Math.sin(juke_ang) * s.speed * 0.9);
      // If an enemy EMP is close, pick the juke direction that keeps > 110 px separation from already-placed allies
      if (emp_danger && placed.length > 0) {
        let best_pos = pos;
        let best_sep = -1;
        for (let k = 0; k < 8; k += 1) {
          const ang = ang_away + (k / 8) * Math.PI * 2;
          const cand = clamp_arena(s.x + Math.cos(ang) * s.speed * 0.95, s.y + Math.sin(ang) * s.speed * 0.95);
          let min_ally = 1e9;
          for (const p of placed) {
            const d = Math.hypot(cand.x - p.x, cand.y - p.y);
            if (d < min_ally) min_ally = d;
          }
          const score = Math.min(min_ally, 130) + (min_ally > 110 ? 40 : 0);
          if (score > best_sep) { best_sep = score; best_pos = cand; }
        }
        pos = best_pos;
      }
      placed.push(pos);
      let wep = pick_offensive_weapon(s);
      if ((s.arma1 === WEAPONS.SHIELD || s.arma2 === WEAPONS.SHIELD) && (s.hp < s.max_hp * 0.72 || min_d < 210)) {
        wep = WEAPONS.SHIELD;
      } else if ((s.arma1 === WEAPONS.EMP || s.arma2 === WEAPONS.EMP) && min_d < 175 && !nearest.disabled) {
        wep = WEAPONS.EMP;
      }
      const aim = lead_aim(pos.x, pos.y, nearest, wep);
      return {
        ship_id: s.id,
        x: pos.x,
        y: pos.y,
        rotation: flash_rotation_deg(pos.x, pos.y, aim.x, aim.y),
        arma: wep,
        tx: aim.x,
        ty: aim.y,
      };
    });
    seeds.push(plan);
  }

  // 4) Black Hole Safe-Orbit Seed (specialist for Cen 2)
  if (bh) {
    const plan = own.map((s) => {
      const ang_bh = Math.atan2(s.y - bh.y, s.x - bh.x);
      const d_bh = Math.hypot(s.x - bh.x, s.y - bh.y);
      const target_r = Math.max(135, Math.min(240, d_bh + 25));
      const orbit_ang = ang_bh + ((s.id & 1) ? 0.55 : -0.55);
      const pos = move_within_speed(
        s.x,
        s.y,
        bh.x + Math.cos(orbit_ang) * target_r,
        bh.y + Math.sin(orbit_ang) * target_r,
        s.speed
      );
      const wep = pick_offensive_weapon(s);
      const aim = lead_aim(pos.x, pos.y, focus, wep);
      return {
        ship_id: s.id,
        x: pos.x,
        y: pos.y,
        rotation: flash_rotation_deg(pos.x, pos.y, aim.x, aim.y),
        arma: wep,
        tx: aim.x,
        ty: aim.y,
      };
    });
    seeds.push(plan);
  }

  return seeds;
}

module.exports = {
  generate_surgical_tactical_seeds,
};
