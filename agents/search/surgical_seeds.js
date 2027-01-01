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

function pick_offensive_weapon(ship, dist = 240, target = null, cenario = 0) {
  const has = (w) => ship.arma1 === w || ship.arma2 === w;
  const tgt_fast = target && (target.speed || 240) >= 300;
  // Dados reais do estudo estatístico (315 partidas):
  // - Laser supera Torpedo em curta/média (<320px) e tem 86% de consistência em C1 (Asteroides)
  if (has(WEAPONS.LASER) && (cenario === 1 || dist < 300 || tgt_fast)) return WEAPONS.LASER;
  // - Triple Torpedo supera Torpedo normal em C2 (124.3 HP, 96%) e curta distância (100%)
  if (has(WEAPONS.TRIPLE_TORPEDO) && (cenario === 2 || dist < 190)) return WEAPONS.TRIPLE_TORPEDO;
  // - Granada é ruim em curta (<180px) e péssima contra alvo rápido (59 HP), mas boa em média/longa em C1
  if (has(WEAPONS.GRENADE) && cenario === 1 && dist >= 185 && !tgt_fast) return WEAPONS.GRENADE;
  if (has(WEAPONS.TORPEDO)) return WEAPONS.TORPEDO;
  if (has(WEAPONS.TRIPLE_TORPEDO)) return WEAPONS.TRIPLE_TORPEDO;
  if (has(WEAPONS.LASER)) return WEAPONS.LASER;
  if (has(WEAPONS.GRENADE)) return WEAPONS.GRENADE;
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
function generate_surgical_tactical_seeds(eng, team, { grandmaster = false, formations = false } = {}) {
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
      const d_focus = Math.hypot(pos.x - focus.x, pos.y - focus.y);
      const wep = pick_offensive_weapon(s, d_focus, focus, sc.cenario);
      const aim = lead_aim(pos.x, pos.y, focus, wep);
      return {
        ship_id: s.id,
        x: pos.x,
        y: pos.y,
        rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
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
      const d_focus = Math.hypot(best_pos.x - focus.x, best_pos.y - focus.y);
      const wep = pick_offensive_weapon(s, d_focus, focus, sc.cenario);
      const aim = lead_aim(best_pos.x, best_pos.y, focus, wep);
      return {
        ship_id: s.id,
        x: best_pos.x,
        y: best_pos.y,
        rotation: flash_rotation_deg(aim.x - best_pos.x, aim.y - best_pos.y),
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
        rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
        arma: wep,
        tx: aim.x,
        ty: aim.y,
      };
    });
    seeds.push(plan);
  }

  if (grandmaster) {
    const cx = ARENA.min_x + ARENA.width * 0.5;
    const cy = ARENA.min_y + ARENA.height * 0.5;
    const opp_has_gran = enemies.some((e) => e.arma1 === WEAPONS.GRENADE || e.arma2 === WEAPONS.GRENADE);

    // 5) Tiro em Leque / Garfo (Crossfire + Anti-Overkill):
    // 2 naves cobrem as 2 rotas de esquiva opostas do alvo prioritário; 3a nave evita overkill se focus <= 300 HP
    {
      const secondary = ranked_enemies[1] || focus;
      const plan = own.map((s, idx) => {
        const tgt = (idx === 2 && focus.hp <= 300 && secondary !== focus) ? secondary : focus;
        const ang_to = Math.atan2(tgt.y - s.y, tgt.x - s.x);
        // Só espalha forte se o oponente tem Granada; sem Granada mantém apoio mais fechado (estudo estatístico!)
        const spread_k = opp_has_gran ? 0.62 : 0.28;
        const goal_dist = 165; // distância curta-média onde Torpedo/Laser têm +40% mais dano esperado
        const desired_x = tgt.x - Math.cos(ang_to + (idx - 1) * spread_k) * goal_dist;
        const desired_y = tgt.y - Math.sin(ang_to + (idx - 1) * spread_k) * goal_dist;
        const pos = move_within_speed(s.x, s.y, desired_x, desired_y, s.speed);
        const wep = pick_offensive_weapon(s, Math.hypot(pos.x - tgt.x, pos.y - tgt.y), tgt, sc.cenario);
        const base_aim = lead_aim(pos.x, pos.y, tgt, wep);
        // Abre o leque perpendicular à linha de tiro: nave 0 esquerda (+58px), nave 1 direita (-58px), nave 2 centro
        const perp_x = -Math.sin(ang_to);
        const perp_y = Math.cos(ang_to);
        const fan = (tgt === focus && own.length >= 2) ? (idx === 0 ? 58 : idx === 1 ? -58 : 0) : 0;
        const aim = clamp_arena(base_aim.x + perp_x * fan, base_aim.y + perp_y * fan, 12);
        return {
          ship_id: s.id,
          x: pos.x,
          y: pos.y,
          rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
          arma: wep,
          tx: aim.x,
          ty: aim.y,
        };
      });
      seeds.push(plan);
    }

    // 6) Pinça & Tiro de Corte (Encurralamento para a Borda -> +24% de dano nos 2 turnos seguintes!)
    {
      // Escolhe inimigo mais próximo da borda para prensar contra a parede
      let corner_tgt = focus;
      let min_ed = 1e9;
      for (const e of enemies) {
        const ed = Math.min(e.x - ARENA.min_x, ARENA.max_x - e.x, e.y - ARENA.min_y, ARENA.max_y - e.y);
        if (ed < min_ed) { min_ed = ed; corner_tgt = e; }
      }
      const vx_c = cx - corner_tgt.x;
      const vy_c = cy - corner_tgt.y;
      const vc_len = Math.max(1, Math.hypot(vx_c, vy_c));
      const ux = vx_c / vc_len;
      const uy = vy_c / vc_len;
      const px = -uy;
      const py = ux;

      const plan = own.map((s, idx) => {
        // Posiciona formando um arco entre o alvo e o centro da arena (cortando a saída)
        const lat = (idx - (own.length - 1) * 0.5) * 95;
        const goal_x = corner_tgt.x + ux * 175 + px * lat;
        const goal_y = corner_tgt.y + uy * 175 + py * lat;
        const pos = move_within_speed(s.x, s.y, goal_x, goal_y, s.speed);
        const wep = pick_offensive_weapon(s, Math.hypot(pos.x - corner_tgt.x, pos.y - corner_tgt.y), corner_tgt, sc.cenario);
        // Tiro de corte: deslocado 55px na direção do centro (se fugir pro centro, toma tiro!)
        const aim = clamp_arena(corner_tgt.x + ux * 55 + px * (idx === 0 ? 25 : idx === 1 ? -25 : 0),
                                corner_tgt.y + uy * 55 + py * (idx === 0 ? 25 : idx === 1 ? -25 : 0), 12);
        return {
          ship_id: s.id,
          x: pos.x,
          y: pos.y,
          rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
          arma: wep,
          tx: aim.x,
          ty: aim.y,
        };
      });
      seeds.push(plan);
    }

    // 7) Cluster Shot (punir naves inimigas juntas) + Isca de Cloak/Shield em nave ferida
    {
      let cl_x = focus.x, cl_y = focus.y, best_pair_d = 1e9;
      for (let i = 0; i < enemies.length; i += 1) {
        for (let j = i + 1; j < enemies.length; j += 1) {
          const d = Math.hypot(enemies[i].x - enemies[j].x, enemies[i].y - enemies[j].y);
          if (d < best_pair_d) {
            best_pair_d = d;
            cl_x = 0.5 * (enemies[i].x + enemies[j].x);
            cl_y = 0.5 * (enemies[i].y + enemies[j].y);
          }
        }
      }
      const has_cluster = best_pair_d < 170;
      const plan = own.map((s) => {
        const is_low = s.hp <= 300;
        const can_bait_cloak = is_low && s.can_cloak && (s.arma1 === WEAPONS.CLOAK || s.arma2 === WEAPONS.CLOAK);
        const can_bait_shield = is_low && (s.arma1 === WEAPONS.SHIELD || s.arma2 === WEAPONS.SHIELD);
        const ang_c = Math.atan2(cy - s.y, cx - s.x);
        const pos = move_within_speed(s.x, s.y, s.x + Math.cos(ang_c) * s.speed * 0.65, s.y + Math.sin(ang_c) * s.speed * 0.65, s.speed);
        const d_cl = Math.hypot(pos.x - cl_x, pos.y - cl_y);
        let wep = pick_offensive_weapon(s, d_cl, focus, sc.cenario);
        if (can_bait_cloak) wep = WEAPONS.CLOAK;
        else if (can_bait_shield) wep = WEAPONS.SHIELD;
        else if (has_cluster && d_cl >= 175 && (s.arma1 === WEAPONS.GRENADE || s.arma2 === WEAPONS.GRENADE)) {
          wep = WEAPONS.GRENADE;
        }
        const aim = has_cluster
          ? clamp_arena(cl_x, cl_y, 12)
          : lead_aim(pos.x, pos.y, focus, wep);
        return {
          ship_id: s.id,
          x: pos.x,
          y: pos.y,
          rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
          arma: wep,
          tx: aim.x,
          ty: aim.y,
        };
      });
      seeds.push(plan);
    }
  }

  // Formações Coordenadas de Equipe (3-naves como 1 organismo):
  //   F1) Pincer Encirclement (150°–210° ao redor do alvo + controle de centro edge > 85px)
  //   F2) Crossfire Escape-Disk Net (3 miras ortogonais cobrindo centro + fuga esq/dir escaladas por speed*tof)
  //   F3) Hammer & Anvil (Granada fecha o centro/fuga + Torpedos cortam flancos laterais)
  if (formations && own.length >= 2) {
    const cx = ARENA.min_x + ARENA.width * 0.5;
    const cy = ARENA.min_y + ARENA.height * 0.5;
    const f_speed = focus.speed || 240;

    // F1: Pincer Encirclement (abre leque de ±105° ao redor do alvo mantendo distância da parede)
    {
      const base_ang = Math.atan2(oy - focus.y, ox - focus.x);
      const offsets = own.length === 3 ? [-1.85, 0.0, 1.85] : [-1.45, 1.45];
      const plan = own.map((s, idx) => {
        const ang = base_ang + offsets[idx];
        const desired_x = clamp(focus.x + Math.cos(ang) * 190, ARENA.min_x + 85, ARENA.max_x - 85);
        const desired_y = clamp(focus.y + Math.sin(ang) * 190, ARENA.min_y + 85, ARENA.max_y - 85);
        const pos = move_within_speed(s.x, s.y, desired_x, desired_y, s.speed);
        const d_f = Math.hypot(pos.x - focus.x, pos.y - focus.y);
        const wep = pick_offensive_weapon(s, d_f, focus, sc.cenario);
        // Aim slightly bracketed around focus based on flank side
        const tof = clamp(d_f / 420, 0.25, 0.80);
        const lead_r = f_speed * tof * 0.55;
        const aim_ang = base_ang + offsets[idx] * 0.6;
        const aim = clamp_arena(
          focus.x + (idx === 1 ? 0 : Math.cos(aim_ang + Math.PI * 0.5) * lead_r * (idx === 0 ? 1 : -1)),
          focus.y + (idx === 1 ? 0 : Math.sin(aim_ang + Math.PI * 0.5) * lead_r * (idx === 0 ? 1 : -1)),
          12
        );
        return {
          ship_id: s.id, x: pos.x, y: pos.y,
          rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
          arma: wep, tx: aim.x, ty: aim.y,
        };
      });
      seeds.push(plan);
    }

    // F2: Crossfire Escape-Disk Bracketing (3 miras cobrindo 100% do disco de fuga do alvo!)
    {
      const ax_ang = Math.atan2(focus.y - oy, focus.x - ox);
      const px = -Math.sin(ax_ang);
      const py = Math.cos(ax_ang);
      const ux = Math.cos(ax_ang);
      const uy = Math.sin(ax_ang);
      const plan = own.map((s, idx) => {
        // Move toward center-control while maintaining lateral separation
        const lat = (idx - (own.length - 1) * 0.5) * 140;
        const gx = clamp(0.6 * focus.x + 0.4 * cx - ux * 165 + px * lat, ARENA.min_x + 75, ARENA.max_x - 75);
        const gy = clamp(0.6 * focus.y + 0.4 * cy - uy * 165 + py * lat, ARENA.min_y + 75, ARENA.max_y - 75);
        const pos = move_within_speed(s.x, s.y, gx, gy, s.speed);
        const d_f = Math.hypot(pos.x - focus.x, pos.y - focus.y);
        const wep = pick_offensive_weapon(s, d_f, focus, sc.cenario);
        const tof = wep === WEAPONS.LASER ? 0.15 : clamp(d_f / 420, 0.30, 0.85);
        const disk_r = f_speed * tof * 0.62;
        // Ship 0: +perp escape; Ship 1: center/velocity lead; Ship 2: -perp escape
        let tx = focus.x + (focus.prev_dx || 0) * 0.35;
        let ty = focus.y + (focus.prev_dy || 0) * 0.35;
        if (idx === 0) { tx += px * disk_r; ty += py * disk_r; }
        else if (idx === 2) { tx -= px * disk_r; ty -= py * disk_r; }
        else if (own.length === 2 && idx === 1) { tx -= px * disk_r; ty -= py * disk_r; }
        const aim = clamp_arena(tx, ty, 12);
        return {
          ship_id: s.id, x: pos.x, y: pos.y,
          rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
          arma: wep, tx: aim.x, ty: aim.y,
        };
      });
      seeds.push(plan);
    }

    // F3: Hammer & Anvil (Granada/EMP fecha zona central + Torpedos/Laser cortam saídas laterais)
    {
      const ax_ang = Math.atan2(focus.y - oy, focus.x - ox);
      const px = -Math.sin(ax_ang);
      const py = Math.cos(ax_ang);
      const plan = own.map((s, idx) => {
        const has_emp = s.arma1 === WEAPONS.EMP || s.arma2 === WEAPONS.EMP;
        const has_gran = s.arma1 === WEAPONS.GRENADE || s.arma2 === WEAPONS.GRENADE;
        const spread_ang = ax_ang + (idx - (own.length - 1) * 0.5) * 0.9;
        const gx = clamp(focus.x - Math.cos(spread_ang) * 210, ARENA.min_x + 70, ARENA.max_x - 70);
        const gy = clamp(focus.y - Math.sin(spread_ang) * 210, ARENA.min_y + 70, ARENA.max_y - 70);
        const pos = move_within_speed(s.x, s.y, gx, gy, s.speed);
        const d_f = Math.hypot(pos.x - focus.x, pos.y - focus.y);
        let wep = pick_offensive_weapon(s, d_f, focus, sc.cenario);
        let aim;
        if (idx === 0 && has_emp) {
          wep = WEAPONS.EMP;
          aim = lead_aim(pos.x, pos.y, focus, wep);
        } else if (idx === 1 && has_gran && d_f >= 165) {
          wep = WEAPONS.GRENADE;
          aim = clamp_arena(focus.x, focus.y, 12);
        } else {
          const sign = idx % 2 === 0 ? 1 : -1;
          const lead_r = f_speed * clamp(d_f / 450, 0.25, 0.70) * 0.55;
          aim = clamp_arena(focus.x + px * lead_r * sign, focus.y + py * lead_r * sign, 12);
        }
        return {
          ship_id: s.id, x: pos.x, y: pos.y,
          rotation: flash_rotation_deg(aim.x - pos.x, aim.y - pos.y),
          arma: wep, tx: aim.x, ty: aim.y,
        };
      });
      seeds.push(plan);
    }
  }

  return seeds;
}

module.exports = {
  generate_surgical_tactical_seeds,
};
