'use strict';

/**
 * Modo HARDCORE (Destilado Simbolicamente de `nnue-v3-h2` sobre 1776 decisões de nave).
 * 100% JS puro e legível, zero dependências pesadas, < 1 ms/turno, projetado para containers limitados (Northflank).
 */

const {
  ARENA,
  WEAPONS,
  generate_scenario,
  segment_hits_asteroid,
  GRENADE_RADIUS,
  clamp,
  flash_rotation_deg,
  mulberry32,
} = require('../../engine/js/index.js');

// Parâmetros extraídos automaticamente do campeão C++ via destilação de política
const DISTILLED_POLICY = Object.freeze({
  "teacher": "nnue-v3-h2",
  "ship_turns_observed": 1776,
  "step_ratio": 0.816,
  "strafe_angle_rad": 1.539,
  "ideal_dist": 290,
  "lead_factor": 0.195,
  "shield_hp_threshold": 0.274,
  "cloak_hp_threshold": 0.385,
  "emp_trigger_radius": 91,
  "shield_prob": 0.25,
  "cloak_prob": 0.352
});

const HARDCORE_LOADOUTS = Object.freeze([
  [
    {
      "model": 5,
      "arma1": 1,
      "arma2": 8
    },
    {
      "model": 3,
      "arma1": 1,
      "arma2": 7
    },
    {
      "model": 3,
      "arma1": 1,
      "arma2": 2
    }
  ],
  [
    {
      "model": 5,
      "arma1": 1,
      "arma2": 8
    },
    {
      "model": 3,
      "arma1": 1,
      "arma2": 4
    },
    {
      "model": 3,
      "arma1": 1,
      "arma2": 2
    }
  ],
  [
    {
      "model": 2,
      "arma1": 4,
      "arma2": 2
    },
    {
      "model": 5,
      "arma1": 1,
      "arma2": 7
    },
    {
      "model": 3,
      "arma1": 1,
      "arma2": 2
    }
  ]
]);

function dist(ax, ay, bx, by) {
  return Math.hypot(bx - ax, by - ay);
}

function select_focus_target(allies, enemies) {
  if (enemies.length === 0) return null;
  let best = enemies[0];
  let best_score = Infinity;
  for (const e of enemies) {
    const avg_d = allies.reduce((s, a) => s + dist(a.x, a.y, e.x, e.y), 0) / Math.max(1, allies.length);
    // Prioriza abater alvos feridos/desabilitados rapidamente (focus-fire)
    const score = e.hp * 1.1 + avg_d * 0.35 - (e.disabled ? 220 : 0) - (e.hp <= e.max_hp * 0.35 ? 180 : 0);
    if (score < best_score) {
      best_score = score;
      best = e;
    }
  }
  return best;
}

function score_destination(ship, cx, cy, target, enemies, scenario, planned_allies, P = DISTILLED_POLICY) {
  let cost = 0;
  // Evita bordas extremas (encurralamento)
  const margin = Math.min(cx - ARENA.min_x, ARENA.max_x - cx, cy - ARENA.min_y, ARENA.max_y - cy);
  if (margin < 35) cost += (35 - margin) * 4.0;

  // Evita agrupar aliados (anti-Granada / anti-EMP)
  for (const a of planned_allies) {
    const d = dist(cx, cy, a.x, a.y);
    if (d < 82) cost += (82 - d) * 3.2;
  }

  // Evita asteroides (ast0 não colide, k >= 1 colide) e buraco negro
  if (scenario && scenario.cenario === 1 && Array.isArray(scenario.asteroids)) {
    for (let k = 1; k < scenario.asteroids.length; k += 1) {
      const ast = scenario.asteroids[k];
      const d = dist(cx, cy, ast.x + 35, ast.y + 30);
      if (d < 72) cost += (72 - d) * 6.5;
    }
  }
  if (scenario && scenario.cenario === 2 && scenario.black_hole) {
    const d = dist(cx, cy, scenario.black_hole.x + 34, scenario.black_hole.y + 34);
    if (d < 80) cost += (80 - d) * 6.0;
  }

  // Evita colisão acidental com naves inimigas mais pesadas
  for (const e of enemies) {
    const d = dist(cx, cy, e.x, e.y);
    if (d < 52 && e.max_hp >= ship.hp) cost += 280;
  }

  if (target) {
    const d_tgt = dist(cx, cy, target.x, target.y);
    const has_emp = ship.arma1 === WEAPONS.EMP || ship.arma2 === WEAPONS.EMP;
    const desired = has_emp && !target.disabled && d_tgt <= ship.speed + 50 ? 48 : P.ideal_dist;
    cost += Math.abs(d_tgt - desired) * 0.55;

    // Bônus por movimento lateral (esquiva de torpedos/granadas)
    const ang_tgt = Math.atan2(target.y - ship.y, target.x - ship.x);
    const ang_mv = Math.atan2(cy - ship.y, cx - ship.x);
    let diff = Math.abs(ang_mv - ang_tgt);
    if (diff > Math.PI) diff = 2 * Math.PI - diff;
    cost += Math.abs(diff - P.strafe_angle_rad) * 38;

    // Penaliza terminar atrás de asteroide sem linha de tiro
    if (scenario && scenario.cenario === 1 && segment_hits_asteroid(cx, cy, target.x, target.y, scenario, 4)) {
      cost += 65;
    }
  }
  return cost;
}

function create_hardcore_agent(policy_override = null) {
  const P = policy_override ? { ...DISTILLED_POLICY, ...policy_override } : DISTILLED_POLICY;
  return {
    name: 'hardcore',
    paradigm: 'distilled-symbolic-js',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      const raca = r() < 0.5 ? 1 : 2;
      const cenario = equipe === 2 ? (r() < 0.7 ? 0 : 1) : 0;
      const scenario = generate_scenario(cenario, r);
      const template = HARDCORE_LOADOUTS[Math.floor(r() * HARDCORE_LOADOUTS.length)];
      return { equipe, raca, scenario, ships: template.map((s) => ({ ...s })) };
    },
    plan_turn(eng, team, { seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const allies = eng.get_team_ships(team, false);
      const alive_allies = allies.filter((s) => s.alive);
      const enemies = eng.get_enemy_ships(team, true);
      const focus = select_focus_target(alive_allies, enemies);
      const planned = [];
      const moves = [];

      for (const ship of allies) {
        if (!ship.alive || ship.disabled || enemies.length === 0) {
          moves.push({
            ship_id: ship.id,
            x: Math.round(ship.x),
            y: Math.round(ship.y),
            rotation: Math.round(ship.rotation),
            arma: WEAPONS.NONE,
            tx: Math.round(ship.x),
            ty: Math.round(ship.y),
          });
          continue;
        }

        const target = focus || enemies[0];
        const step = ship.speed * P.step_ratio;
        let best_x = ship.x;
        let best_y = ship.y;
        let best_cost = Infinity;

        // Varredura angular limpa (20 direções) usando função de custo destilada
        for (let k = 0; k < 20; k += 1) {
          const ang = (Math.PI * 2 * k) / 20 + (r() - 0.5) * 0.12;
          const cx = clamp(ship.x + Math.cos(ang) * step, ARENA.min_x + 18, ARENA.max_x - 18);
          const cy = clamp(ship.y + Math.sin(ang) * step, ARENA.min_y + 18, ARENA.max_y - 18);
          const c = score_destination(ship, cx, cy, target, enemies, eng.scenario, planned, P);
          if (c < best_cost) {
            best_cost = c;
            best_x = cx;
            best_y = cy;
          }
        }
        planned.push({ x: best_x, y: best_y });

        // Mira com lead destilado
        const vx = target.x - target.prev_x;
        const vy = target.y - target.prev_y;
        const tx = clamp(Math.round(target.x + vx * P.lead_factor), ARENA.min_x, ARENA.max_x);
        const ty = clamp(Math.round(target.y + vy * P.lead_factor), ARENA.min_y, ARENA.max_y);

        // Árvore de decisão simbólica para escolha de arma
        const avail = [ship.arma1, ship.arma2].filter((w) => w >= 1 && (w !== WEAPONS.CLOAK || ship.can_cloak));
        let arma = avail[0] || WEAPONS.NONE;
        const blocked = eng.scenario && eng.scenario.cenario === 1 && segment_hits_asteroid(ship.x, ship.y, tx, ty, eng.scenario, 4);

        if (avail.includes(WEAPONS.EMP) && enemies.some((e) => !e.disabled && dist(best_x, best_y, e.x, e.y) <= P.emp_trigger_radius)) {
          arma = WEAPONS.EMP;
        } else if (avail.includes(WEAPONS.SHIELD) && ship.hp <= ship.max_hp * P.shield_hp_threshold && enemies.length >= 2 && r() < (P.shield_prob ?? 0.35)) {
          arma = WEAPONS.SHIELD;
        } else if (avail.includes(WEAPONS.CLOAK) && ship.hp <= ship.max_hp * P.cloak_hp_threshold && r() < (P.cloak_prob ?? 0.45)) {
          arma = WEAPONS.CLOAK;
        } else if (avail.includes(WEAPONS.GRENADE) && (blocked || enemies.filter((e) => dist(e.x, e.y, tx, ty) <= GRENADE_RADIUS).length >= 2)) {
          arma = WEAPONS.GRENADE;
        } else if (!blocked && avail.includes(WEAPONS.TORPEDO)) {
          arma = WEAPONS.TORPEDO;
        } else if (avail.includes(WEAPONS.GRENADE)) {
          arma = WEAPONS.GRENADE;
        } else if (avail.includes(WEAPONS.LASER)) {
          arma = WEAPONS.LASER;
        } else if (avail.includes(WEAPONS.TRIPLE_TORPEDO)) {
          arma = WEAPONS.TRIPLE_TORPEDO;
        }

        moves.push({
          ship_id: ship.id,
          x: Math.round(best_x),
          y: Math.round(best_y),
          rotation: Math.round(flash_rotation_deg(tx - best_x, ty - best_y)),
          arma,
          tx,
          ty,
        });
      }

      return moves;
    },
  };
}

module.exports = { create_hardcore_agent, DISTILLED_POLICY };
