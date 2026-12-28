'use strict';

/**
 * Modo HARDCORE (Trilha Leve / Northflank):
 * 100% JS puro e legível, zero dependências externas, < 5 ms/turno no PC (~30 ms em 0.1 vCPU).
 * Combina frotas ágeis de alto DPS + 4 planos táticos legíveis avaliados contra 2 respostas
 * plausíveis do oponente via mini-simulação 1-ply (8 simulações/turno) + critério maximin.
 */

const {
  ARENA,
  WEAPONS,
  clone_engine,
  generate_scenario,
  segment_hits_asteroid,
  GRENADE_RADIUS,
  EMP_RADIUS,
  clamp,
  flash_rotation_deg,
  sanitize_moves,
  mulberry32,
} = require('../../engine/js/index.js');

// Frotas ágeis de alto DPS (sem naves lentas vulneráveis a foco de torpedo)
const HARDCORE_LOADOUTS = Object.freeze([
  [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
  ],
]);

// Parâmetros táticos legíveis (refinados a partir da liga evolutiva)
const HARDCORE_POLICY = Object.freeze({
  lead_factor: 0.16,
  step_ratio: 0.88,
  ideal_dist: 215,
  shield_hp_threshold: 0.28,
  cloak_hp_threshold: 0.40,
});

function dist(ax, ay, bx, by) {
  return Math.hypot(bx - ax, by - ay);
}

function pick_focus_target(allies, enemies) {
  if (enemies.length === 0) return null;
  let best = enemies[0];
  let best_score = Infinity;
  for (const e of enemies) {
    const avg_d = allies.reduce((s, a) => s + dist(a.x, a.y, e.x, e.y), 0) / Math.max(1, allies.length);
    const sc = e.hp * 1.15 + avg_d * 0.3 - (e.disabled ? 220 : 0) - (e.hp <= e.max_hp * 0.35 ? 160 : 0);
    if (sc < best_score) {
      best_score = sc;
      best = e;
    }
  }
  return best;
}

function build_tactical_plan(eng, team, style, rng) {
  const allies = eng.get_team_ships(team, false);
  const alive_allies = allies.filter((s) => s.alive);
  const enemies = eng.get_enemy_ships(team, true);
  const focus = pick_focus_target(alive_allies, enemies);
  const planned = [];
  const moves = [];

  for (let idx = 0; idx < allies.length; idx += 1) {
    const ship = allies[idx];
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

    const target =
      style === 'split' ? enemies[idx % enemies.length] : focus || enemies[0];
    const ex = target.cloaked ? target.prev_x : target.x;
    const ey = target.cloaked ? target.prev_y : target.y;
    const ang_tgt = Math.atan2(ey - ship.y, ex - ship.x);

    let move_ang = ang_tgt;
    let step = ship.speed * HARDCORE_POLICY.step_ratio;
    if (style === 'strafe_left') {
      move_ang = ang_tgt + 1.25;
    } else if (style === 'strafe_right') {
      move_ang = ang_tgt - 1.25;
    } else if (style === 'kite') {
      const d = dist(ship.x, ship.y, ex, ey);
      move_ang = d < HARDCORE_POLICY.ideal_dist ? ang_tgt + Math.PI * 0.78 : ang_tgt + (idx % 2 ? 0.9 : -0.9);
    } else if (style === 'rush_emp') {
      const has_emp = ship.arma1 === WEAPONS.EMP || ship.arma2 === WEAPONS.EMP;
      move_ang = has_emp ? ang_tgt : ang_tgt + (idx % 2 ? 1.1 : -1.1);
      if (has_emp) step = Math.min(ship.speed, Math.max(0, dist(ship.x, ship.y, ex, ey) - 30));
    }

    // Evita bordas, asteroides e agrupamento aliado
    let best_x = clamp(ship.x + Math.cos(move_ang) * step, ARENA.min_x + 22, ARENA.max_x - 22);
    let best_y = clamp(ship.y + Math.sin(move_ang) * step, ARENA.min_y + 22, ARENA.max_y - 22);
    for (let tries = 0; tries < 5; tries += 1) {
      const a = move_ang + (tries === 0 ? 0 : (tries % 2 ? 0.45 : -0.45) * Math.ceil(tries / 2));
      const cx = clamp(ship.x + Math.cos(a) * step, ARENA.min_x + 22, ARENA.max_x - 22);
      const cy = clamp(ship.y + Math.sin(a) * step, ARENA.min_y + 22, ARENA.max_y - 22);
      const too_close_ally = planned.some((p) => dist(cx, cy, p.x, p.y) < 70);
      const hits_ast =
        eng.scenario &&
        eng.scenario.cenario === 1 &&
        eng.scenario.asteroids.slice(1).some((ast) => dist(cx, cy, ast.x + 35, ast.y + 30) < 62);
      if (!too_close_ally && !hits_ast) {
        best_x = cx;
        best_y = cy;
        break;
      }
    }
    planned.push({ x: best_x, y: best_y });

    const vx = ex - (target.prev_x ?? ex);
    const vy = ey - (target.prev_y ?? ey);
    const lead = style === 'kite' ? 0.08 : HARDCORE_POLICY.lead_factor;
    const tx = clamp(Math.round(ex + vx * lead + (rng() - 0.5) * 4), ARENA.min_x, ARENA.max_x);
    const ty = clamp(Math.round(ey + vy * lead + (rng() - 0.5) * 4), ARENA.min_y, ARENA.max_y);

    const avail = [ship.arma1, ship.arma2].filter((w) => w >= 1 && (w !== WEAPONS.CLOAK || ship.can_cloak));
    let arma = avail[0] || WEAPONS.NONE;
    const blocked =
      eng.scenario && eng.scenario.cenario === 1 && segment_hits_asteroid(ship.x, ship.y, tx, ty, eng.scenario, 4);

    if (avail.includes(WEAPONS.EMP) && enemies.some((e) => !e.disabled && dist(best_x, best_y, e.x, e.y) <= EMP_RADIUS)) {
      arma = WEAPONS.EMP;
    } else if (avail.includes(WEAPONS.SHIELD) && ship.hp <= ship.max_hp * HARDCORE_POLICY.shield_hp_threshold && style === 'kite') {
      arma = WEAPONS.SHIELD;
    } else if (avail.includes(WEAPONS.CLOAK) && ship.hp <= ship.max_hp * HARDCORE_POLICY.cloak_hp_threshold && style === 'kite') {
      arma = WEAPONS.CLOAK;
    } else if (avail.includes(WEAPONS.GRENADE) && (blocked || enemies.filter((e) => dist(e.x, e.y, tx, ty) <= GRENADE_RADIUS).length >= 2)) {
      arma = WEAPONS.GRENADE;
    } else if (!blocked && avail.includes(WEAPONS.TORPEDO)) {
      arma = WEAPONS.TORPEDO;
    } else if (avail.includes(WEAPONS.GRENADE)) {
      arma = WEAPONS.GRENADE;
    } else if (avail.includes(WEAPONS.LASER)) {
      arma = WEAPONS.LASER;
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

  return sanitize_moves(eng, team, moves);
}

function quick_eval(sim, team) {
  if (sim.outcome === 'team1' || sim.outcome === 'team1_win') return team === 1 ? 10000 : -10000;
  if (sim.outcome === 'team2' || sim.outcome === 'team2_win') return team === 2 ? 10000 : -10000;
  if (sim.outcome === 'draw') return 0;

  let score = 0;
  for (const s of sim.ships.values()) {
    if (!s.alive) continue;
    if (s.team === team) {
      score += s.hp * 1.0 + 280 - (s.disabled ? 190 : 0);
    } else {
      score -= s.hp * 1.15 + 280;
      if (s.hp <= s.max_hp * 0.35) score += 140;
      if (s.disabled) score += 170;
    }
  }
  return score;
}

function create_hardcore_agent() {
  return {
    name: 'hardcore',
    paradigm: 'readable-js-mini-lookahead',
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
      const enemy_team = team === 1 ? 2 : 1;

      // 4 planos táticos legíveis x 2 respostas plausíveis do oponente = apenas 8 simulações (~2-4 ms)
      const my_plans = [
        build_tactical_plan(eng, team, 'strafe_left', r),
        build_tactical_plan(eng, team, 'strafe_right', r),
        build_tactical_plan(eng, team, 'kite', r),
        build_tactical_plan(eng, team, 'rush_emp', r),
      ];
      const opp_plans = [
        build_tactical_plan(eng, enemy_team, 'strafe_left', r),
        build_tactical_plan(eng, enemy_team, 'strafe_right', r),
      ];

      let best_plan = my_plans[0];
      let best_val = -Infinity;
      for (const mp of my_plans) {
        let mn = Infinity;
        let sm = 0;
        for (const op of opp_plans) {
          const sim = clone_engine(eng);
          if (team === 1) sim.resolve_turn(mp, op);
          else sim.resolve_turn(op, mp);
          const v = quick_eval(sim, team);
          if (v < mn) mn = v;
          sm += v;
        }
        // Critério maximin suavizado + micro-desempate aleatório
        const val = 0.65 * mn + 0.35 * (sm / opp_plans.length) + r() * 2;
        if (val > best_val) {
          best_val = val;
          best_plan = mp;
        }
      }
      return best_plan;
    },
  };
}

module.exports = { create_hardcore_agent, HARDCORE_POLICY, HARDCORE_LOADOUTS };
