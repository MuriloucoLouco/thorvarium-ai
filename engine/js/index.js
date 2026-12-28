'use strict';

const { BattleEngine } = require('./battle_engine.js');
const {
  ARENA,
  TEAM_SIZE,
  TOTAL_SHIPS,
  WEAPONS,
  OFFENSIVE_WEAPONS,
  SHIP_MODELS,
  SPAWN_POSITIONS,
  DAMAGE,
  generate_scenario,
  generate_black_hole_destinations,
  build_choices_xml,
  parse_choices_xml,
  build_moves_xml,
  parse_moves_xml,
} = require('./game_data.js');
const {
  segment_hits_asteroid,
  GRENADE_RADIUS,
  AUTODESTRUCT_RADIUS,
  EMP_RADIUS,
} = require('./battle_sim.js');

function mulberry32(seed) {
  let a = (Number(seed) >>> 0) || 1;
  return function next() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Clona um BattleEngine em memória sem re-parsear geometria, ideal para rollouts de MCTS/Nash/RHEA.
 */
function clone_engine(eng) {
  const copy = new BattleEngine({ geom: eng.geom, version: eng.version });
  copy.round = eng.round;
  copy.team1_choices = eng.team1_choices;
  copy.team2_choices = eng.team2_choices;
  copy.pending_moves = { 1: null, 2: null };
  copy.pending_black_hole_dests = eng.pending_black_hole_dests
    ? { ...eng.pending_black_hole_dests }
    : null;
  copy.scenario = eng.scenario;
  copy.mines = eng.mines.length > 0 ? eng.mines.map((m) => ({ ...m })) : [];
  copy.initialized = eng.initialized;
  copy.outcome = eng.outcome;
  copy.final_round = eng.final_round;
  for (const [id, ship] of eng.ships.entries()) {
    copy.ships.set(id, { ...ship });
  }
  return copy;
}

/**
 * Serializa o estado do BattleEngine sob a perspectiva de um time (para TPI e agentes externos).
 * Naves inimigas com cloaked=true têm posição ocultada (usando última posição conhecida prev_x/prev_y).
 */
function serialize_state(eng, perspective_team) {
  const ships = [];
  for (const s of eng.ships.values()) {
    const is_enemy = s.team !== perspective_team;
    const hidden = is_enemy && s.cloaked;
    ships.push({
      id: s.id,
      team: s.team,
      model: s.model,
      speed: s.speed,
      hp: s.hp,
      max_hp: s.max_hp,
      arma1: s.arma1,
      arma2: s.arma2,
      x: hidden ? s.prev_x : s.x,
      y: hidden ? s.prev_y : s.y,
      prev_x: s.prev_x,
      prev_y: s.prev_y,
      rotation: s.rotation,
      alive: s.alive,
      can_cloak: s.can_cloak,
      cloaked: s.cloaked,
      shield: s.shield,
      disabled: s.disabled,
    });
  }
  return {
    round: eng.round,
    team: perspective_team,
    outcome: eng.outcome,
    scenario: eng.scenario,
    ships,
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function flash_rotation_deg(dx, dy) {
  return (-180 * Math.atan2(dx, dy)) / Math.PI;
}

/**
 * Garante que todas as jogadas retornadas por um agente (in-process ou TPI externo)
 * respeitem os limites físicos do protocolo (arena, raio de velocidade e armas equipadas).
 */
function sanitize_moves(eng, team, raw_moves) {
  const alive_ships = eng.get_team_ships(team, true);
  const by_id = new Map();
  if (Array.isArray(raw_moves)) {
    for (const m of raw_moves) {
      if (m && Number.isInteger(m.ship_id)) {
        by_id.set(m.ship_id, m);
      }
    }
  }

  return alive_ships.map((ship) => {
    const m = by_id.get(ship.id);
    if (!m || ship.disabled) {
      return {
        ship_id: ship.id,
        x: Math.round(ship.x),
        y: Math.round(ship.y),
        rotation: Math.round(ship.rotation),
        arma: WEAPONS.NONE,
        tx: Math.round(ship.x),
        ty: Math.round(ship.y),
      };
    }

    let x = Number.isFinite(m.x) ? m.x : ship.x;
    let y = Number.isFinite(m.y) ? m.y : ship.y;
    const dx = x - ship.x;
    const dy = y - ship.y;
    const d = Math.hypot(dx, dy);
    if (d > ship.speed && d > 0) {
      const ratio = ship.speed / d;
      x = ship.x + dx * ratio;
      y = ship.y + dy * ratio;
    }
    x = clamp(Math.round(x), ARENA.min_x, ARENA.max_x);
    y = clamp(Math.round(y), ARENA.min_y, ARENA.max_y);

    let arma = Number.isInteger(m.arma) ? m.arma : WEAPONS.NONE;
    if (arma !== WEAPONS.NONE && arma !== ship.arma1 && arma !== ship.arma2) {
      arma = WEAPONS.NONE;
    }
    if (arma === WEAPONS.CLOAK && !ship.can_cloak) {
      arma = WEAPONS.NONE;
    }

    const tx = Number.isFinite(m.tx) ? clamp(Math.round(m.tx), ARENA.min_x, ARENA.max_x) : x;
    const ty = Number.isFinite(m.ty) ? clamp(Math.round(m.ty), ARENA.min_y, ARENA.max_y) : y;
    const rotation = Number.isFinite(m.rotation)
      ? Math.round(m.rotation)
      : Math.round(flash_rotation_deg(tx - x, ty - y));

    return {
      ship_id: ship.id,
      x,
      y,
      rotation,
      arma,
      tx,
      ty,
    };
  });
}

module.exports = {
  BattleEngine,
  ARENA,
  TEAM_SIZE,
  TOTAL_SHIPS,
  WEAPONS,
  OFFENSIVE_WEAPONS,
  SHIP_MODELS,
  SPAWN_POSITIONS,
  DAMAGE,
  GRENADE_RADIUS,
  AUTODESTRUCT_RADIUS,
  EMP_RADIUS,
  segment_hits_asteroid,
  generate_scenario,
  generate_black_hole_destinations,
  build_choices_xml,
  parse_choices_xml,
  build_moves_xml,
  parse_moves_xml,
  mulberry32,
  clone_engine,
  serialize_state,
  sanitize_moves,
  clamp,
  flash_rotation_deg,
};
