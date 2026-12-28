'use strict';

const {
  ARENA,
  WEAPONS,
  generate_scenario,
  clamp,
  flash_rotation_deg,
  mulberry32,
} = require('../../engine/js/index.js');
const legacy_ai = require('./legacy_ai.js');

function create_random_agent() {
  return {
    name: 'random',
    paradigm: 'baseline-random',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      const raca = r() < 0.5 ? 1 : 2;
      const cenario = equipe === 2 ? [0, 1, 2][Math.floor(r() * 3)] : 0;
      const scenario = generate_scenario(cenario, r);
      const all_weapons = [1, 2, 3, 4, 5, 6, 7, 8];
      const ships = [0, 1, 2].map(() => {
        const a1 = all_weapons[Math.floor(r() * all_weapons.length)];
        let a2 = all_weapons[Math.floor(r() * all_weapons.length)];
        if (a2 === a1) a2 = a1 === 1 ? 2 : 1;
        return { model: 1 + Math.floor(r() * 5), arma1: a1, arma2: a2 };
      });
      return { equipe, raca, scenario, ships };
    },
    plan_turn(eng, team, { seed, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const my_ships = eng.get_team_ships(team, true);
      return my_ships.map((ship) => {
        if (ship.disabled) {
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
        const angle = r() * Math.PI * 2;
        const step = r() * ship.speed;
        const x = clamp(Math.round(ship.x + Math.cos(angle) * step), ARENA.min_x, ARENA.max_x);
        const y = clamp(Math.round(ship.y + Math.sin(angle) * step), ARENA.min_y, ARENA.max_y);
        const tx = clamp(Math.round(ARENA.min_x + r() * ARENA.width), ARENA.min_x, ARENA.max_x);
        const ty = clamp(Math.round(ARENA.min_y + r() * ARENA.height), ARENA.min_y, ARENA.max_y);
        const opts = [WEAPONS.NONE, ship.arma1, ship.arma2].filter(
          (w) => w !== WEAPONS.CLOAK || ship.can_cloak
        );
        const arma = opts[Math.floor(r() * opts.length)];
        return {
          ship_id: ship.id,
          x,
          y,
          rotation: Math.round(flash_rotation_deg(tx - x, ty - y)),
          arma,
          tx,
          ty,
        };
      });
    },
  };
}

function create_legacy_agent(difficulty) {
  return {
    name: `legacy-${difficulty}`,
    paradigm: 'baseline-heuristic',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return legacy_ai.choose_loadout(difficulty, equipe, r);
    },
    plan_turn(eng, team, { seed, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      return legacy_ai.plan_turn(eng, team, difficulty, r);
    },
  };
}

module.exports = {
  create_random_agent,
  create_legacy_agent,
};
