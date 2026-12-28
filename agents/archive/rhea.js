'use strict';

const {
  ARENA,
  WEAPONS,
  clone_engine,
  sanitize_moves,
  clamp,
  flash_rotation_deg,
  mulberry32,
} = require('../../engine/js/index.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  evaluate_state,
  generate_candidates,
} = require('./tactical_eval.js');

function gauss(rng) {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function mutate_moves(eng, team, base_moves, sigma_pos, sigma_aim, rng) {
  const ships_by_id = new Map();
  for (const s of eng.get_team_ships(team, true)) ships_by_id.set(s.id, s);

  const mutated = base_moves.map((m) => {
    const s = ships_by_id.get(m.ship_id);
    if (!s || s.disabled) return { ...m };
    const x = clamp(Math.round(m.x + gauss(rng) * sigma_pos), ARENA.min_x, ARENA.max_x);
    const y = clamp(Math.round(m.y + gauss(rng) * sigma_pos), ARENA.min_y, ARENA.max_y);
    const tx = clamp(Math.round(m.tx + gauss(rng) * sigma_aim), ARENA.min_x, ARENA.max_x);
    const ty = clamp(Math.round(m.ty + gauss(rng) * sigma_aim), ARENA.min_y, ARENA.max_y);
    let arma = m.arma;
    if (rng() < 0.18) {
      const opts = [s.arma1, s.arma2].filter((w) => w && (w !== WEAPONS.CLOAK || s.can_cloak));
      if (opts.length > 0) arma = opts[Math.floor(rng() * opts.length)];
    }
    return {
      ship_id: m.ship_id,
      x,
      y,
      rotation: Math.round(flash_rotation_deg(tx - x, ty - y)),
      arma,
      tx,
      ty,
    };
  });
  return sanitize_moves(eng, team, mutated);
}

function crossover_moves(a, b, rng) {
  return a.map((m, idx) => (rng() < 0.5 || !b[idx] ? { ...m } : { ...b[idx] }));
}

/**
 * Família A3: Rolling Horizon Evolutionary Algorithm (RHEA).
 * Evolui planos contínuos diretamente em (x, y, arma, tx, ty) no tempo de cada turno,
 * otimizando pior caso / média contra um conjunto de respostas plausíveis do oponente.
 */
function create_rhea_agent({
  name = 'rhea',
  pop_size = 10,
  opp_samples = 3,
  weights = DEFAULT_WEIGHTS,
} = {}) {
  return {
    name,
    paradigm: 'search-rhea-continuous',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return choose_competitive_loadout({ equipe, rng: r });
    },
    plan_turn(eng, team, { time_budget_ms = 250, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const t0 = performance.now();
      const deadline = t0 + Math.max(15, time_budget_ms * 0.85);

      const opp_plans = generate_candidates(eng, enemy_team, opp_samples, r, DEFAULT_WEIGHTS);
      const seeds = generate_candidates(eng, team, Math.min(pop_size, 6), r, weights);

      const eval_plan = (plan) => {
        let min_v = Infinity;
        let sum_v = 0;
        for (let j = 0; j < opp_plans.length; j += 1) {
          const sim = clone_engine(eng);
          if (team === 1) sim.resolve_turn(plan, opp_plans[j]);
          else sim.resolve_turn(opp_plans[j], plan);
          const v = evaluate_state(sim, team, weights);
          if (v < min_v) min_v = v;
          sum_v += v;
        }
        // Critério maximin suavizado (65% pior caso + 35% média) -> robusto em jogos simultâneos
        return 0.65 * min_v + 0.35 * (sum_v / opp_plans.length);
      };

      let population = [];
      for (let i = 0; i < pop_size; i += 1) {
        if (i >= 2 && performance.now() > deadline) break;
        const plan =
          i < seeds.length
            ? seeds[i]
            : mutate_moves(eng, team, seeds[i % seeds.length], 55, 35, r);
        population.push({ plan, fitness: eval_plan(plan) });
      }
      population.sort((a, b) => b.fitness - a.fitness);

      let gen = 0;
      while (performance.now() < deadline && gen < 12) {
        const sigma_pos = Math.max(14, 55 * Math.pow(0.82, gen));
        const sigma_aim = Math.max(8, 35 * Math.pow(0.82, gen));
        const elite_count = Math.max(2, Math.floor(pop_size * 0.3));
        const next_pop = population.slice(0, elite_count);

        while (next_pop.length < pop_size) {
          if (performance.now() > deadline) break;
          const p1 = population[Math.floor(r() * elite_count)].plan;
          const p2 = population[Math.floor(r() * Math.min(population.length, elite_count + 3))].plan;
          const child = mutate_moves(eng, team, crossover_moves(p1, p2, r), sigma_pos, sigma_aim, r);
          next_pop.push({ plan: child, fitness: eval_plan(child) });
        }

        population = next_pop.sort((a, b) => b.fitness - a.fitness);
        gen += 1;
      }

      return population[0].plan;
    },
  };
}

module.exports = { create_rhea_agent };
