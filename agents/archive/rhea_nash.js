'use strict';

const {
  ARENA,
  WEAPONS,
  clone_engine,
  sanitize_moves,
  clamp,
  flash_rotation_deg,
  generate_scenario,
  mulberry32,
} = require('../../engine/js/index.js');
const {
  DEFAULT_WEIGHTS,
  choose_competitive_loadout,
  evaluate_state,
  generate_candidates,
  solve_nash_regret_matching,
  sample_distribution,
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
    if (rng() < 0.2) {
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

function pick_evolved_loadout(evolved_loadouts, equipe, rng) {
  if (!evolved_loadouts || !Array.isArray(evolved_loadouts.pool) || evolved_loadouts.pool.length === 0) {
    return choose_competitive_loadout({ equipe, rng });
  }
  const pool = evolved_loadouts.pool;
  const probs =
    Array.isArray(evolved_loadouts.nash_probs) && evolved_loadouts.nash_probs.length === pool.length
      ? evolved_loadouts.nash_probs
      : pool.map(() => 1 / pool.length);
  const idx = sample_distribution(probs, rng);
  const chosen = pool[idx] || pool[0];
  const raca = rng() < 0.5 ? 1 : 2;
  const cenario = equipe === 2 ? (chosen.cenario != null ? chosen.cenario : [0, 0, 1, 2][Math.floor(rng() * 4)]) : 0;
  const scenario = generate_scenario(cenario, rng);
  return {
    equipe,
    raca,
    scenario,
    ships: chosen.ships.map((s) => ({ ...s })),
  };
}

/**
 * Híbrido RHEA-Nash:
 * 1) Evolui planos contínuos diretamente no espaço (x, y, arma, tx, ty) dentro do orçamento;
 * 2) Monta matriz de payoff dos top-K planos evoluídos contra respostas plausíveis do oponente;
 * 3) Resolve o Equilíbrio de Nash misto via Regret Matching para evitar explorabilidade.
 * Aceita avaliador customizado (ex.: função heurística evoluída ou rede NNUE).
 */
function create_rhea_nash_agent({
  name = 'rhea-nash',
  paradigm = 'hybrid-rhea-nash',
  pop_size = 10,
  opp_samples = 4,
  nash_top_k = 5,
  regret_iters = 160,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  custom_evaluator = null,
} = {}) {
  const eval_fn = custom_evaluator || ((sim, team) => evaluate_state(sim, team, weights));

  return {
    name,
    paradigm,
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return pick_evolved_loadout(evolved_loadouts, equipe, r);
    },
    plan_turn(eng, team, { time_budget_ms = 250, seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      const enemy_team = team === 1 ? 2 : 1;
      const t0 = performance.now();
      const deadline = t0 + Math.max(12, time_budget_ms * 0.85);

      const K_opp = time_budget_ms <= 60 ? Math.min(opp_samples, 3) : opp_samples;
      const opp_plans = generate_candidates(eng, enemy_team, K_opp, r, DEFAULT_WEIGHTS);
      const seeds = generate_candidates(eng, team, Math.min(pop_size, 5), r, weights);

      const eval_plan = (plan) => {
        const scores = new Array(opp_plans.length);
        let min_v = Infinity;
        let sum_v = 0;
        for (let j = 0; j < opp_plans.length; j += 1) {
          const sim = clone_engine(eng);
          if (team === 1) sim.resolve_turn(plan, opp_plans[j]);
          else sim.resolve_turn(opp_plans[j], plan);
          const v = eval_fn(sim, team);
          scores[j] = v;
          if (v < min_v) min_v = v;
          sum_v += v;
        }
        return {
          plan,
          scores,
          fitness: 0.65 * min_v + 0.35 * (sum_v / opp_plans.length),
        };
      };

      let population = [];
      for (let i = 0; i < pop_size; i += 1) {
        if (i >= 2 && performance.now() > deadline) break;
        const plan =
          i < seeds.length
            ? seeds[i]
            : mutate_moves(eng, team, seeds[i % seeds.length], 52, 32, r);
        population.push(eval_plan(plan));
      }
      population.sort((a, b) => b.fitness - a.fitness);

      let gen = 0;
      while (performance.now() < deadline && gen < 10) {
        const sigma_pos = Math.max(12, 52 * Math.pow(0.8, gen));
        const sigma_aim = Math.max(8, 32 * Math.pow(0.8, gen));
        const elite_count = Math.max(2, Math.floor(population.length * 0.35));
        const next_pop = population.slice(0, elite_count);

        while (next_pop.length < pop_size) {
          if (performance.now() > deadline) break;
          const p1 = population[Math.floor(r() * elite_count)].plan;
          const p2 = population[Math.floor(r() * Math.min(population.length, elite_count + 3))].plan;
          const child = mutate_moves(eng, team, crossover_moves(p1, p2, r), sigma_pos, sigma_aim, r);
          next_pop.push(eval_plan(child));
        }

        population = next_pop.sort((a, b) => b.fitness - a.fitness);
        gen += 1;
      }

      const top = population.slice(0, Math.min(nash_top_k, population.length));
      if (top.length <= 1) return top[0].plan;

      const matrix = top.map((entry) => entry.scores);
      const { row_strategy } = solve_nash_regret_matching(matrix, regret_iters);
      const chosen_idx = sample_distribution(row_strategy, r);
      return top[chosen_idx].plan;
    },
  };
}

module.exports = {
  create_rhea_nash_agent,
  pick_evolved_loadout,
  mutate_moves,
  crossover_moves,
};
