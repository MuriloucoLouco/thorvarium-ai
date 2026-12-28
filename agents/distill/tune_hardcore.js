'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { clamp, mulberry32 } = require('../../engine/js/index.js');
const { create_hardcore_agent, DISTILLED_POLICY } = require('../baselines/hardcore_ai.js');
const { create_agent } = require('../registry.js');
const { run_match } = require('../../arena/match.js');

const HARDCORE_PATH = path.join(__dirname, '..', 'baselines', 'hardcore_ai.js');

const SPECS = {
  step_ratio: [0.65, 0.96],
  strafe_angle_rad: [0.6, 1.8],
  ideal_dist: [150, 290],
  lead_factor: [0.05, 0.30],
  shield_hp_threshold: [0.15, 0.45],
  cloak_hp_threshold: [0.20, 0.55],
  emp_trigger_radius: [75, 115],
  shield_prob: [0.15, 0.55],
  cloak_prob: [0.25, 0.70],
};
const KEYS = Object.keys(SPECS);

function gauss(rng) {
  return Math.sqrt(-2 * Math.log(Math.max(1e-9, rng()))) * Math.cos(2 * Math.PI * rng());
}

function mutate(base, sigma, rng) {
  const out = { ...base };
  for (const k of KEYS) {
    const [lo, hi] = SPECS[k];
    const v = clamp(base[k] + gauss(rng) * sigma * (hi - lo), lo, hi);
    out[k] = k === 'ideal_dist' || k === 'emp_trigger_radius' ? Math.round(v) : Number(v.toFixed(3));
  }
  return out;
}

function avg_pol(list) {
  const out = { ...list[0] };
  for (const k of KEYS) {
    const m = list.reduce((s, x) => s + x[k], 0) / list.length;
    out[k] = k === 'ideal_dist' || k === 'emp_trigger_radius' ? Math.round(m) : Number(m.toFixed(3));
  }
  return out;
}

async function tune_hardcore({ generations = 8, pop_size = 16, pairs = 4, seed = 314 } = {}) {
  const rng = mulberry32(seed);
  const opps = [create_agent('legacy-dificil'), create_agent('legacy-medio'), create_agent('evolved-nash')];

  let mean = {
    ...DISTILLED_POLICY,
    step_ratio: 0.88,
    strafe_angle_rad: 1.25,
    ideal_dist: 210,
    lead_factor: 0.16,
    shield_hp_threshold: 0.28,
    cloak_hp_threshold: 0.42,
    emp_trigger_radius: 95,
    shield_prob: 0.35,
    cloak_prob: 0.50,
  };
  let best = { pol: { ...mean }, fit: 0 };
  let sigma = 0.18;

  for (let gen = 1; gen <= generations; gen += 1) {
    const pop = [{ ...mean }];
    for (let i = 1; i < pop_size; i += 1) pop.push(mutate(mean, sigma, rng));

    const scored = [];
    for (const pol of pop) {
      const ag = create_hardcore_agent(pol);
      let pts = 0;
      let games = 0;
      for (let oi = 0; oi < opps.length; oi += 1) {
        const opp = opps[oi];
        const n_pairs = oi === 2 ? Math.max(2, Math.floor(pairs / 2)) : pairs;
        for (let p = 0; p < n_pairs; p += 1) {
          const s = 9000 + gen * 100 + oi * 20 + p;
          const m1 = await run_match(ag, opp, { seed: s, time_budget_ms: 25, max_rounds: 35 });
          const m2 = await run_match(opp, ag, { seed: s, time_budget_ms: 25, max_rounds: 35 });
          if (m1.winner === 'team1' || m1.winner === 'team1_win') pts += 1;
          else if (m1.winner === 'draw') pts += 0.5;
          if (m2.winner === 'team2' || m2.winner === 'team2_win') pts += 1;
          else if (m2.winner === 'draw') pts += 0.5;
          games += 2;
        }
      }
      scored.push({ pol, fit: pts / games });
    }
    scored.sort((a, b) => b.fit - a.fit);
    const elites = scored.slice(0, 4);
    mean = avg_pol(elites.map((e) => e.pol));
    if (scored[0].fit >= best.fit) best = { pol: { ...scored[0].pol }, fit: scored[0].fit };
    console.log(`[Hardcore-ES gen ${gen}/${generations}] best=${(scored[0].fit * 100).toFixed(1)}% top4=${((elites.reduce((s, e) => s + e.fit, 0) / 4) * 100).toFixed(1)}%`);
    sigma *= 0.85;
  }

  // Atualiza o objeto DISTILLED_POLICY diretamente no hardcore_ai.js legível
  const src = fs.readFileSync(HARDCORE_PATH, 'utf8');
  const updated = src.replace(
    /const DISTILLED_POLICY = Object\.freeze\(\{[\s\S]*?\}\);/,
    `const DISTILLED_POLICY = Object.freeze(${JSON.stringify(best.pol, null, 2)});`
  );
  fs.writeFileSync(HARDCORE_PATH, updated, 'utf8');
  console.log('Atualizado hardcore_ai.js com:', best.pol);
  return best;
}

if (require.main === module) {
  tune_hardcore().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

module.exports = { tune_hardcore };
