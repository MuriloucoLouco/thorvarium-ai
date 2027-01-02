'use strict';

/**
 * SIB — Strategic Intelligence Benchmark (8 randomized tactical/strategic families).
 * Plays both sides of each seeded position against a fixed reference agent (default: thornet-v7-h2 @ 50ms)
 * and reports per-family winrate and paired delta vs the reference.
 *
 * Usage:
 *   node scripts/sib.js --agent thornet-v9-h2 --ref thornet-v7-h2 --seeds 10 --budget 50 --workers 2
 */

const os = require('node:os');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, generate_scenario, generate_black_hole_destinations, mulberry32 } = require('../engine/js/index.js');
const { create_agent } = require('../agents/registry.js');

const T = WEAPONS.TORPEDO;
const G = WEAPONS.GRENADE;
const S = WEAPONS.SHIELD;
const E = WEAPONS.EMP;
const X1 = 661;
const sh = (m, a, b, x, y, hp, o = {}) => ({ m, a, b, x, y, hp, ...o });

const FAMILIES = {
  cerco: (u) => {
    const y = 150 + u() * 260;
    return {
      c: 0,
      hero: [sh(3, T, G, 420, y - 130, 600), sh(4, T, G, 390, y, 700), sh(4, T, S, 420, y + 130, 700)],
      foe: [sh(4, T, G, X1 - 10, y - 45, 650), sh(4, T, G, X1 - 10, y + 45, 650), null],
    };
  },
  fuga_do_canto: (u) => {
    const q = u() * 40;
    return {
      c: 0,
      hero: [sh(3, T, G, 60 + q, 60, 650), sh(4, T, S, 60, 130 + q, 750), null],
      foe: [sh(4, T, G, 260 + q, 90, 600), sh(4, T, G, 120, 280 + q, 600), null],
    };
  },
  duelo_rapida_x_tanque: (u) => {
    const a = u() * 6.283185;
    const r = 220 + u() * 100;
    return {
      c: 0,
      hero: [sh(2, T, G, 351 + (r / 2) * Math.cos(a), 278 + (r / 2) * Math.sin(a), 600), null, null],
      foe: [sh(5, T, G, 351 - (r / 2) * Math.cos(a), 278 - (r / 2) * Math.sin(a), 800), null, null],
    };
  },
  converter_vantagem: (u) => ({
    c: 0,
    hero: [sh(4, T, G, 120 + u() * 60, 120 + u() * 80, 900), sh(4, T, G, 120 + u() * 60, 250 + u() * 60, 900), sh(4, T, G, 120 + u() * 60, 380 + u() * 60, 900)],
    foe: [sh(4, T, G, 520 + u() * 60, 120 + u() * 80, 650), sh(4, T, G, 520 + u() * 60, 250 + u() * 60, 650), sh(4, T, G, 520 + u() * 60, 380 + u() * 60, 650)],
  }),
  cobertura: (u) => {
    const j = u() * 30 - 15;
    return {
      c: 1,
      ast: [{ x: 5, y: 5, frame: 4 }, { x: 300, y: 120 + j, frame: 1 }, { x: 300, y: 215 + j, frame: 1 }, { x: 300, y: 310 + j, frame: 1 }],
      hero: [sh(3, T, G, 215, 180 + j, 450), sh(4, T, G, 210, 270 + j, 550), sh(4, T, G, 215, 360 + j, 550)],
      foe: [sh(4, T, S, 520, 170 + j, 800), sh(4, T, S, 530, 280 + j, 800), null],
    };
  },
  emp_trava: (u) => {
    const y = 200 + u() * 150;
    return {
      c: 0,
      hero: [sh(2, E, T, 330, y, 600), sh(4, T, G, 240, y - 110, 800), sh(4, T, G, 240, y + 110, 800)],
      foe: [sh(5, T, G, 500, y - 60, 1100), sh(5, T, G, 500, y + 60, 1100), null],
    };
  },
  nave3_sacrificio: (u) => {
    const j = u() * 60;
    return {
      c: 0,
      hero: [sh(4, T, G, 150, 160 + j, 700), sh(4, T, G, 150, 320 + j, 700), sh(4, T, G, 210, 240 + j, 120)],
      foe: [sh(4, T, G, 480, 190 + j, 650), sh(4, T, G, 480, 310 + j, 650), null],
    };
  },
  buraco_negro: (u) => {
    const j = u() * 50;
    return {
      c: 2,
      bh: { x: 290, y: 190 },
      hero: [sh(4, T, G, 230, 120 + j, 500), sh(4, T, G, 230, 330 + j, 500), null],
      foe: [sh(4, T, G, 470, 140 + j, 600), sh(4, T, G, 470, 310 + j, 600), null],
    };
  },
};

function build_sib_engine(family, seed, heroTeam) {
  const u = mulberry32(seed * 977 + 13);
  for (let i = 0; i < 3; i += 1) u();
  const d = FAMILIES[family](u);
  const sc = generate_scenario(d.c, mulberry32(seed));
  if (d.ast) sc.asteroids = d.ast;
  if (d.bh) sc.black_hole = { ...sc.black_hole, ...d.bh };
  const teams = heroTeam === 2 ? [d.foe, d.hero] : [d.hero, d.foe];
  const dflt = { m: 4, a: T, b: G };
  const mk = (arr, eq) => ({
    equipe: eq, raca: 1, scenario: sc,
    ships: arr.map((s) => { const q = s || dflt; return { model: q.m, arma1: q.a, arma2: q.b }; }),
  });
  const eng = new BattleEngine({ team1_choices: mk(teams[0], 1), team2_choices: mk(teams[1], 2), version: 'v2' });
  teams.forEach((arr, k) => arr.forEach((s, i) => {
    const ship = eng.ships.get(k * 3 + i + 1);
    if (!s) { ship.alive = false; ship.hp = 0; return; }
    ship.x = ship.prev_x = s.x; ship.y = ship.prev_y = s.y;
    ship.prev_dx = ship.prev_dy = 0; ship.hp = s.hp;
  }));
  // Ensure team 1 ship 3 never starts dead (avoids SWF mortas2 instant trigger)
  if (!teams[0][2] && teams[0][0]) {
    const a = eng.ships.get(3), b = eng.ships.get(1);
    for (const k of ['x', 'y', 'prev_x', 'prev_y', 'hp', 'alive', 'model', 'arma1', 'arma2', 'max_hp', 'speed']) {
      const tmp = a[k]; a[k] = b[k]; b[k] = tmp;
    }
  }
  eng.round = 5;
  return eng;
}

if (!isMainThread) {
  const { jobs, agentName, refName, budget } = workerData;
  const agHero = create_agent(agentName, { threads: 1 });
  const agRef = create_agent(refName, { threads: 1 });
  const out = [];
  for (const job of jobs) {
    const eng = build_sib_engine(job.family, job.seed, job.heroTeam);
    const bhRng = mulberry32(job.seed * 7919 + 55);
    let r = 0;
    while (!eng.outcome && r < 20) {
      r += 1;
      if (eng.scenario && eng.scenario.cenario === 2 && eng.scenario.black_hole) {
        eng.scenario.black_hole.destinations = generate_black_hole_destinations(bhRng);
      }
      const m1 = (job.heroTeam === 1 ? agHero : agRef).plan_turn(eng, 1, { time_budget_ms: budget, seed: job.seed * 7919 + r * 31 + 1 });
      const m2 = (job.heroTeam === 2 ? agHero : agRef).plan_turn(eng, 2, { time_budget_ms: budget, seed: job.seed * 7919 + r * 31 + 2 });
      eng.resolve_turn(m1, m2);
    }
    const score = !eng.outcome || eng.outcome === 'draw' ? 0.5
      : ((eng.outcome === 'team1' || eng.outcome === 'team1_win') === (job.heroTeam === 1) ? 1.0 : 0.0);
    out.push({ family: job.family, score, rounds: r });
  }
  parentPort.postMessage(out);
} else {
  async function main() {
    const args = process.argv.slice(2);
    const opts = { agent: 'thornet-v7-h2', ref: 'thornet-v7-h2', seeds: 10, budget: 50, workers: Math.min(4, os.cpus().length) };
    for (let i = 0; i < args.length; i += 1) {
      if (args[i] === '--agent' && args[i + 1]) opts.agent = args[++i];
      else if (args[i] === '--ref' && args[i + 1]) opts.ref = args[++i];
      else if (args[i] === '--seeds' && args[i + 1]) opts.seeds = Math.max(1, Number(args[++i]) || 10);
      else if (args[i] === '--budget' && args[i + 1]) opts.budget = Math.max(5, Number(args[++i]) || 50);
      else if (args[i] === '--workers' && args[i + 1]) opts.workers = Math.max(1, Number(args[++i]) || 2);
    }
    const t0 = performance.now();
    const jobs = [];
    for (const family of Object.keys(FAMILIES)) {
      const sides = family === 'nave3_sacrificio' ? [1] : [1, 2];
      for (let s = 1; s <= opts.seeds; s += 1) {
        for (const heroTeam of sides) jobs.push({ family, seed: s, heroTeam });
      }
    }
    const buckets = Array.from({ length: opts.workers }, () => []);
    jobs.forEach((j, idx) => buckets[idx % opts.workers].push(j));
    const results = (await Promise.all(buckets.map((bucket) => new Promise((resolve, reject) => {
      const w = new Worker(__filename, { workerData: { jobs: bucket, agentName: opts.agent, refName: opts.ref, budget: opts.budget } });
      w.on('message', resolve);
      w.on('error', reject);
    })))).flat();

    console.log(`[SIB] ${opts.agent} vs ${opts.ref} @ ${opts.budget}ms (${results.length} games, ${((performance.now() - t0) / 1000).toFixed(1)}s)`);
    let totS = 0;
    for (const family of Object.keys(FAMILIES)) {
      const sub = results.filter((r) => r.family === family);
      const mean = sub.reduce((a, r) => a + r.score, 0) / Math.max(1, sub.length);
      totS += mean;
      console.log(`  ${family.padEnd(24)} ${(mean * 100).toFixed(1)}% (${sub.length}g)`);
    }
    console.log(`  ${'OVERALL'.padEnd(24)} ${((totS / Object.keys(FAMILIES).length) * 100).toFixed(1)}%`);
  }

  main().catch((err) => { console.error(err); process.exit(1); });
}

module.exports = { FAMILIES, build_sib_engine };
