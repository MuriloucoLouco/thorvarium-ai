'use strict';

/**
 * Unified benchmark & diagnostic CLI for thorvarium-ai.
 *
 * Modes:
 *   --mode ab       Mirrored head-to-head A/B match between two agents
 *   --mode ladder   Connected multi-agent Bradley-Terry MLE + Glicko-2 ladder
 *   --mode puzzles  Pre-built mid-game tactical scenarios (pincer, wall-pin, C1/C2, EMP, cloak)
 *   --mode arsenal  Loadout archetype matrix across C0 / C1 / C2
 *   --mode autopsy  Per-scenario tactical telemetry (turns, damage, kills, draws)
 *
 * Examples:
 *   node scripts/bench.js --mode ab --a thornet-v7-pure --b alphastar-pure --pairs 12 --budget 50
 *   node scripts/bench.js --mode ladder --workers 4 --save results/ladder.md
 *   node scripts/bench.js --mode puzzles --a thornet-v7-h2 --b alphastar-h2 --budget 100
 *   node scripts/bench.js --mode arsenal --a thornet-v7-h2 --budget 100 --pairs 4
 *   node scripts/bench.js --mode autopsy --a thornet-v7-h2 --b alphastar-h2 --pairs 6 --budget 100
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, clone_engine, generate_scenario, generate_black_hole_destinations, mulberry32 } = require('../engine/js/index.js');
const { create_agent } = require('../agents/registry.js');
const { compute_ratings } = require('../arena/rating.js');

const ROOT_DIR = path.join(__dirname, '..');

function parse_args(argv) {
  const opts = {
    mode: 'ab',
    a: 'thornet-v7-h2',
    b: 'alphastar-h2',
    pairs: 12,
    budget: 100,
    budget_a: null,
    budget_b: null,
    workers: Math.min(4, os.cpus().length),
    threads: 1,
    max_rounds: 32,
    seed: 1000,
    jitter: 0,
    save: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const k = argv[i];
    if (k === '--mode' && argv[i + 1]) opts.mode = argv[++i];
    else if (k === '--a' && argv[i + 1]) opts.a = argv[++i];
    else if (k === '--b' && argv[i + 1]) opts.b = argv[++i];
    else if (k === '--pairs' && argv[i + 1]) opts.pairs = Math.max(1, Number(argv[++i]) || 12);
    else if (k === '--budget' && argv[i + 1]) opts.budget = Math.max(5, Number(argv[++i]) || 100);
    else if (k === '--budget-a' && argv[i + 1]) opts.budget_a = Math.max(5, Number(argv[++i]) || 100);
    else if (k === '--budget-b' && argv[i + 1]) opts.budget_b = Math.max(5, Number(argv[++i]) || 100);
    else if (k === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 1);
    else if (k === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 1);
    else if (k === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (k === '--seed' && argv[i + 1]) opts.seed = Number(argv[++i]) || 1000;
    else if (k === '--jitter' && argv[i + 1]) opts.jitter = Math.max(0, Number(argv[++i]) || 0);
    else if (k === '--save' && argv[i + 1]) opts.save = path.resolve(argv[++i]);
  }
  if (opts.budget_a === null) opts.budget_a = opts.budget;
  if (opts.budget_b === null) opts.budget_b = opts.budget;
  return opts;
}

function elo_delta_str(wr) {
  if (wr >= 0.999) return '>+600';
  if (wr <= 0.001) return '<-600';
  const d = Math.round(-400 * Math.log10(1 / wr - 1));
  return `${d >= 0 ? '+' : ''}${d}`;
}

function play_one_game(agent1, agent2, { cenario, seed, budget1, budget2, max_rounds, jitter = 0, ships1_override = null, ships2_override = null }) {
  const rng = mulberry32(seed);
  const scenario = generate_scenario(cenario, rng);
  const l1 = ships1_override
    ? { equipe: 1, raca: 1, scenario, ships: ships1_override.map((s) => ({ ...s })) }
    : { ...agent1.choose_loadout({ equipe: 1, seed: seed * 17 + 1, rng }), equipe: 1, scenario };
  const l2 = ships2_override
    ? { equipe: 2, raca: 2, scenario, ships: ships2_override.map((s) => ({ ...s })) }
    : { ...agent2.choose_loadout({ equipe: 2, seed: seed * 17 + 2, rng }), equipe: 2, scenario };

  const engine = new BattleEngine({ team1_choices: l1, team2_choices: l2, version: 'v2' });
  if (jitter > 0 && cenario === 0) {
    const jRng = mulberry32(seed * 313 + 7);
    for (const s of engine.ships.values()) {
      const dx = (jRng() * 2 - 1) * jitter;
      const dy = (jRng() * 2 - 1) * jitter;
      s.x = s.prev_x = Math.max(55, Math.min(645, s.x + dx));
      s.y = s.prev_y = Math.max(58, Math.min(498, s.y + dy));
    }
  }
  const bhRng = mulberry32(seed * 547 + 19);
  let ms1 = 0, ms2 = 0, turns = 0;

  for (let r = 1; r <= max_rounds && !engine.outcome; r += 1) {
    if (cenario === 2 && engine.scenario && engine.scenario.black_hole) {
      engine.scenario.black_hole.destinations = generate_black_hole_destinations(bhRng);
    }
    const t0 = performance.now();
    const m1 = agent1.plan_turn(engine, 1, { time_budget_ms: budget1, seed: (seed + 1) * 1009 + r * 31 + 1 });
    ms1 += performance.now() - t0;

    const t1 = performance.now();
    const m2 = agent2.plan_turn(engine, 2, { time_budget_ms: budget2, seed: (seed + 1) * 1009 + r * 31 + 2 });
    ms2 += performance.now() - t1;

    engine.resolve_turn(m1, m2);
    turns += 1;
  }

  let hp1 = 0, hp2 = 0, alive1 = 0, alive2 = 0;
  for (const s of engine.ships.values()) {
    if (s.team === 1 && s.alive) { hp1 += s.hp; alive1 += 1; }
    if (s.team === 2 && s.alive) { hp2 += s.hp; alive2 += 1; }
  }
  let winner = 'draw';
  if (engine.outcome === 'team1' || engine.outcome === 'team1_win') winner = 'team1';
  else if (engine.outcome === 'team2' || engine.outcome === 'team2_win') winner = 'team2';
  return {
    winner,
    rounds: turns,
    cenario,
    turns,
    p1_ms: turns > 0 ? ms1 / turns : 0,
    p2_ms: turns > 0 ? ms2 / turns : 0,
    p1_ms_sum: ms1,
    p2_ms_sum: ms2,
    p1_turns: turns,
    p2_turns: turns,
    hp1, hp2, alive1, alive2,
  };
}

function paired_bootstrap_ci(a_id, matches, iters = 1000) {
  const bySeed = new Map();
  for (const m of matches) {
    const score = m.p1 === a_id
      ? (m.winner === 'team1' ? 1 : m.winner === 'team2' ? 0 : 0.5)
      : (m.winner === 'team2' ? 1 : m.winner === 'team1' ? 0 : 0.5);
    const key = `${m.cenario}:${m.seed}`;
    if (!bySeed.has(key)) bySeed.set(key, []);
    bySeed.get(key).push(score);
  }
  const pairs = [...bySeed.values()].map((arr) => arr.reduce((a, b) => a + b, 0) / arr.length);
  if (pairs.length < 2) return 'n/a';
  const rng = mulberry32(4242);
  const elos = [];
  for (let b = 0; b < iters; b += 1) {
    let s = 0;
    for (let i = 0; i < pairs.length; i += 1) s += pairs[Math.floor(rng() * pairs.length)];
    const wr = Math.min(0.995, Math.max(0.005, s / pairs.length));
    elos.push(Math.round(-400 * Math.log10(1 / wr - 1)));
  }
  elos.sort((x, y) => x - y);
  const lo = elos[Math.floor(iters * 0.025)];
  const hi = elos[Math.floor(iters * 0.975)];
  return `[${lo >= 0 ? '+' : ''}${lo}, ${hi >= 0 ? '+' : ''}${hi}]`;
}

function summarize_pair(a_id, b_id, matches) {
  let w = 0, d = 0, l = 0, rounds = 0;
  const byCen = [{ w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }];
  for (const m of matches) {
    rounds += m.rounds;
    let res = 0;
    if (m.p1 === a_id) res = m.winner === 'team1' ? 1 : m.winner === 'team2' ? -1 : 0;
    else res = m.winner === 'team2' ? 1 : m.winner === 'team1' ? -1 : 0;
    if (res > 0) { w += 1; byCen[m.cenario].w += 1; }
    else if (res < 0) { l += 1; byCen[m.cenario].l += 1; }
    else { d += 1; byCen[m.cenario].d += 1; }
  }
  const n = matches.length;
  const wr = n > 0 ? (w + 0.5 * d) / n : 0.5;
  const cenStr = byCen.map((c, idx) => {
    const cn = c.w + c.d + c.l;
    return `C${idx}:${cn > 0 ? Math.round(((c.w + 0.5 * c.d) / cn) * 100) : 0}%`;
  }).join(' ');
  const ci95 = paired_bootstrap_ci(a_id, matches);
  return { w, d, l, n, wr, delta: elo_delta_str(wr), ci95, avg_r: n > 0 ? (rounds / n).toFixed(1) : '0.0', cenStr };
}

const LADDER_ROSTER = [
  { id: 'v10-500ms', agent: 'thornet-v10-h2', budget: 500 },
  { id: 'v9-500ms', agent: 'thornet-v9-h2', budget: 500 },
  { id: 'v8-500ms', agent: 'thornet-v8-h2', budget: 500 },
  { id: 'v7-500ms', agent: 'thornet-v7-h2', budget: 500 },
  { id: 'v10-100ms', agent: 'thornet-v10-h2', budget: 100 },
  { id: 'v9-100ms', agent: 'thornet-v9-h2', budget: 100 },
  { id: 'v8-100ms', agent: 'thornet-v8-h2', budget: 100 },
  { id: 'v7-100ms', agent: 'thornet-v7-h2', budget: 100 },
  { id: 'nnue-v10-100ms', agent: 'nnue-v10-native', budget: 100 },
  { id: 'v5-100ms', agent: 'alphastar-h2', budget: 100 },
  { id: 'nnue-v7-100ms', agent: 'nnue-v7-native', budget: 100 },
  { id: 'v10-pure', agent: 'thornet-v10-pure', budget: 50, fixed_threads: 1 },
  { id: 'v9-pure', agent: 'thornet-v9-pure', budget: 50, fixed_threads: 1 },
  { id: 'v8-pure', agent: 'thornet-v8-pure', budget: 50, fixed_threads: 1 },
  { id: 'v7-pure', agent: 'thornet-v7-pure', budget: 50, fixed_threads: 1 },
  { id: 'v6-pure', agent: 'alphazero-v6-pure', budget: 50, fixed_threads: 1 },
  { id: 'v5-pure', agent: 'alphastar-pure', budget: 50, fixed_threads: 1 },
  { id: 'hardcore', agent: 'hardcore', budget: 50, fixed_threads: 1 },
  { id: 'legacy-dificil', agent: 'legacy-dificil', budget: 50, fixed_threads: 1 },
];

const ARSENAL_ARCHETYPES = [
  { name: 'Meta-TorpGran', ships: [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ]},
  { name: 'Laser-Sniper', ships: [
    { model: 3, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO },
    { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO },
    { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.SHIELD },
  ]},
  { name: 'Triple-Net', ships: [
    { model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.SHIELD },
  ]},
  { name: 'EMP-Lock', ships: [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
  ]},
  { name: 'Cloak-Flank', ships: [
    { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ]},
  { name: 'Heavy-Wall', ships: [
    { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.TORPEDO },
    { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.SHIELD },
    { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ]},
];

function make_puzzle_engine({ cenario = 0, seed = 1, t1_ships, t2_ships, asteroids = null, black_hole = null }) {
  const rng = mulberry32(seed);
  const scenario = generate_scenario(cenario, rng);
  if (asteroids) scenario.asteroids = asteroids;
  if (black_hole) scenario.black_hole = black_hole;
  const eng = new BattleEngine({
    team1_choices: { equipe: 1, raca: 1, scenario, ships: t1_ships.map((s) => ({ model: s.model, arma1: s.arma1, arma2: s.arma2 })) },
    team2_choices: { equipe: 2, raca: 2, scenario, ships: t2_ships.map((s) => ({ model: s.model, arma1: s.arma1, arma2: s.arma2 })) },
    version: 'v2',
  });
  const apply = (specs, base) => {
    for (let i = 0; i < 3; i += 1) {
      const sh = eng.ships.get(base + i);
      const sp = specs[i];
      if (!sp || sp.dead) { sh.alive = false; sh.hp = 0; continue; }
      sh.alive = true; sh.x = sp.x; sh.y = sp.y;
      sh.prev_x = sp.prev_x ?? sp.x; sh.prev_y = sp.prev_y ?? sp.y;
      sh.prev_dx = sh.x - sh.prev_x; sh.prev_dy = sh.y - sh.prev_y;
      if (sp.hp !== undefined) sh.hp = sp.hp;
      if (sp.disabled) sh.disabled = true;
      if (sp.cloaked) { sh.cloaked = true; sh.can_cloak = false; }
    }
  };
  apply(t1_ships, 1);
  apply(t2_ships, 4);
  eng.round = 5;
  return eng;
}

const PUZZLES = [
  {
    name: '1. Pincer Kill (3v1 Fast M1)',
    build: () => make_puzzle_engine({
      cenario: 0, seed: 101,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 200, y: 150, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 200, y: 400, hp: 800 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, x: 480, y: 270, hp: 800 },
      ],
      t2_ships: [
        { model: 1, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.LASER, x: 350, y: 275, hp: 400 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
    }),
  },
  {
    name: '2. Wall-Pin Trap (3v2)',
    build: () => make_puzzle_engine({
      cenario: 0, seed: 102,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 420, y: 180, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 400, y: 310, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, x: 460, y: 430, hp: 700 },
      ],
      t2_ships: [
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 635, y: 240, hp: 650 },
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 640, y: 350, hp: 550 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
    }),
  },
  {
    name: '3. C1 Asteroid Corridor',
    build: () => make_puzzle_engine({
      cenario: 1, seed: 103,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 160, y: 200, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 180, y: 350, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, x: 220, y: 470, hp: 700 },
      ],
      t2_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 520, y: 200, hp: 550 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 500, y: 360, hp: 650 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, x: 470, y: 460, hp: 650 },
      ],
    }),
  },
  {
    name: '4. C2 Black-Hole Trap',
    build: () => make_puzzle_engine({
      cenario: 2, seed: 104,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 180, y: 180, hp: 650 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 200, y: 380, hp: 750 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, x: 350, y: 480, hp: 750 },
      ],
      t2_ships: [
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 490, y: 220, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 480, y: 340, hp: 650 },
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, x: 350, y: 120, hp: 550 },
      ],
    }),
  },
];

if (!isMainThread) {
  const { jobs, threads, max_rounds } = workerData;
  const cache = new Map();
  const get = (agentName, fixedThreads) => {
    const key = `${agentName}:${fixedThreads || threads}`;
    if (!cache.has(key)) cache.set(key, create_agent(agentName, { threads: fixedThreads || threads }));
    return cache.get(key);
  };
  const out = [];
  for (const job of jobs) {
    const a1 = get(job.agent1, job.t1_threads);
    const a2 = get(job.agent2, job.t2_threads);
    const res = play_one_game(a1, a2, {
      cenario: job.cenario,
      seed: job.seed,
      budget1: job.budget1,
      budget2: job.budget2,
      max_rounds,
      jitter: job.jitter || 0,
      ships1_override: job.ships1_override || null,
      ships2_override: job.ships2_override || null,
    });
    out.push({ ...job, ...res });
  }
  parentPort.postMessage(out);
} else {
  async function run_jobs(jobs, workers, threads, max_rounds) {
    const wCount = Math.min(workers, Math.max(1, jobs.length));
    const buckets = Array.from({ length: wCount }, () => []);
    jobs.forEach((j, idx) => buckets[idx % wCount].push(j));
    const results = await Promise.all(buckets.map((bucket) => new Promise((resolve, reject) => {
      const w = new Worker(__filename, { workerData: { jobs: bucket, threads, max_rounds } });
      w.on('message', resolve);
      w.on('error', reject);
    })));
    return results.flat();
  }

  async function main() {
    const opts = parse_args(process.argv.slice(2));
    const t0 = performance.now();

    if (opts.mode === 'ab' || opts.mode === 'autopsy') {
      const jobs = [];
      for (let i = 0; i < opts.pairs; i += 1) {
        const cenario = i % 3;
        const seed = opts.seed + i * 37;
        jobs.push({ p1: opts.a, p2: opts.b, agent1: opts.a, agent2: opts.b, budget1: opts.budget_a, budget2: opts.budget_b, cenario, seed, jitter: opts.jitter });
        jobs.push({ p1: opts.b, p2: opts.a, agent1: opts.b, agent2: opts.a, budget1: opts.budget_b, budget2: opts.budget_a, cenario, seed, jitter: opts.jitter });
      }
      const matches = await run_jobs(jobs, opts.workers, opts.threads, opts.max_rounds);
      const s = summarize_pair(opts.a, opts.b, matches);
      console.log(`[${opts.mode.toUpperCase()}] ${opts.a} (${opts.budget_a}ms) vs ${opts.b} (${opts.budget_b}ms) — ${s.n} games (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
      console.log(`  Score: ${s.w}-${s.d}-${s.l} (${(s.wr * 100).toFixed(1)}%) | Elo delta: ${s.delta} (95% CI ${s.ci95}) | Avg rounds: ${s.avg_r} | ${s.cenStr}`);
      if (opts.mode === 'autopsy') {
        for (const cen of [0, 1, 2]) {
          const sub = matches.filter((m) => m.cenario === cen);
          const sc = summarize_pair(opts.a, opts.b, sub);
          const avgHpDiff = sub.reduce((acc, m) => acc + (m.p1 === opts.a ? m.hp1 - m.hp2 : m.hp2 - m.hp1), 0) / Math.max(1, sub.length);
          console.log(`  C${cen}: ${sc.w}-${sc.d}-${sc.l} (${(sc.wr * 100).toFixed(1)}%, ${sc.delta} Elo) | avg_rounds=${sc.avg_r} | avg_end_hp_diff=${avgHpDiff.toFixed(0)}`);
        }
      }
      return;
    }

    if (opts.mode === 'ladder') {
      const byId = Object.fromEntries(LADDER_ROSTER.map((r) => [r.id, r]));
      const ladderJitter = opts.jitter > 0 ? opts.jitter : 12;
      // Audited ladder protocol (Section 3.7 of audit report):
      // 1. Mid-ladder anchor: v7-100ms = 2000 (avoids +/-200 Elo tail-anchor drift).
      // 2. ZERO self-leakage: NEVER pair a search agent against its own pure network.
      // 3. C0 spawn jitter (default 12 px) so deterministic pure networks play distinct games.
      // 4. Randomized C2 black-hole destinations per turn.
      // 5. Full-graph paired bootstrap 95% CI + chi-squared goodness-of-fit.
      const pairs = [
        // 500ms tier (round-robin)
        ['v10-500ms', 'v9-500ms', 9], ['v10-500ms', 'v8-500ms', 9], ['v10-500ms', 'v7-500ms', 9],
        ['v9-500ms', 'v8-500ms', 9], ['v9-500ms', 'v7-500ms', 9], ['v8-500ms', 'v7-500ms', 9],
        // 500ms <-> 100ms bridges
        ['v10-500ms', 'v10-100ms', 9], ['v9-500ms', 'v9-100ms', 9],
        ['v8-500ms', 'v8-100ms', 9], ['v7-500ms', 'v7-100ms', 9],
        // 100ms tier (dense round-robin)
        ['v10-100ms', 'v9-100ms', 24], ['v10-100ms', 'v8-100ms', 24], ['v10-100ms', 'v7-100ms', 24],
        ['v9-100ms', 'v8-100ms', 24], ['v9-100ms', 'v7-100ms', 24], ['v8-100ms', 'v7-100ms', 24],
        ['v10-100ms', 'nnue-v10-100ms', 18], ['v7-100ms', 'nnue-v10-100ms', 18],
        ['v7-100ms', 'v5-100ms', 18], ['nnue-v10-100ms', 'v5-100ms', 18],
        ['nnue-v10-100ms', 'nnue-v7-100ms', 18], ['v5-100ms', 'nnue-v7-100ms', 18],
        // Cross-family bridges between search and pure tiers (ZERO self-leakage)
        ['v10-100ms', 'v7-pure', 18], ['v7-100ms', 'v10-pure', 18],
        ['v8-100ms', 'v9-pure', 18], ['v9-100ms', 'v8-pure', 18],
        ['nnue-v10-100ms', 'v10-pure', 18], ['nnue-v10-100ms', 'v7-pure', 18],
        ['v5-100ms', 'v7-pure', 18],
        ['nnue-v7-100ms', 'v5-pure', 18], ['nnue-v7-100ms', 'v6-pure', 18],
        // Pure neural tier (fast, large sample, C0 jittered)
        ['v10-pure', 'v9-pure', 45], ['v10-pure', 'v8-pure', 45], ['v10-pure', 'v7-pure', 45],
        ['v9-pure', 'v8-pure', 45], ['v9-pure', 'v7-pure', 45], ['v8-pure', 'v7-pure', 45],
        ['v10-pure', 'v6-pure', 30], ['v10-pure', 'v5-pure', 30],
        ['v7-pure', 'v6-pure', 30], ['v7-pure', 'v5-pure', 30], ['v6-pure', 'v5-pure', 30],
        // Classical baselines
        ['v5-pure', 'hardcore', 30], ['v6-pure', 'hardcore', 30], ['nnue-v7-100ms', 'hardcore', 18],
        ['hardcore', 'legacy-dificil', 30], ['v5-pure', 'legacy-dificil', 30],
      ];
      const jobs = [];
      let sid = opts.seed;
      for (const [idA, idB, nPairs] of pairs) {
        const A = byId[idA], B = byId[idB];
        for (let i = 0; i < nPairs; i += 1) {
          const cenario = i % 3;
          const seed = sid++;
          jobs.push({ p1: idA, p2: idB, agent1: A.agent, agent2: B.agent, budget1: A.budget, budget2: B.budget, t1_threads: A.fixed_threads, t2_threads: B.fixed_threads, cenario, seed, jitter: ladderJitter });
          jobs.push({ p1: idB, p2: idA, agent1: B.agent, agent2: A.agent, budget1: B.budget, budget2: A.budget, t1_threads: B.fixed_threads, t2_threads: A.fixed_threads, cenario, seed, jitter: ladderJitter });
        }
      }
      const matches = await run_jobs(jobs, opts.workers, opts.threads, opts.max_rounds);
      const ids = LADDER_ROSTER.map((r) => r.id);
      const rated = compute_ratings(ids, matches, { anchor_name: 'v7-100ms', anchor_rating: 2000, pair_prior: 0.25, bootstrap_iters: 500 });
      const legEntry = rated.leaderboard.find((r) => r.name === 'legacy-dificil');
      const legacyShift = legEntry ? 1000 - legEntry.elo : 0;
      const lines = [
        `# Thorvarium AI Audited Absolute Elo Ladder (${matches.length} games, ${((performance.now() - t0) / 1000).toFixed(1)}s)`,
        '',
        `- **Protocol:** Mid-ladder anchor \`v7-100ms = 2000\`, zero search-vs-own-pure leakage, C0 spawn jitter = \`${ladderJitter} px\`, per-turn randomized C2 black-hole destinations, Laplace prior = \`0.25\`, 500× full-graph paired bootstrap 95% CIs.`,
        `- **Model Goodness-of-Fit:** \`χ² = ${rated.chi2}\` on \`df = ${rated.chi2_df}\` (\`χ²/df = ${(rated.chi2 / rated.chi2_df).toFixed(2)}\`, \`${rated.edge_diagnostics.length}\` edges).`,
        '',
        '| # | Agent | Elo (`v7-100ms=2000`) | 95% Bootstrap CI | SD | Legacy-Ref (`legacy=1000`*) | W-D-L | Winrate | Avg Rounds | ms/turn |',
        '| :-: | :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |',
        ...rated.leaderboard.map((r, i) => `| ${i + 1} | \`${r.name}\` | **${r.elo}** | \`[${r.ci_lo}, ${r.ci_hi}]\` | ±${r.elo_sd} | ${r.elo + legacyShift} | ${r.wins}-${r.draws}-${r.losses} | ${(r.winrate * 100).toFixed(1)}% | ${r.avg_rounds.toFixed(1)} | ${r.avg_ms_per_turn.toFixed(1)} ms |`),
        '',
        `> *Note on Legacy-Ref:* Shifting the anchor to \`legacy-dificil = 1000\` adds \`${legacyShift >= 0 ? '+' : ''}${legacyShift}\` globally, which inherits the tail-anchor uncertainty of \`legacy-dificil\` (±${legEntry ? legEntry.elo_sd : 0} SD). Use the \`v7-100ms = 2000\` column and its 95% bootstrap CI as the primary audited scale.`,
        '',
        '## Edge Diagnostics (Observed vs Bradley-Terry Predicted)',
        '',
        '| Matchup | Games | Score A | Obs WR | Pred WR | z-score |',
        '| :--- | ---: | ---: | ---: | ---: | ---: |',
        ...rated.edge_diagnostics.map((e) => `| \`${e.a}\` vs \`${e.b}\` | ${e.games} | ${e.score_a.toFixed(1)} | ${(e.obs_wr * 100).toFixed(1)}% | ${(e.pred_wr * 100).toFixed(1)}% | ${e.z >= 0 ? '+' : ''}${e.z.toFixed(2)} |`),
      ];
      const text = lines.join('\n');
      console.log(text);
      if (opts.save) {
        fs.mkdirSync(path.dirname(opts.save), { recursive: true });
        fs.writeFileSync(opts.save, text + '\n', 'utf8');
      }
      return;
    }

    if (opts.mode === 'arsenal') {
      const jobs = [];
      let sid = opts.seed;
      for (const arch of ARSENAL_ARCHETYPES) {
        for (let i = 0; i < opts.pairs; i += 1) {
          const cenario = i % 3;
          const seed = sid++;
          jobs.push({ p1: arch.name, p2: 'default', agent1: opts.a, agent2: opts.a, budget1: opts.budget_a, budget2: opts.budget_a, cenario, seed, ships1_override: arch.ships });
          jobs.push({ p1: 'default', p2: arch.name, agent1: opts.a, agent2: opts.a, budget1: opts.budget_a, budget2: opts.budget_a, cenario, seed, ships2_override: arch.ships });
        }
      }
      const matches = await run_jobs(jobs, opts.workers, opts.threads, opts.max_rounds);
      console.log(`[ARSENAL] Agent=${opts.a} (${opts.budget_a}ms) — ${matches.length} games (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
      for (const arch of ARSENAL_ARCHETYPES) {
        const sub = matches.filter((m) => m.p1 === arch.name || m.p2 === arch.name);
        const s = summarize_pair(arch.name, 'default', sub);
        console.log(`  ${arch.name.padEnd(16)} ${s.w}-${s.d}-${s.l} (${(s.wr * 100).toFixed(1)}%, ${s.delta} Elo) | ${s.cenStr}`);
      }
      return;
    }

    if (opts.mode === 'puzzles') {
      const agA = create_agent(opts.a, { threads: opts.threads });
      const agB = create_agent(opts.b, { threads: opts.threads });
      console.log(`[PUZZLES] ${opts.a} (${opts.budget_a}ms) vs ${opts.b} (${opts.budget_b}ms)`);
      for (const p of PUZZLES) {
        const eng = p.build();
        let rounds = 0;
        while (!eng.outcome && rounds < 20) {
          const m1 = agA.plan_turn(eng, 1, { time_budget_ms: opts.budget_a, seed: 100 + rounds });
          const m2 = agB.plan_turn(eng, 2, { time_budget_ms: opts.budget_b, seed: 200 + rounds });
          eng.resolve_turn(m1, m2);
          rounds += 1;
        }
        const winner = eng.outcome || 'draw';
        console.log(`  ${p.name.padEnd(28)} -> ${winner} in ${rounds} rounds`);
      }
      return;
    }

    throw new Error(`Unknown mode: ${opts.mode}. Expected ab | ladder | puzzles | arsenal | autopsy`);
  }

  main().catch((err) => { console.error(err); process.exit(1); });
}
