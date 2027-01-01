'use strict';

const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32 } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');
const { compute_ratings } = require('../../arena/rating.js');
const { format_markdown_report } = require('../../arena/tournament.js');

const ROSTER = [
  { id: 'alphastar-deep-2000ms', agent: 'alphastar-deep', budget: 2000, threads: 4 },
  { id: 'alphastar-h2-500ms', agent: 'alphastar-h2', budget: 500, threads: 4 },
  { id: 'alphastar-h2-100ms', agent: 'alphastar-h2', budget: 100, threads: 4 },
  { id: 'alphastar-search-100ms', agent: 'alphastar-search', budget: 100, threads: 4 },
  { id: 'alphastar-pure', agent: 'alphastar-pure', budget: 100, threads: 1 },
  { id: 'nnue-v3-native', agent: 'nnue-v3-native', budget: 100, threads: 4 },
  { id: 'rhea-do-native', agent: 'rhea-do-native', budget: 100, threads: 4 },
  { id: 'hardcore', agent: 'hardcore', budget: 100, threads: 1 },
  { id: 'legacy-dificil', agent: 'legacy-dificil', budget: 100, threads: 1 },
];

const BY_ID = Object.fromEntries(ROSTER.map((r) => [r.id, r]));

if (!isMainThread) {
  const { jobs, max_rounds } = workerData;
  const cache = new Map();
  const get_agent = (id) => {
    if (!cache.has(id)) {
      const cfg = BY_ID[id];
      cache.set(id, create_agent(cfg.agent, { threads: cfg.threads }));
    }
    return cache.get(id);
  };

  const results = [];
  for (const job of jobs) {
    const a1 = get_agent(job.p1);
    const a2 = get_agent(job.p2);
    const b1 = BY_ID[job.p1].budget;
    const b2 = BY_ID[job.p2].budget;
    const rng = mulberry32(job.seed);

    const eng = new BattleEngine();
    eng.set_choices(1, a1.choose_loadout({ equipe: 1, seed: job.seed * 3 + 1, rng }));
    eng.set_choices(2, a2.choose_loadout({ equipe: 2, seed: job.seed * 3 + 2, rng }));

    let p1_ms = 0;
    let p2_ms = 0;
    let turns = 0;

    for (let t = 0; t < max_rounds && !eng.outcome; t += 1) {
      const t0 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: b1, seed: job.seed * 97 + t * 2 + 1, rng });
      p1_ms += performance.now() - t0;

      const t1 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: b2, seed: job.seed * 97 + t * 2 + 2, rng });
      p2_ms += performance.now() - t1;

      eng.resolve_turn(m1, m2);
      turns += 1;
    }

    const winner = eng.outcome === 'team1' ? 'team1' : eng.outcome === 'team2' ? 'team2' : 'draw';
    results.push({
      p1: job.p1,
      p2: job.p2,
      winner,
      rounds: turns,
      p1_ms_sum: p1_ms,
      p1_turns: turns,
      p2_ms_sum: p2_ms,
      p2_turns: turns,
    });
  }
  parentPort.postMessage(results);
} else {
  const pairs = Number(process.argv[2] || 4); // 4 pairs = 8 games/matchup = 288 games
  const num_workers = 4;
  const max_rounds = 32;

  const jobs = [];
  let seed = 40000;
  for (let i = 0; i < ROSTER.length; i += 1) {
    for (let j = i + 1; j < ROSTER.length; j += 1) {
      for (let p = 0; p < pairs; p += 1) {
        jobs.push({ p1: ROSTER[i].id, p2: ROSTER[j].id, seed });
        jobs.push({ p1: ROSTER[j].id, p2: ROSTER[i].id, seed });
        seed += 1;
      }
    }
  }

  // Sort heavier matchups first (interleaved round-robin across workers for balanced load)
  const buckets = Array.from({ length: num_workers }, () => []);
  jobs.forEach((job, idx) => buckets[idx % num_workers].push(job));

  const t0 = performance.now();
  Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          const w = new Worker(__filename, { workerData: { jobs: chunk, max_rounds } });
          w.on('message', resolve);
          w.on('error', reject);
        })
    )
  ).then((batches) => {
    const matches = batches.flat();
    const elapsed_sec = Number(((performance.now() - t0) / 1000).toFixed(2));
    const agent_ids = ROSTER.map((r) => r.id);
    const ratings = compute_ratings(agent_ids, matches);
    const report = format_markdown_report({
      elapsed_sec,
      total_matches: matches.length,
      time_budget_ms: '100-2000',
      workers: num_workers * 4,
      ...ratings,
    });
    console.log(report);
  });
}
