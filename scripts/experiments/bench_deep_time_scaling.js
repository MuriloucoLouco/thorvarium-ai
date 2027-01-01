'use strict';

/**
 * Deep time-scaling benchmark comparing ThorNet v7, v8, and v9 at 500ms, 2000ms (2s), and 5000ms (5s).
 * Runs mirrored pairs across C0/C1/C2 in a connected graph (within-tier round-robin + vertical scaling
 * links 500ms <-> 2s <-> 5s), computes Bradley-Terry MLE + Glicko-2 anchored to v7-500ms = 2995
 * (matching results/bench_v9_ladder.md), and saves results/bench_v9_time_scaling.md.
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');
const { compute_ratings } = require('../../arena/rating.js');

const ROOT_DIR = path.join(__dirname, '..', '..');

const ROSTER = [
  { id: 'v9-5s',    agent: 'thornet-v9-h2', budget: 5000 },
  { id: 'v8-5s',    agent: 'thornet-v8-h2', budget: 5000 },
  { id: 'v7-5s',    agent: 'thornet-v7-h2', budget: 5000 },
  { id: 'v9-2s',    agent: 'thornet-v9-h2', budget: 2000 },
  { id: 'v8-2s',    agent: 'thornet-v8-h2', budget: 2000 },
  { id: 'v7-2s',    agent: 'thornet-v7-h2', budget: 2000 },
  { id: 'v9-500ms', agent: 'thornet-v9-h2', budget: 500 },
  { id: 'v8-500ms', agent: 'thornet-v8-h2', budget: 500 },
  { id: 'v7-500ms', agent: 'thornet-v7-h2', budget: 500 },
];
const BY_ID = Object.fromEntries(ROSTER.map((r) => [r.id, r]));

function elo_d(wr) {
  if (wr >= 0.999) return '>+600';
  if (wr <= 0.001) return '<-600';
  const d = Math.round(-400 * Math.log10(1 / wr - 1));
  return `${d >= 0 ? '+' : ''}${d}`;
}

function summarize(a_id, b_id, matches) {
  let w = 0, d = 0, l = 0, rounds = 0;
  const byCen = [{ w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }, { w: 0, d: 0, l: 0 }];
  for (const m of matches) {
    rounds += m.rounds;
    const res = m.p1 === a_id
      ? (m.winner === 'team1' ? 1 : m.winner === 'team2' ? -1 : 0)
      : (m.winner === 'team2' ? 1 : m.winner === 'team1' ? -1 : 0);
    if (res > 0) { w += 1; byCen[m.cenario].w += 1; }
    else if (res < 0) { l += 1; byCen[m.cenario].l += 1; }
    else { d += 1; byCen[m.cenario].d += 1; }
  }
  const n = matches.length;
  const wr = n > 0 ? (w + 0.5 * d) / n : 0.5;
  const cen = byCen.map((c, idx) => {
    const cn = c.w + c.d + c.l;
    return `C${idx}:${cn > 0 ? Math.round(((c.w + 0.5 * c.d) / cn) * 100) : 0}%`;
  }).join(' ');
  return { w, d, l, n, wr, delta: elo_d(wr), avg_r: n > 0 ? (rounds / n).toFixed(1) : '0.0', cen };
}

if (!isMainThread) {
  const { jobs, max_rounds } = workerData;
  const cache = new Map();
  const get = (id) => {
    if (!cache.has(id)) cache.set(id, create_agent(BY_ID[id].agent, { threads: 1 }));
    return cache.get(id);
  };
  const out = [];
  for (const job of jobs) {
    const a1 = get(job.p1);
    const a2 = get(job.p2);
    const rng = mulberry32(job.seed);
    const scenario = generate_scenario(job.cenario, rng);
    const l1 = a1.choose_loadout({ equipe: 1, seed: job.seed * 13 + 1, rng });
    const l2 = a2.choose_loadout({ equipe: 2, seed: job.seed * 13 + 2, rng });
    const eng = new BattleEngine({
      team1_choices: { ...l1, equipe: 1, scenario },
      team2_choices: { ...l2, equipe: 2, scenario },
      version: 'v2',
    });
    let t1_ms = 0, t2_ms = 0, turns = 0;
    for (let r = 1; r <= max_rounds && !eng.outcome; r += 1) {
      const s1 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: BY_ID[job.p1].budget, seed: job.seed * 97 + r * 2 + 1 });
      t1_ms += performance.now() - s1;
      const s2 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: BY_ID[job.p2].budget, seed: job.seed * 97 + r * 2 + 2 });
      t2_ms += performance.now() - s2;
      eng.resolve_turn(m1, m2);
      turns += 1;
    }
    let winner = 'draw';
    if (eng.outcome === 'team1' || eng.outcome === 'team1_win') winner = 'team1';
    else if (eng.outcome === 'team2' || eng.outcome === 'team2_win') winner = 'team2';
    out.push({
      tag: job.tag,
      p1: job.p1,
      p2: job.p2,
      winner,
      rounds: turns,
      cenario: job.cenario,
      p1_ms: turns > 0 ? t1_ms / turns : 0,
      p2_ms: turns > 0 ? t2_ms / turns : 0,
    });
  }
  parentPort.postMessage(out);
} else {
  async function main() {
    const t0 = performance.now();
    const workers = Math.min(4, os.cpus().length);
    const max_rounds = 32;

    const specs = [
      // 500ms round-robin (24g each = 72g)
      ['500ms: v9 vs v8', 'v9-500ms', 'v8-500ms', 12],
      ['500ms: v9 vs v7', 'v9-500ms', 'v7-500ms', 12],
      ['500ms: v8 vs v7', 'v8-500ms', 'v7-500ms', 12],
      // 2s round-robin (12g each = 36g)
      ['2s: v9 vs v8', 'v9-2s', 'v8-2s', 6],
      ['2s: v9 vs v7', 'v9-2s', 'v7-2s', 6],
      ['2s: v8 vs v7', 'v8-2s', 'v7-2s', 6],
      // 5s round-robin (8g each = 24g)
      ['5s: v9 vs v8', 'v9-5s', 'v8-5s', 4],
      ['5s: v9 vs v7', 'v9-5s', 'v7-5s', 4],
      ['5s: v8 vs v7', 'v8-5s', 'v7-5s', 4],
      // Vertical scaling links: 2s vs 500ms (8g each = 24g)
      ['scale: v9-2s vs v9-500ms', 'v9-2s', 'v9-500ms', 4],
      ['scale: v8-2s vs v8-500ms', 'v8-2s', 'v8-500ms', 4],
      ['scale: v7-2s vs v7-500ms', 'v7-2s', 'v7-500ms', 4],
      // Vertical scaling links: 5s vs 2s (6g each = 18g)
      ['scale: v9-5s vs v9-2s', 'v9-5s', 'v9-2s', 3],
      ['scale: v8-5s vs v8-2s', 'v8-5s', 'v8-2s', 3],
      ['scale: v7-5s vs v7-2s', 'v7-5s', 'v7-2s', 3],
    ];

    const jobs = [];
    let sid = 8000;
    for (const [tag, a, b, nPairs] of specs) {
      for (let i = 0; i < nPairs; i += 1) {
        const cenario = i % 3;
        const seed = sid++;
        jobs.push({ tag, p1: a, p2: b, cenario, seed });
        jobs.push({ tag, p1: b, p2: a, cenario, seed });
      }
    }

    const buckets = Array.from({ length: workers }, () => []);
    jobs.forEach((j, idx) => buckets[idx % workers].push(j));
    const matches = (await Promise.all(buckets.map((bucket) => new Promise((resolve, reject) => {
      const w = new Worker(__filename, { workerData: { jobs: bucket, max_rounds } });
      w.on('message', resolve);
      w.on('error', reject);
    })))).flat();

    const ids = ROSTER.map((r) => r.id);
    const rated = compute_ratings(ids, matches, { anchor_name: 'v7-500ms', anchor_rating: 2995 });

    // Compute real ms/turn per agent
    const msSum = Object.fromEntries(ids.map((id) => [id, 0]));
    const msCnt = Object.fromEntries(ids.map((id) => [id, 0]));
    for (const m of matches) {
      msSum[m.p1] += m.p1_ms; msCnt[m.p1] += 1;
      msSum[m.p2] += m.p2_ms; msCnt[m.p2] += 1;
    }

    const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
    const lines = [
      `# Deep Search Time-Scaling Benchmark: v7 vs v8 vs v9 @ 500ms / 2s / 5s`,
      ``,
      `Total mirrored games: **${matches.length}** (${elapsed}s on ${workers} workers, anchored to \`v7-500ms = 2995\` from \`results/bench_v9_ladder.md\`).`,
      ``,
      `## 1. Connected Elo & Glicko-2 Ranking`,
      ``,
      `| # | Agent | Budget | Elo (BT-MLE) | Glicko-2 (±2RD) | W-D-L | Winrate | Avg Rounds | Real ms/turn |`,
      `| :-: | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |`,
      ...rated.leaderboard.map((r, i) => {
        const realMs = msCnt[r.name] > 0 ? (msSum[r.name] / msCnt[r.name]).toFixed(0) : '0';
        return `| ${i + 1} | ${r.name} | ${BY_ID[r.name].budget} ms | **${r.elo}** | ${r.glicko_rating} ± ${2 * r.glicko_rd} | ${r.wins}-${r.draws}-${r.losses} | ${(r.winrate * 100).toFixed(1)}% | ${r.avg_rounds.toFixed(1)} | ${realMs} ms |`;
      }),
      ``,
      `## 2. Pairwise Matchups (By Tier & Vertical Scaling)`,
      ``,
      `| Matchup | Games | W-D-L | Winrate | Elo Delta | Avg Rounds | C0 / C1 / C2 |`,
      `| :--- | ---: | :---: | ---: | ---: | ---: | :--- |`,
    ];

    for (const [tag, a, b] of specs) {
      const sub = matches.filter((m) => m.tag === tag);
      const s = summarize(a, b, sub);
      lines.push(`| ${tag} | ${s.n} | ${s.w}-${s.d}-${s.l} | ${(s.wr * 100).toFixed(1)}% | ${s.delta} | ${s.avg_r} | ${s.cen} |`);
    }

    const md = lines.join('\n') + '\n';
    const outPath = path.join(ROOT_DIR, 'results', 'bench_v9_time_scaling.md');
    fs.writeFileSync(outPath, md, 'utf8');
    console.log(md);
  }

  main().catch((err) => { console.error(err); process.exit(1); });
}
