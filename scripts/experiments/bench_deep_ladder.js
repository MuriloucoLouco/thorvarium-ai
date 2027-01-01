'use strict';

const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32 } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function elo_diff_from_wr(wr) {
  const p = Math.min(0.995, Math.max(0.005, wr));
  return -400 * Math.log10(1 / p - 1);
}

if (!isMainThread) {
  const { jobs, threads, max_rounds } = workerData;
  const a1 = create_agent('alphastar-h2', { threads });
  const a2 = create_agent('alphastar-h2', { threads });

  for (const job of jobs) {
    const rng = mulberry32(job.seed);
    const eng = new BattleEngine();
    eng.set_choices(1, a1.choose_loadout({ equipe: 1, seed: job.seed * 3 + 1, rng }));
    eng.set_choices(2, a2.choose_loadout({ equipe: 2, seed: job.seed * 3 + 2, rng }));

    let ms_hi = 0;
    let ms_lo = 0;
    let turns = 0;

    for (let t = 0; t < max_rounds && !eng.outcome; t += 1) {
      const b1 = job.swap === 0 ? job.hi_ms : job.lo_ms;
      const b2 = job.swap === 0 ? job.lo_ms : job.hi_ms;

      const t0 = performance.now();
      const m1 = a1.plan_turn(eng, 1, { time_budget_ms: b1, seed: job.seed * 97 + t * 2 + 1, rng });
      const d1 = performance.now() - t0;

      const t1 = performance.now();
      const m2 = a2.plan_turn(eng, 2, { time_budget_ms: b2, seed: job.seed * 97 + t * 2 + 2, rng });
      const d2 = performance.now() - t1;

      if (job.swap === 0) {
        ms_hi += d1;
        ms_lo += d2;
      } else {
        ms_lo += d1;
        ms_hi += d2;
      }
      eng.resolve_turn(m1, m2);
      turns += 1;
    }

    const hi_won = (job.swap === 0 && eng.outcome === 'team1') || (job.swap === 1 && eng.outcome === 'team2');
    const lo_won = (job.swap === 0 && eng.outcome === 'team2') || (job.swap === 1 && eng.outcome === 'team1');
    const res = hi_won ? 'hi' : lo_won ? 'lo' : 'draw';
    parentPort.postMessage({ rung: job.rung, res, turns, ms_hi, ms_lo });
  }
} else {
  const RUNGS = [
    { name: '5s  vs 2s ', hi_ms: 5000, lo_ms: 2000 },
    { name: '10s vs 5s ', hi_ms: 10000, lo_ms: 5000 },
    { name: '20s vs 10s', hi_ms: 20000, lo_ms: 10000 },
  ];
  const PAIRS_PER_RUNG = 4; // 8 mirrored games per rung = 24 games total
  const NUM_WORKERS = 4;
  const THREADS = 4;
  const MAX_ROUNDS = 28;

  const jobs = [];
  let seed = 88000;
  RUNGS.forEach((r, rung) => {
    for (let p = 0; p < PAIRS_PER_RUNG; p += 1) {
      jobs.push({ rung, hi_ms: r.hi_ms, lo_ms: r.lo_ms, swap: 0, seed });
      jobs.push({ rung, hi_ms: r.hi_ms, lo_ms: r.lo_ms, swap: 1, seed });
      seed += 1;
    }
  });

  // Interleave heavy and light jobs across the 4 workers so all 4 finish together
  const buckets = Array.from({ length: NUM_WORKERS }, () => []);
  jobs.forEach((j, idx) => buckets[idx % NUM_WORKERS].push(j));

  const stats = RUNGS.map((r) => ({ ...r, w: 0, d: 0, l: 0, turns: 0, ms_hi: 0, ms_lo: 0 }));
  const t0 = performance.now();
  let done = 0;

  Promise.all(
    buckets.map(
      (chunk) =>
        new Promise((resolve, reject) => {
          const w = new Worker(__filename, {
            workerData: { jobs: chunk, threads: THREADS, max_rounds: MAX_ROUNDS },
          });
          w.on('message', (msg) => {
            const st = stats[msg.rung];
            if (msg.res === 'hi') st.w += 1;
            else if (msg.res === 'lo') st.l += 1;
            else st.d += 1;
            st.turns += msg.turns;
            st.ms_hi += msg.ms_hi;
            st.ms_lo += msg.ms_lo;
            done += 1;
            const elapsed = ((performance.now() - t0) / 1000).toFixed(0);
            console.log(`[${done}/${jobs.length} | ${elapsed}s] ${st.name}: ${msg.res.toUpperCase()} (${msg.turns}r, hi=${(msg.ms_hi / msg.turns).toFixed(0)}ms, lo=${(msg.ms_lo / msg.turns).toFixed(0)}ms)`);
          });
          w.on('error', reject);
          w.on('exit', (code) => {
            if (code !== 0) reject(new Error(`Worker exited with ${code}`));
            else resolve();
          });
        })
    )
  ).then(() => {
    const total_sec = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(`\n=== Deep-Think Scaling Ladder (24 games | 4 workers x 4 threads | ${total_sec}s) ===`);
    console.log('| Degrau | Placar (V-E-D) | Winrate | ΔElo estimado | Tempo real (alto vs baixo) |');
    console.log('| :--- | :---: | ---: | ---: | :--- |');
    let cum_elo = 0;
    for (const st of stats) {
      const tot = st.w + st.d + st.l;
      const wr = (st.w + 0.5 * st.d) / Math.max(1, tot);
      const d_elo = elo_diff_from_wr(wr);
      cum_elo += d_elo;
      const hi_avg = (st.ms_hi / Math.max(1, st.turns) / 1000).toFixed(2);
      const lo_avg = (st.ms_lo / Math.max(1, st.turns) / 1000).toFixed(2);
      console.log(
        `| \`${st.name}\` | ${st.w}V-${st.d}E-${st.l}D | ${(wr * 100).toFixed(1)}% | ${d_elo >= 0 ? '+' : ''}${d_elo.toFixed(0)} Elo | ${hi_avg}s vs ${lo_avg}s |`
      );
    }
    console.log(`\nGanho acumulado estimado de 2s -> 20s: ${cum_elo >= 0 ? '+' : ''}${cum_elo.toFixed(0)} Elo`);
  });
}
