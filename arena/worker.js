'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { create_agent } = require('../agents/registry.js');
const { run_match } = require('./match.js');

(async () => {
  const { jobs, time_budget_ms, max_rounds } = workerData;
  const cache = new Map();
  const get = (id) => {
    if (!cache.has(id)) cache.set(id, create_agent(id));
    return cache.get(id);
  };

  const results = [];
  for (const job of jobs) {
    const a1 = get(job.p1);
    const a2 = get(job.p2);
    const res = await run_match(a1, a2, {
      seed: job.seed,
      time_budget_ms,
      max_rounds,
    });
    results.push(res);
  }
  parentPort.postMessage(results);
})().catch((err) => {
  parentPort.postMessage({ error: err.stack || err.message });
});
