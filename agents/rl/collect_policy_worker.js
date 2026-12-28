'use strict';

const { parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, sanitize_moves, mulberry32 } = require('../../engine/js/index.js');
const { extract_ship_policy_features, encode_ship_action_target } = require('./policy_features.js');
const { create_agent } = require('../registry.js');

async function run() {
  const { seeds, time_budget_ms } = workerData;
  const g1 = create_agent('nnue-v2-native');
  const g2 = create_agent('rhea-do-native');
  const g3 = create_agent('nnue-v3-native');
  const pool = [g1, g2, g3];

  const rows = [];
  for (let i = 0; i < seeds.length; i += 1) {
    const s = seeds[i];
    const rng = mulberry32(s);
    const a1 = pool[i % pool.length];
    const a2 = pool[(i + 1) % pool.length];

    const c1 = await a1.choose_loadout({ equipe: 1, seed: s * 31 + 1, time_budget_ms, rng });
    const c2 = await a2.choose_loadout({ equipe: 2, seed: s * 31 + 2, time_budget_ms, rng });
    const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });

    for (let r = 1; r <= 32 && !eng.outcome; r += 1) {
      const m1 = sanitize_moves(eng, 1, await a1.plan_turn(eng, 1, { time_budget_ms, seed: s * 100 + r * 2 }));
      const m2 = sanitize_moves(eng, 2, await a2.plan_turn(eng, 2, { time_budget_ms, seed: s * 100 + r * 2 + 1 }));

      for (const mv of [...m1, ...m2]) {
        const ship = eng.ships.get(mv.ship_id);
        if (!ship || !ship.alive || ship.disabled) continue;
        const feat = extract_ship_policy_features(eng, ship);
        const tgt = encode_ship_action_target(ship, mv);
        rows.push({
          x: Array.from(feat, (v) => Math.round(v * 10000) / 10000),
          c: tgt.cont.map((v) => Math.round(v * 10000) / 10000),
          w: tgt.slot,
        });
      }

      eng.resolve_turn(m1, m2);
    }
  }
  parentPort.postMessage(rows);
}

run().catch((err) => {
  parentPort.postMessage({ error: err.stack || err.message });
  process.exit(1);
});
