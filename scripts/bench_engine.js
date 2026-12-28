'use strict';

const { BattleEngine, mulberry32 } = require('../engine/js/index.js');
const { create_legacy_agent } = require('../agents/baselines/index.js');

const N = Number.parseInt(process.argv[2] || '300', 10);
const a1 = create_legacy_agent('dificil');
const a2 = create_legacy_agent('dificil');
const rng = mulberry32(12345);

let turns = 0;
const t0 = performance.now();
for (let i = 0; i < N; i += 1) {
  const c1 = a1.choose_loadout({ equipe: 1, rng });
  const c2 = a2.choose_loadout({ equipe: 2, rng });
  const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });
  while (!eng.outcome && eng.round <= 40) {
    const m1 = a1.plan_turn(eng, 1, { rng });
    const m2 = a2.plan_turn(eng, 2, { rng });
    eng.resolve_turn(m1, m2);
    turns += 1;
  }
}
const dt = (performance.now() - t0) / 1000;
const rss_mb = (process.memoryUsage().rss / (1024 * 1024)).toFixed(1);
console.log(
  JSON.stringify(
    {
      battles: N,
      turns,
      seconds: Number(dt.toFixed(3)),
      battles_per_sec_1t: Number((N / dt).toFixed(1)),
      turns_per_sec_1t: Number((turns / dt).toFixed(1)),
      rss_mb: Number(rss_mb),
    },
    null,
    2
  )
);
