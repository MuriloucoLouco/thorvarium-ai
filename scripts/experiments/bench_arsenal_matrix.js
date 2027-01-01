'use strict';

/**
 * Experimento 3 — Matriz de Arsenal & Composições por Cenário (C0 / C1 / C2)
 *
 * Testa 8 arquétipos distintos de loadout jogados pelo mesmo cérebro forte (v7-100ms)
 * contra o pool evoluído padrão (evolved_loadouts.json), separadamente em C0, C1 e C2,
 * para descobrir se o meta congelado em Torp+Gran está deixando +50..+150 Elo na mesa!
 */

const os = require('node:os');
const { performance } = require('node:perf_hooks');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, mulberry32, generate_scenario, WEAPONS } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

const ARCHETYPES = [
  {
    name: '1. Meta-TorpGran (3x M4/M3)',
    ships: [
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    name: '2. Laser-Sniper (M3/M4 Laser+Torp)',
    ships: [
      { model: 3, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO },
      { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.TORPEDO },
      { model: 4, arma1: WEAPONS.LASER, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    name: '3. Triple-Net (3x Triple+Gran)',
    ships: [
      { model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    name: '4. EMP-Lock (M2 EMP + 2x M4 Burst)',
    ships: [
      { model: 2, arma1: WEAPONS.EMP,     arma2: WEAPONS.TORPEDO },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
  {
    name: '5. Cloak-Flank (M2 Cloak + M3/M4)',
    ships: [
      { model: 2, arma1: WEAPONS.CLOAK,   arma2: WEAPONS.TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    name: '6. Hybrid-AllRange (Laser+Triple+EMP)',
    ships: [
      { model: 2, arma1: WEAPONS.EMP,            arma2: WEAPONS.LASER },
      { model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.LASER },
      { model: 4, arma1: WEAPONS.TORPEDO,        arma2: WEAPONS.GRENADE },
    ],
  },
  {
    name: '7. Heavy-Wall (3x M5 Gran+Shield)',
    ships: [
      { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.TORPEDO },
      { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.SHIELD },
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    name: '8. Speed-Pincer (2x M1 Laser + M3)',
    ships: [
      { model: 1, arma1: WEAPONS.LASER,   arma2: WEAPONS.TORPEDO },
      { model: 1, arma1: WEAPONS.LASER,   arma2: WEAPONS.TRIPLE_TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
];

function play_game(agent, shipsA, cen, seed, budget, swap) {
  const rng = mulberry32(seed);
  const scenario = generate_scenario(cen, rng);
  const defB = agent.choose_loadout({ equipe: swap ? 1 : 2, seed: seed * 13 + 2, rng });
  const lA = { equipe: swap ? 2 : 1, raca: 1, scenario, ships: shipsA.map((s) => ({ ...s })) };
  const lB = { ...defB, equipe: swap ? 1 : 2, scenario };
  const eng = new BattleEngine({
    team1_choices: swap ? lB : lA,
    team2_choices: swap ? lA : lB,
    version: 'v2',
  });
  for (let r = 1; r <= 30 && !eng.outcome; r += 1) {
    const m1 = agent.plan_turn(eng, 1, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 1 });
    const m2 = agent.plan_turn(eng, 2, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 2 });
    eng.resolve_turn(m1, m2);
  }
  const win1 = eng.outcome === 'team1' || eng.outcome === 'team1_win';
  const win2 = eng.outcome === 'team2' || eng.outcome === 'team2_win';
  if (!win1 && !win2) return 0;
  return swap ? (win2 ? 1 : -1) : (win1 ? 1 : -1);
}

if (!isMainThread) {
  const { jobs, budget } = workerData;
  const agent = create_agent('thornet-v7-h2', { threads: 1 });
  const out = [];
  for (const j of jobs) {
    const r1 = play_game(agent, ARCHETYPES[j.arch].ships, j.cen, j.seed, budget, false);
    const r2 = play_game(agent, ARCHETYPES[j.arch].ships, j.cen, j.seed, budget, true);
    out.push({ arch: j.arch, cen: j.cen, r1, r2 });
  }
  parentPort.postMessage(out);
} else {
  (async () => {
    const budget = 60; // Fast 60ms search per turn (~20s total across 4 workers)
    const pairsPerCen = 4; // 8 games/cen = 24 games/archetype = 192 games total
    const jobs = [];
    for (let a = 0; a < ARCHETYPES.length; a += 1) {
      for (let cen = 0; cen < 3; cen += 1) {
        for (let i = 0; i < pairsPerCen; i += 1) {
          jobs.push({ arch: a, cen, seed: 44000 + a * 1000 + cen * 100 + i * 17 });
        }
      }
    }
    const workers = Math.min(4, os.cpus().length);
    const buckets = Array.from({ length: workers }, () => []);
    jobs.forEach((j, idx) => buckets[idx % workers].push(j));

    const t0 = performance.now();
    const parts = await Promise.all(
      buckets.map((chunk) => new Promise((res, rej) => {
        const w = new Worker(__filename, { workerData: { jobs: chunk, budget } });
        w.on('message', res);
        w.on('error', rej);
      }))
    );
    const all = parts.flat();
    console.log(`\n=== MATRIZ DE ARSENAL POR CENÁRIO (v7-h2 @ ${budget}ms vs evolved_loadouts, ${all.length * 2} jogos em ${((performance.now() - t0) / 1000).toFixed(1)}s) ===\n`);
    console.log('| Arquétipo | Geral | C0 (Aberto) | C1 (Asteroides) | C2 (Buraco Negro) |');
    console.log('| :--- | :---: | :---: | :---: | :---: |');
    for (let a = 0; a < ARCHETYPES.length; a += 1) {
      const sub = all.filter((x) => x.arch === a);
      const calc = (arr) => {
        let w = 0, d = 0, l = 0;
        for (const x of arr) {
          for (const r of [x.r1, x.r2]) {
            if (r > 0) w += 1; else if (r < 0) l += 1; else d += 1;
          }
        }
        const n = w + d + l || 1;
        return `${((w + 0.5 * d) / n * 100).toFixed(0)}% (${w}-${d}-${l})`;
      };
      const tot = calc(sub);
      const c0 = calc(sub.filter((x) => x.cen === 0));
      const c1 = calc(sub.filter((x) => x.cen === 1));
      const c2 = calc(sub.filter((x) => x.cen === 2));
      console.log(`| ${ARCHETYPES[a].name.padEnd(37)} | ${tot.padEnd(11)} | ${c0.padEnd(11)} | ${c1.padEnd(15)} | ${c2.padEnd(17)} |`);
    }
  })();
}
