'use strict';

/**
 * Experimento 1 — Laboratório de Cenários Pré-Fabricados ("Puzzles Táticos" fora do Turno 0)
 *
 * Testa a hipótese do usuário: fabricar cenários prontos de alto valor tático
 * (Pinça/Cerco, Crossfire contra Nave Rápida, Punição na Parede, Corredor de Asteroides C1,
 * Armadilha de Buraco Negro C2, Combo EMP+Burst, Emboscada Cloak, Conversão 2v1)
 * para diagnosticar onde v5-pure, v7-pure, v5-100ms e v7-100ms acertam ou falham.
 */

const { BattleEngine, WEAPONS, ARENA, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function make_custom_engine({ cenario = 0, seed = 1, t1_ships, t2_ships, asteroids = null, black_hole = null }) {
  const rng = mulberry32(seed);
  const scenario = generate_scenario(cenario, rng);
  if (asteroids) scenario.asteroids = asteroids;
  if (black_hole) scenario.black_hole = black_hole;

  const eng = new BattleEngine({
    team1_choices: {
      equipe: 1, raca: 1, scenario,
      ships: t1_ships.map((s) => ({ model: s.model, arma1: s.arma1, arma2: s.arma2 })),
    },
    team2_choices: {
      equipe: 2, raca: 2, scenario,
      ships: t2_ships.map((s) => ({ model: s.model, arma1: s.arma1, arma2: s.arma2 })),
    },
    version: 'v2',
  });

  // Override exact positions, HP, states!
  const applySpec = (specs, baseId) => {
    for (let i = 0; i < 3; i += 1) {
      const sh = eng.ships.get(baseId + i);
      const sp = specs[i];
      if (!sp || sp.dead) {
        sh.alive = false;
        sh.hp = 0;
        continue;
      }
      sh.alive = true;
      sh.x = sp.x;
      sh.y = sp.y;
      sh.prev_x = sp.prev_x !== undefined ? sp.prev_x : sp.x;
      sh.prev_y = sp.prev_y !== undefined ? sp.prev_y : sp.y;
      sh.prev_dx = sp.x - sh.prev_x;
      sh.prev_dy = sp.y - sh.prev_y;
      if (sp.hp !== undefined) sh.hp = sp.hp;
      if (sp.disabled) sh.disabled = true;
      if (sp.cloaked) { sh.cloaked = true; sh.can_cloak = false; }
    }
  };
  applySpec(t1_ships, 1);
  applySpec(t2_ships, 4);
  eng.round = 5;
  return eng;
}

const PUZZLES = [
  {
    name: '1. Pincer Kill (3v1 Fast M1 @ center)',
    goal: '3 naves devem cercar e abater 1 Model 1 rápida (400 HP) no centro sem deixá-la fugir',
    build: () => make_custom_engine({
      cenario: 0, seed: 101,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 200, y: 150, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 200, y: 400, hp: 800 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 480, y: 270, hp: 800 },
      ],
      t2_ships: [
        { model: 1, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.LASER, x: 350, y: 275, hp: 400 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
    }),
  },
  {
    name: '2. Wall-Pin Trap (3v2 Enemy at wall)',
    goal: '2 inimigos encurralados na borda direita — punir com burst/granada sem recuar',
    build: () => make_custom_engine({
      cenario: 0, seed: 102,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 420, y: 180, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 400, y: 310, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 460, y: 430, hp: 700 },
      ],
      t2_ships: [
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 635, y: 240, hp: 650 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 640, y: 330, hp: 650 },
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, dead: true },
      ],
    }),
  },
  {
    name: '3. Escape From Wall (2v3 Disadvantage)',
    goal: 'Time 1 encurralado na parede esquerda em desvantagem (2v3) — sobreviver / virar',
    build: () => make_custom_engine({
      cenario: 0, seed: 103,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 65, y: 210, hp: 550 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 70, y: 330, hp: 750 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, dead: true },
      ],
      t2_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 260, y: 150, hp: 450 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 290, y: 280, hp: 500 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 250, y: 410, hp: 500 },
      ],
    }),
  },
  {
    name: '4. C1 Asteroid Peek (LoS Blocked)',
    goal: 'Asteroides no meio — abrir ângulo/flanco (ou usar Laser/Granada) sem atirar na pedra',
    build: () => make_custom_engine({
      cenario: 1, seed: 104,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.LASER,   x: 150, y: 170, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 160, y: 280, hp: 800 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 150, y: 390, hp: 800 },
      ],
      t2_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 540, y: 170, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 530, y: 280, hp: 800 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 540, y: 390, hp: 800 },
      ],
    }),
  },
  {
    name: '5. C2 Black Hole Duel (2v2 near BH)',
    goal: 'Combate colado ao Buraco Negro — usar posicionamento/teleporte sem suicídio',
    build: () => make_custom_engine({
      cenario: 2, seed: 105,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TRIPLE_TORPEDO, arma2: WEAPONS.TORPEDO, x: 240, y: 220, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE,        x: 240, y: 340, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
      t2_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 460, y: 220, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 460, y: 340, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, dead: true },
      ],
    }),
  },
  {
    name: '6. EMP + Burst Combo (3v3 Asymmetric)',
    goal: 'Time 1 tem EMP + 2 Torpedo/Granada contra 3 tanques M4 — usar EMP para travar e abater',
    build: () => make_custom_engine({
      cenario: 0, seed: 106,
      t1_ships: [
        { model: 2, arma1: WEAPONS.EMP,     arma2: WEAPONS.TORPEDO, x: 230, y: 270, hp: 600 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 180, y: 160, hp: 850 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 180, y: 390, hp: 850 },
      ],
      t2_ships: [
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 460, y: 170, hp: 850 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 480, y: 280, hp: 850 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 460, y: 390, hp: 850 },
      ],
    }),
  },
  {
    name: '7. Cloak Ambush (2v2 Hidden Enemy)',
    goal: 'Inimigo está invisível (cloaked) — lidar com incerteza sem desperdiçar 2 tiros no vazio',
    build: () => make_custom_engine({
      cenario: 0, seed: 107,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 200, y: 200, hp: 650 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD,  x: 200, y: 350, hp: 750 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, dead: true },
      ],
      t2_ships: [
        { model: 2, arma1: WEAPONS.CLOAK,   arma2: WEAPONS.TORPEDO, x: 420, y: 160, prev_x: 500, prev_y: 260, hp: 550, cloaked: true },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 490, y: 340, hp: 700 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
    }),
  },
  {
    name: '8. Equal 2v2 Center Clash (Pure Skill)',
    goal: '2v2 simétrico no centro aberto (zero vantagem inicial) — quem converte melhor',
    build: () => make_custom_engine({
      cenario: 0, seed: 108,
      t1_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.LASER,   x: 250, y: 200, hp: 650 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 250, y: 350, hp: 800 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
      t2_ships: [
        { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.LASER,   x: 450, y: 200, hp: 650 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE, x: 450, y: 350, hp: 800 },
        { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD, dead: true },
      ],
    }),
  },
];

function eval_puzzle(puzzle, agentA, agentB, budgetA, budgetB, reps = 6) {
  let winsA = 0, draws = 0, lossesA = 0, sumRounds = 0, dmg1stTurn = 0, specialUsed = 0;
  for (let r = 0; r < reps; r += 1) {
    const eng = puzzle.build();
    const preOppHp = [...eng.ships.values()].filter((s) => s.team === 2 && s.alive).reduce((a, s) => a + s.hp, 0);
    let turns = 0;
    for (let t = 1; t <= 22 && !eng.outcome; t += 1) {
      const m1 = agentA.plan_turn(eng, 1, { time_budget_ms: budgetA, seed: 1000 + r * 97 + t * 2 + 1 });
      const m2 = agentB.plan_turn(eng, 2, { time_budget_ms: budgetB, seed: 1000 + r * 97 + t * 2 + 2 });
      if (t === 1) {
        for (const m of m1) {
          if ([WEAPONS.EMP, WEAPONS.LASER, WEAPONS.TRIPLE_TORPEDO, WEAPONS.SHIELD, WEAPONS.GRENADE].includes(m.arma)) {
            specialUsed += 1;
          }
        }
      }
      eng.resolve_turn(m1, m2);
      if (t === 1) {
        const postOppHp = [...eng.ships.values()].filter((s) => s.team === 2 && s.alive).reduce((a, s) => a + s.hp, 0);
        dmg1stTurn += Math.max(0, preOppHp - postOppHp);
      }
      turns += 1;
    }
    sumRounds += turns;
    if (eng.outcome === 'team1' || eng.outcome === 'team1_win') winsA += 1;
    else if (eng.outcome === 'team2' || eng.outcome === 'team2_win') lossesA += 1;
    else draws += 1;
  }
  const wr = ((winsA + 0.5 * draws) / reps * 100).toFixed(0);
  return {
    wr: `${wr}%`,
    rec: `${winsA}-${draws}-${lossesA}`,
    avgR: (sumRounds / reps).toFixed(1),
    t1Dmg: (dmg1stTurn / reps).toFixed(0),
    spec: (specialUsed / reps).toFixed(1),
  };
}

function main() {
  const opp = create_agent('alphastar-h2', { threads: 1 }); // Strong 100ms opponent defender!
  const testers = [
    ['v5-pure',  create_agent('alphastar-pure'), 50],
    ['v7-pure',  create_agent('thornet-v7-pure'), 50],
    ['v5-100ms', create_agent('alphastar-h2', { threads: 1 }), 100],
    ['v7-100ms', create_agent('thornet-v7-h2', { threads: 1 }), 100],
  ];

  console.log('=== LABORATÓRIO DE CENÁRIOS PRÉ-FABRICADOS (vs defensor alphastar-h2 @ 100ms, 6 reps/puzzle) ===\n');
  for (const p of PUZZLES) {
    console.log(`--- ${p.name} ---`);
    for (const [name, ag, b] of testers) {
      const res = eval_puzzle(p, ag, opp, b, 100, 6);
      console.log(
        `  ${name.padEnd(10)} | WR=${res.wr.padStart(4)} (${res.rec}) | T1_Dmg=${res.t1Dmg.padStart(4)} HP | SpecT1=${res.spec} | avgR=${res.avgR}`
      );
    }
  }
}

main();
