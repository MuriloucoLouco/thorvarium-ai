'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { BattleEngine, WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { is_native_available, alphastar_forward_native } = require('../../engine/native/index.js');
const { load_alphastar_net, encode_obs_12x16, decode_alphastar_plan } = require('../rl/alphastar_net.js');
const { solve_nash_regret_matching } = require('../search/tactical_eval.js');
const { DEFAULT_LOADOUTS_MODEL_PATH } = require('./loadout_coevo.js');

const CANDIDATE_LOADOUTS = [
  // 0: Classic AlphaStar Open Space (M3/M4/M4 Torp+Gren/Shield)
  {
    name: 'S0_M344_TorpGrenShield',
    cenario: 0,
    ships: [
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  // 1: AlphaStar EMP Rush Open Space
  {
    name: 'S0_EMP_M234',
    cenario: 0,
    ships: [
      { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  // 2: AlphaStar Cloak Torp Open Space
  {
    name: 'S0_Cloak_M234',
    cenario: 0,
    ships: [
      { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
  // 3: Heavy 3x M4 Torp+Grenade Open Space (3000 HP + max DPS)
  {
    name: 'S0_3xM4_TorpGren',
    cenario: 0,
    ships: [
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  // 4: Ultra-Tank 3x M5 Torp+Grenade Open Space (3600 HP + 300dmg burst)
  {
    name: 'S0_3xM5_TorpGren',
    cenario: 0,
    ships: [
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
  // 5: Hybrid Tank-Speed M5+M4+M4 Torp+Gren Open Space (3200 HP)
  {
    name: 'S0_M544_TorpGrenShield',
    cenario: 0,
    ships: [
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  // 6: Asteroids 3x M5 Laser+Grenade (Human Meta)
  {
    name: 'S1_3xM5_LaserGren',
    cenario: 1,
    ships: [
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    ],
  },
  // 7: Asteroids 3x M5 Torp+Grenade (3600 HP)
  {
    name: 'S1_3xM5_TorpGren',
    cenario: 1,
    ships: [
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
  // 8: Asteroids M4/M4/M4 Torp+Gren (3000 HP)
  {
    name: 'S1_3xM4_TorpGren',
    cenario: 1,
    ships: [
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
  // 9: Asteroids M5+M4+M3 Torp+Gren
  {
    name: 'S1_M543_TorpGren',
    cenario: 1,
    ships: [
      { model: 5, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    ],
  },
];

function play_fast_alphastar_match(l1, l2, net, seed) {
  const rng = mulberry32(seed);
  const sc = generate_scenario(l1.cenario, rng);
  const eng = new BattleEngine();
  eng.set_choices(1, { equipe: 1, raca: 1, scenario: sc, ships: l1.ships.map((s) => ({ ...s })) });
  eng.set_choices(2, { equipe: 2, raca: 2, scenario: sc, ships: l2.ships.map((s) => ({ ...s })) });

  const use_cpp = is_native_available() && net.raw_weights;
  for (let t = 0; t < 28 && !eng.outcome; t += 1) {
    const f1 = use_cpp ? alphastar_forward_native(eng, net.raw_weights, 1) : net.forward(encode_obs_12x16(eng, 1));
    const f2 = use_cpp ? alphastar_forward_native(eng, net.raw_weights, 2) : net.forward(encode_obs_12x16(eng, 2));
    // Slight temperature 0.25 so identical loadouts don't mirror deterministically
    const m1 = decode_alphastar_plan(eng, 1, f1, { temp: 0.25, rng });
    const m2 = decode_alphastar_plan(eng, 2, f2, { temp: 0.25, rng });
    eng.resolve_turn(m1, m2);
  }
  if (eng.outcome === 'team1') return 1.0;
  if (eng.outcome === 'team2') return 0.0;
  return 0.5;
}

function solve_loadout_nash({ pairs_per_matchup = 6, out_path = DEFAULT_LOADOUTS_MODEL_PATH } = {}) {
  const net = load_alphastar_net();
  const n = CANDIDATE_LOADOUTS.length;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0.5));
  const t0 = performance.now();
  let games = 0;

  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      let score_i = 0;
      for (let p = 0; p < pairs_per_matchup; p += 1) {
        const s1 = 10000 + i * 313 + j * 97 + p * 17;
        score_i += play_fast_alphastar_match(CANDIDATE_LOADOUTS[i], CANDIDATE_LOADOUTS[j], net, s1);
        score_i += 1.0 - play_fast_alphastar_match(CANDIDATE_LOADOUTS[j], CANDIDATE_LOADOUTS[i], net, s1 + 7919);
        games += 2;
      }
      const wr = score_i / (pairs_per_matchup * 2);
      mat[i][j] = wr;
      mat[j][i] = 1.0 - wr;
    }
  }

  const avg_wr = mat.map((row, i) => ({
    idx: i,
    name: CANDIDATE_LOADOUTS[i].name,
    wr: (row.reduce((a, b) => a + b, 0) - 0.5) / (n - 1),
  }));
  const { row_strategy } = solve_nash_regret_matching(mat, 4000);
  const elapsed = (performance.now() - t0) / 1000;

  console.log(`\n=== Nash Loadout Tournament (${games} games in ${elapsed.toFixed(2)}s) ===`);
  const ranked = avg_wr
    .map((x) => ({ ...x, nash: row_strategy[x.idx] }))
    .sort((a, b) => b.nash - a.nash || b.wr - a.wr);
  for (const r of ranked) {
    console.log(
      `  ${r.name.padEnd(26)} avgWR=${(r.wr * 100).toFixed(1)}%  Nash=${(r.nash * 100).toFixed(1)}%`
    );
  }

  // Keep top-5 loadouts with non-trivial Nash or top winrate
  const top = ranked.slice(0, 5);
  const pool = top.map((r) => ({
    cenario: CANDIDATE_LOADOUTS[r.idx].cenario,
    ships: CANDIDATE_LOADOUTS[r.idx].ships,
  }));
  const sub_mat = top.map((ri) => top.map((rj) => mat[ri.idx][rj.idx]));
  const sub_nash = solve_nash_regret_matching(sub_mat, 4000).row_strategy;

  const out = {
    algorithm: 'alphastar-cpp-nash-loadouts',
    engine_version: 'v2',
    games_played: games,
    elapsed_sec: +elapsed.toFixed(2),
    pool,
    nash_probs: sub_nash.map((p) => +p.toFixed(4)),
    winrate_matrix: sub_mat.map((row) => row.map((v) => +v.toFixed(4))),
  };
  fs.mkdirSync(path.dirname(out_path), { recursive: true });
  fs.writeFileSync(out_path, JSON.stringify(out, null, 2));
  console.log(`\nSaved Nash loadouts to ${out_path}`);
  return out;
}

if (require.main === module) {
  solve_loadout_nash({ pairs_per_matchup: 8 });
}

module.exports = { CANDIDATE_LOADOUTS, solve_loadout_nash };
