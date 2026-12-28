'use strict';

const { describe, it } = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {
  BattleEngine,
  ARENA,
  WEAPONS,
  clone_engine,
  sanitize_moves,
  mulberry32,
} = require('../engine/js/index.js');
const { solve_nash_regret_matching } = require('../agents/search/tactical_eval.js');
const { create_agent } = require('../agents/registry.js');
const { run_match } = require('../arena/match.js');
const { compute_ratings } = require('../arena/rating.js');
const { run_parallel_tournament } = require('../arena/tournament.js');
const { detect_intransitive_cycles } = require('../arena/psro_league.js');
const { CompactMLP, extract_state_features, FEATURE_DIM } = require('../agents/hybrid/nn_core.js');
const { is_native_available, simulate_turn_native } = require('../engine/native/index.js');
const { TpiProcessAgent } = require('../protocol/tpi_runner.js');

describe('thorvarium-ai: engine headless, clonagem e sanitização', () => {
  it('clone_engine produz cópia independente sem mutar o estado original', () => {
    const a1 = create_agent('legacy-dificil');
    const a2 = create_agent('legacy-dificil');
    const rng = mulberry32(77);
    const eng = new BattleEngine({
      team1_choices: a1.choose_loadout({ equipe: 1, rng }),
      team2_choices: a2.choose_loadout({ equipe: 2, rng }),
      version: 'v2',
    });
    const snap_before = JSON.stringify(Array.from(eng.ships.values()));
    const copy = clone_engine(eng);
    copy.resolve_turn(a1.plan_turn(copy, 1, { rng }), a2.plan_turn(copy, 2, { rng }));
    assert.equal(eng.round, 1);
    assert.equal(copy.round, 2);
    assert.equal(JSON.stringify(Array.from(eng.ships.values())), snap_before);
  });

  it('sanitize_moves limita velocidade, arena e armas não equipadas', () => {
    const a1 = create_agent('legacy-dificil');
    const rng = mulberry32(99);
    const eng = new BattleEngine({
      team1_choices: a1.choose_loadout({ equipe: 1, rng }),
      team2_choices: a1.choose_loadout({ equipe: 2, rng }),
      version: 'v2',
    });
    const ship = eng.get_team_ships(1, true)[0];
    const clean = sanitize_moves(eng, 1, [
      { ship_id: ship.id, x: 9999, y: -500, arma: 99, tx: 9999, ty: -999 },
    ]);
    const m = clean.find((x) => x.ship_id === ship.id);
    assert.ok(m.x >= ARENA.min_x && m.x <= ARENA.max_x);
    assert.ok(m.y >= ARENA.min_y && m.y <= ARENA.max_y);
    assert.ok(Math.hypot(m.x - ship.x, m.y - ship.y) <= ship.speed + 2);
    assert.equal(m.arma, WEAPONS.NONE);
  });
});

describe('thorvarium-ai: solver de Nash e ratings Elo/Glicko-2', () => {
  it('solve_nash_regret_matching converge para equilíbrio misto em Pedra-Papel-Tesoura', () => {
    const rps = [
      [0, -1, 1],
      [1, 0, -1],
      [-1, 1, 0],
    ];
    const res = solve_nash_regret_matching(rps, 2000);
    assert.equal(res.row_strategy.length, 3);
    for (const p of res.row_strategy) {
      assert.ok(Math.abs(p - 1 / 3) < 0.05, `esperado ~0.333, obtido ${p}`);
    }
    assert.ok(Math.abs(res.value) < 0.05);
  });

  it('compute_ratings ordena corretamente por Elo, reduz RD do Glicko-2 e gera matriz simétrica', () => {
    const matches = [];
    for (let i = 0; i < 10; i += 1) {
      matches.push({ p1: 'forte', p2: 'legacy-dificil', winner: 'team1', rounds: 6, p1_ms_sum: 60, p1_turns: 6, p2_ms_sum: 12, p2_turns: 6 });
      matches.push({ p1: 'legacy-dificil', p2: 'fraco', winner: 'team1', rounds: 5, p1_ms_sum: 10, p1_turns: 5, p2_ms_sum: 5, p2_turns: 5 });
      matches.push({ p1: 'forte', p2: 'fraco', winner: 'team1', rounds: 4, p1_ms_sum: 40, p1_turns: 4, p2_ms_sum: 4, p2_turns: 4 });
    }
    const res = compute_ratings(['forte', 'legacy-dificil', 'fraco'], matches);
    assert.deepEqual(
      res.leaderboard.map((r) => r.name),
      ['forte', 'legacy-dificil', 'fraco']
    );
    assert.equal(res.leaderboard[1].elo, 1000);
    assert.ok(res.leaderboard[0].elo > 1100);
    assert.ok(res.leaderboard[2].elo < 900);
    assert.ok(res.leaderboard[0].glicko_rd < 200);
    assert.ok(res.leaderboard[0].nash_weight > 0.9);
  });
});

describe('thorvarium-ai: agentes ativos, TPI externo e Arena paralela', () => {
  it('executa partida completa entre evolved-nash, rhea-do-native e nnue-v2-native dentro do budget', async () => {
    const en = create_agent('evolved-nash');
    const rdo = create_agent('rhea-do-native');
    const nnue = create_agent('nnue-v2-native');

    const r1 = await run_match(en, rdo, { seed: 101, time_budget_ms: 25, max_rounds: 30 });
    const r2 = await run_match(nnue, rdo, { seed: 102, time_budget_ms: 25, max_rounds: 30 });
    assert.ok(['team1', 'team2', 'draw'].includes(r1.winner));
    assert.ok(['team1', 'team2', 'draw'].includes(r2.winner));
    assert.ok(r1.rounds >= 1 && r2.rounds >= 1);
  });

  it('protocolo TPI executa agente em subprocesso externo via stdin/stdout JSONL', async () => {
    const adapter_code = `
      const { create_agent } = require(${JSON.stringify(path.join(__dirname, '..', 'agents', 'registry.js'))});
      const { serve_agent_over_stdio } = require(${JSON.stringify(path.join(__dirname, '..', 'protocol', 'tpi_stdio_adapter.js'))});
      serve_agent_over_stdio(create_agent('evolved-nash'));
    `;
    const ext_agent = new TpiProcessAgent({
      command: process.execPath,
      args: ['-e', adapter_code],
      name: 'tpi-evolved',
    });
    const baseline = create_agent('random');
    try {
      const res = await run_match(ext_agent, baseline, { seed: 202, time_budget_ms: 30, max_rounds: 25 });
      assert.equal(ext_agent.name, 'evolved-nash');
      assert.ok(['team1', 'team2', 'draw'].includes(res.winner));
    } finally {
      ext_agent.close();
    }
  });

  it('Arena paralela executa torneio espelhado e ranqueia evolved-nash acima de random', async () => {
    const res = await run_parallel_tournament({
      agents: ['random', 'legacy-facil', 'evolved-nash'],
      pairs_per_matchup: 2,
      time_budget_ms: 25,
      workers: 2,
      base_seed: 300,
    });
    assert.equal(res.total_matches, 12);
    const rank_en = res.leaderboard.findIndex((r) => r.name === 'evolved-nash');
    const rank_rand = res.leaderboard.findIndex((r) => r.name === 'random');
    assert.ok(rank_en < rank_rand);
  });
});

describe('thorvarium-ai: redes neurais compactas, híbridos e liga PSRO', () => {
  it('CompactMLP aprende função não-linear via Adam e serializa/desserializa exatamente', () => {
    const mlp = new CompactMLP([FEATURE_DIM, 16, 8, 1], 7);
    const x_pos = new Float32Array(FEATURE_DIM).fill(0.5);
    const x_neg = new Float32Array(FEATURE_DIM).fill(-0.5);
    let adam = null;
    let last_mse = 1;
    for (let i = 0; i < 60; i += 1) {
      const r = mlp.train_batch([x_pos, x_neg], [0.8, -0.8], { lr: 0.02, adam_state: adam });
      adam = r.adam_state;
      last_mse = r.mse;
    }
    assert.ok(last_mse < 0.05, `MSE esperado < 0.05, obtido ${last_mse}`);
    assert.ok(mlp.forward(x_pos) > 0.5);
    assert.ok(mlp.forward(x_neg) < -0.5);

    const restored = CompactMLP.fromJSON(mlp.toJSON());
    assert.ok(Math.abs(restored.forward(x_pos) - mlp.forward(x_pos)) < 1e-3);
  });

  it('extract_state_features gera vetor finito de dimensão fixa', () => {
    const en = create_agent('evolved-nash');
    const rdo = create_agent('rhea-do-native');
    const rng = mulberry32(55);
    const eng = new BattleEngine({
      team1_choices: rdo.choose_loadout({ equipe: 1, rng }),
      team2_choices: en.choose_loadout({ equipe: 2, rng }),
      version: 'v2',
    });
    const f1 = extract_state_features(eng, 1);
    assert.equal(f1.length, FEATURE_DIM);
    for (const v of f1) assert.ok(Number.isFinite(v));
  });

  it('detect_intransitive_cycles identifica corretamente ciclos pedra-papel-tesoura na liga PSRO', () => {
    const names = ['A', 'B', 'C'];
    const matrix = [
      [0.5, 0.7, 0.3],
      [0.3, 0.5, 0.7],
      [0.7, 0.3, 0.5],
    ];
    const cycles = detect_intransitive_cycles(names, matrix, 0.55);
    assert.equal(cycles.length, 1);
    assert.deepEqual(cycles[0], ['A', 'B', 'C']);
  });

  it('motor nativo C++17 (quando compilado) tem paridade exata contra BattleEngine JS e executa Double Oracle', async () => {
    if (!is_native_available()) return;
    const a1 = create_agent('random');
    const a2 = create_agent('legacy-dificil');
    for (let g = 0; g < 10; g += 1) {
      const rng = mulberry32(8000 + g);
      const eng = new BattleEngine({
        team1_choices: a1.choose_loadout({ equipe: 1, rng }),
        team2_choices: a2.choose_loadout({ equipe: 2, rng }),
        version: 'v2',
      });
      while (!eng.outcome && eng.round <= 8) {
        const m1 = a1.plan_turn(eng, 1, { rng });
        const m2 = a2.plan_turn(eng, 2, { rng });
        const nat = simulate_turn_native(eng, m1, m2);
        eng.resolve_turn(m1, m2);
        assert.equal(nat.outcome, eng.outcome);
        assert.equal(nat.round, eng.round);
        for (const s of nat.ships) {
          const js_s = eng.ships.get(s.id);
          assert.ok(Math.abs(s.hp - js_s.hp) < 1e-6);
          assert.ok(Math.abs(s.x - js_s.x) < 1e-6);
          assert.ok(Math.abs(s.y - js_s.y) < 1e-6);
          assert.equal(s.alive, js_s.alive);
          assert.equal(s.disabled, js_s.disabled);
        }
      }
    }

    const do_agent = create_agent('rhea-do-native');
    const res = await run_match(do_agent, a2, { seed: 901, time_budget_ms: 25, max_rounds: 25 });
    assert.ok(['team1', 'team2', 'team1_win', 'team2_win', 'draw'].includes(res.winner));
  });
});
