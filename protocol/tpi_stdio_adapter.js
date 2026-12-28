'use strict';

const readline = require('node:readline');
const { BattleEngine, mulberry32 } = require('../engine/js/index.js');

/**
 * Reconstrói um BattleEngine mínimo a partir do estado serializado recebido via TPI.
 */
function hydrate_engine(state) {
  const eng = new BattleEngine({ version: 'v2' });
  eng.round = state.round || 1;
  eng.outcome = state.outcome || null;
  eng.scenario = state.scenario || { cenario: 0, asteroids: [], black_hole: null };
  eng.initialized = true;
  for (const s of state.ships || []) {
    eng.ships.set(s.id, {
      ...s,
      exploding_ticks: 0,
      last_dest_x: s.x,
      last_dest_y: s.y,
      last_arma: 0,
    });
  }
  return eng;
}

/**
 * Expõe qualquer agente JS in-process como processo TPI (stdin/stdout JSONL).
 */
function serve_agent_over_stdio(agent) {
  const rl = readline.createInterface({ input: process.stdin, terminal: false });
  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (_) {
      return;
    }

    const id = req.id;
    try {
      if (req.type === 'handshake') {
        process.stdout.write(`${JSON.stringify({
          id,
          type: 'hello',
          protocol_version: 1,
          name: agent.name || 'js-agent',
          paradigm: agent.paradigm || 'js',
        })}\n`);
      } else if (req.type === 'choose_loadout') {
        const rng = mulberry32(req.seed || 1);
        const loadout = await agent.choose_loadout({
          equipe: req.equipe,
          seed: req.seed,
          time_budget_ms: req.time_budget_ms,
          rng,
        });
        process.stdout.write(`${JSON.stringify({ id, type: 'loadout', loadout })}\n`);
      } else if (req.type === 'plan_turn') {
        const eng = hydrate_engine(req.state);
        const rng = mulberry32(req.seed || 1);
        const moves = await agent.plan_turn(eng, req.team, {
          time_budget_ms: req.time_budget_ms,
          seed: req.seed,
          rng,
        });
        process.stdout.write(`${JSON.stringify({ id, type: 'moves', moves })}\n`);
      } else if (req.type === 'game_over') {
        if (typeof agent.on_game_over === 'function') {
          await agent.on_game_over(req);
        }
        process.stdout.write(`${JSON.stringify({ id, type: 'ack' })}\n`);
      }
    } catch (err) {
      process.stdout.write(`${JSON.stringify({ id, type: 'error', message: err.message })}\n`);
    }
  });
}

module.exports = { serve_agent_over_stdio, hydrate_engine };
