'use strict';

const fs = require('node:fs');
const { CompactMLP, extract_state_features, FEATURE_DIM } = require('./nn_core.js');
const { DEFAULT_NNUE_MODEL_PATH } = require('./nnue_trainer.js');
const { DEFAULT_WEIGHTS, evaluate_state } = require('../search/tactical_eval.js');
const { create_rhea_nash_agent } = require('../search/rhea_nash.js');

/**
 * Família D1: NNUE-Search ("Stockfish NNUE" do Thorvarium).
 * Combina busca contínua RHEA + Equilíbrio de Nash com avaliador neural NNUE treinado em self-play.
 */
function create_nnue_search_agent({
  name = 'nnue-search',
  model_path = DEFAULT_NNUE_MODEL_PATH,
  mlp = null,
  nn_blend = 0.45,
  weights = DEFAULT_WEIGHTS,
  evolved_loadouts = null,
  pop_size = 10,
  opp_samples = 4,
} = {}) {
  let net = mlp;
  if (!net && model_path && fs.existsSync(model_path)) {
    const data = JSON.parse(fs.readFileSync(model_path, 'utf8'));
    net = CompactMLP.fromJSON(data.network || data);
  }
  if (!net) {
    net = new CompactMLP([FEATURE_DIM, 48, 24, 1], 2026);
  }

  const custom_evaluator = (sim, team) => {
    if (sim.outcome === 'team1_win') return team === 1 ? 10000 : -10000;
    if (sim.outcome === 'team2_win') return team === 2 ? 10000 : -10000;
    if (sim.outcome === 'draw') return 0;

    const h = evaluate_state(sim, team, weights);
    const nn = net.forward(extract_state_features(sim, team)) * 1600;
    return (1 - nn_blend) * h + nn_blend * nn;
  };

  return create_rhea_nash_agent({
    name,
    paradigm: 'hybrid-nnue-search',
    pop_size,
    opp_samples,
    weights,
    evolved_loadouts,
    custom_evaluator,
  });
}

module.exports = { create_nnue_search_agent };
