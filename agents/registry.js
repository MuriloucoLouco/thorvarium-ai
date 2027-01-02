'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { create_random_agent, create_legacy_agent } = require('./baselines/index.js');
const { create_evolved_nash_agent } = require('./search/evolved_nash.js');
const { create_rhea_double_oracle_agent, DEFAULT_NNUE_V2_MODEL_PATH } = require('./search/rhea_double_oracle.js');
const {
  DEFAULT_THORSTRAT_JSON_PATH,
  DEFAULT_THORSTRAT_NNUE_PATH,
  create_thorstrat_pure_agent,
  create_thorstrat_do_agent,
} = require('./rl/thorstrat_agent.js');
const { DEFAULT_NNUE_V3_MODEL_PATH } = require('./hybrid/nnue_v3_trainer.js');
const { DEFAULT_NNUE_V4_MODEL_PATH } = require('./hybrid/nnue_v4_distill.js');
const { DEFAULT_NNUE_V5_MODEL_PATH } = require('./hybrid/nnue_v5_distill.js');
const { DEFAULT_NNUE_V6_MODEL_PATH } = require('./hybrid/nnue_v6_distill.js');
const { DEFAULT_NNUE_V7_MODEL_PATH } = require('./hybrid/nnue_v7_distill.js');
const { create_policy_pure_agent, DEFAULT_POLICY_MODEL_PATH } = require('./rl/policy_agent.js');
const {
  create_alphastar_pure_agent,
  create_alphastar_search_agent,
  create_alphastar_h2_agent,
  create_sm_mcts_agent,
  create_super_hybrid_agent,
} = require('./rl/alphastar_agent.js');
const {
  DEFAULT_V6_JSON_PATH,
  create_v6_pure_agent,
  create_v6_qsearch_agent,
  create_v6_super_hybrid_agent,
  create_v6_dual_brain_agent,
} = require('./rl/alphazero_v6_agent.js');
const {
  DEFAULT_V7_JSON_PATH,
  DEFAULT_V7_BC_JSON_PATH,
  DEFAULT_V8_JSON_PATH,
  DEFAULT_V9_JSON_PATH,
  DEFAULT_V10_JSON_PATH,
  create_v7_pure_agent,
  create_v7_h2_agent,
} = require('./rl/thornet_agent.js');
const { DEFAULT_ALPHASTAR_JSON_PATH } = require('./rl/alphastar_net.js');
const { DEFAULT_LOADOUTS_MODEL_PATH } = require('./evolution/loadout_coevo.js');
const { DEFAULT_WEIGHTS } = require('./search/tactical_eval.js');

const HARDCORE_AI_PATH = path.join(__dirname, 'baselines', 'hardcore_ai.js');

const DEFAULT_EVOLVED_MODEL_PATH = path.join(__dirname, '..', 'models', 'evolved_weights.json');
const DEFAULT_NNUE_V10_MODEL_PATH = path.join(__dirname, '..', 'models', 'nnue_v10.json');

function load_evolved_weights(file_path = DEFAULT_EVOLVED_MODEL_PATH) {
  if (!fs.existsSync(file_path)) {
    return { ...DEFAULT_WEIGHTS };
  }
  try {
    const data = JSON.parse(fs.readFileSync(file_path, 'utf8'));
    return { ...DEFAULT_WEIGHTS, ...(data.weights || data) };
  } catch (_) {
    return { ...DEFAULT_WEIGHTS };
  }
}

function load_evolved_loadouts(file_path = DEFAULT_LOADOUTS_MODEL_PATH) {
  if (!fs.existsSync(file_path)) {
    return null;
  }
  try {
    return JSON.parse(fs.readFileSync(file_path, 'utf8'));
  } catch (_) {
    return null;
  }
}

function create_agent(id, options = {}) {
  switch (id) {
    case 'random':
      return create_random_agent();
    case 'legacy-facil':
      return create_legacy_agent('facil');
    case 'legacy-medio':
      return create_legacy_agent('medio');
    case 'legacy-dificil':
      return create_legacy_agent('dificil');
    case 'hardcore': {
      const { create_hardcore_agent } = require(HARDCORE_AI_PATH);
      return create_hardcore_agent();
    }
    case 'evolved-nash': {
      const weights = options.weights || load_evolved_weights(options.model_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_evolved_nash_agent({
        name: 'evolved-nash',
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'rhea-do-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'rhea-do-native',
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'nnue-v2-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'nnue-v2-native',
        paradigm: 'native-cpp-nnue-v2-double-oracle',
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || DEFAULT_NNUE_V2_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.45,
        ...options,
      });
    }
    case 'rhea-do-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'rhea-do-h2',
        paradigm: 'native-cpp-double-oracle-h2',
        horizon: 2,
        pop_size: 18,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'nnue-h2-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'nnue-h2-native',
        paradigm: 'native-cpp-nnue-h2-double-oracle',
        horizon: 2,
        pop_size: 18,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || DEFAULT_NNUE_V2_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.45,
        ...options,
      });
    }
    case 'nnue-v3-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'nnue-v3-h2',
        paradigm: 'native-cpp-nnue-v3-80feat-h2',
        horizon: 2,
        pop_size: 22,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || DEFAULT_NNUE_V3_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.5,
        ...options,
      });
    }
    case 'nnue-v3-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'nnue-v3-native',
        paradigm: 'native-cpp-nnue-v3-80feat-h1',
        horizon: 1,
        pop_size: 22,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || DEFAULT_NNUE_V3_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.4,
        ...options,
      });
    }
    case 'nnue-v4-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const nn_path = fs.existsSync(DEFAULT_NNUE_V4_MODEL_PATH) ? DEFAULT_NNUE_V4_MODEL_PATH : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_rhea_double_oracle_agent({
        name: 'nnue-v4-native',
        paradigm: 'native-cpp-nnue-v4-alphastar-distilled',
        horizon: 1,
        pop_size: 22,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || nn_path,
        nn_blend: options.nn_blend ?? 0.5,
        ...options,
      });
    }
    case 'nnue-v5-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const nn_path = fs.existsSync(DEFAULT_NNUE_V5_MODEL_PATH)
        ? DEFAULT_NNUE_V5_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V4_MODEL_PATH)
          ? DEFAULT_NNUE_V4_MODEL_PATH
          : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_rhea_double_oracle_agent({
        name: 'nnue-v5-native',
        paradigm: 'native-cpp-nnue-v5-alphastar-v3-distilled',
        horizon: 1,
        pop_size: 22,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || nn_path,
        nn_blend: options.nn_blend ?? 0.5,
        ...options,
      });
    }
    case 'nnue-v6-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const nn_path = fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
        ? DEFAULT_NNUE_V6_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V5_MODEL_PATH)
          ? DEFAULT_NNUE_V5_MODEL_PATH
          : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_rhea_double_oracle_agent({
        name: 'nnue-v6-native',
        paradigm: 'native-cpp-nnue-v6-expert-iteration-h2',
        horizon: 1,
        pop_size: 22,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || nn_path,
        nn_blend: options.nn_blend ?? 0.5,
        ...options,
      });
    }
    case 'nnue-v7-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const nn_path = fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
        ? DEFAULT_NNUE_V7_MODEL_PATH
        : DEFAULT_NNUE_V6_MODEL_PATH;
      return create_rhea_double_oracle_agent({
        name: 'nnue-v7-native',
        paradigm: 'native-cpp-nnue-v7-alphastar-v5-distilled',
        horizon: 1,
        pop_size: 22,
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || nn_path,
        nn_blend: options.nn_blend ?? 0.5,
        ...options,
      });
    }
    case 'policy-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_policy_pure_agent({
        name: 'policy-pure',
        model_path: options.model_path || DEFAULT_POLICY_MODEL_PATH,
        evolved_loadouts,
      });
    }
    case 'alphazero-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'alphazero-native',
        paradigm: 'alphazero-policy+nnue+cpp-double-oracle',
        horizon: 1,
        pop_size: 24,
        weights,
        evolved_loadouts,
        nnue_model_path: options.nnue_model_path || DEFAULT_NNUE_V2_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.42,
        policy_model_path: options.policy_model_path || DEFAULT_POLICY_MODEL_PATH,
        policy_seeds_count: options.policy_seeds_count ?? 4,
        ...options,
      });
    }
    case 'alphastar-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_alphastar_pure_agent({
        name: 'alphastar-pure',
        model_path: options.model_path || DEFAULT_ALPHASTAR_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphastar-search': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_alphastar_search_agent({
        name: 'alphastar-search',
        model_path: options.model_path || DEFAULT_ALPHASTAR_JSON_PATH,
        nnue_model_path: options.nnue_model_path || DEFAULT_NNUE_V3_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.45,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphastar-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
        ? DEFAULT_NNUE_V7_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
          ? DEFAULT_NNUE_V6_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V5_MODEL_PATH)
            ? DEFAULT_NNUE_V5_MODEL_PATH
            : fs.existsSync(DEFAULT_NNUE_V4_MODEL_PATH)
              ? DEFAULT_NNUE_V4_MODEL_PATH
              : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_alphastar_h2_agent({
        name: 'alphastar-h2',
        model_path: options.model_path || DEFAULT_ALPHASTAR_JSON_PATH,
        nnue_model_path: options.nnue_model_path || default_nn,
        nn_blend: options.nn_blend ?? 0.45,
        as_value_blend: options.as_value_blend ?? 0.35,
        h2_weight: options.h2_weight ?? 0.32,
        pop_size: options.pop_size ?? 28,
        top_k: options.top_k ?? 8,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphastar-deep': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
        ? DEFAULT_NNUE_V7_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
          ? DEFAULT_NNUE_V6_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V5_MODEL_PATH)
            ? DEFAULT_NNUE_V5_MODEL_PATH
            : fs.existsSync(DEFAULT_NNUE_V4_MODEL_PATH)
              ? DEFAULT_NNUE_V4_MODEL_PATH
              : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_alphastar_h2_agent({
        name: 'alphastar-deep',
        model_path: options.model_path || DEFAULT_ALPHASTAR_JSON_PATH,
        nnue_model_path: options.nnue_model_path || default_nn,
        nn_blend: options.nn_blend ?? 0.45,
        as_value_blend: options.as_value_blend ?? 0.35,
        h2_weight: options.h2_weight ?? 0.35,
        pop_size: options.pop_size ?? 64,
        top_k: options.top_k ?? 14,
        my_neural_seeds: options.my_neural_seeds ?? 14,
        opp_neural_seeds: options.opp_neural_seeds ?? 8,
        threads: options.threads ?? 4,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'sm-mcts-v6': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_sm_mcts_agent({
        name: 'sm-mcts-v6',
        model_path: options.model_path || DEFAULT_ALPHASTAR_JSON_PATH,
        nnue_model_path: options.nnue_model_path || default_nn,
        nn_blend: options.nn_blend ?? 0.45,
        as_value_blend: options.as_value_blend ?? 0.35,
        root_k: options.root_k ?? 10,
        max_depth: options.max_depth ?? 8,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'super-hybrid-v6': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      const v3_path = path.join(__dirname, '..', 'models', 'legacy', 'alphastar_v3.json');
      const has_v3 = fs.existsSync(v3_path);
      return create_super_hybrid_agent({
        name: 'super-hybrid-v6',
        model_path: options.model_path || DEFAULT_ALPHASTAR_JSON_PATH,
        model_path_2: options.model_path_2 !== undefined ? options.model_path_2 : null,
        ens_blend: options.ens_blend ?? 0.0,
        my_net2_seeds: options.my_net2_seeds ?? 0,
        opp_net2_seeds: options.opp_net2_seeds ?? 0,
        flags: options.flags ?? ((1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)),
        use_tactical_seeds: options.use_tactical_seeds ?? true,
        nnue_model_path: options.nnue_model_path || default_nn,
        nn_blend: options.nn_blend ?? 0.45,
        as_value_blend: options.as_value_blend ?? 0.35,
        h2_weight: options.h2_weight ?? 0.0,
        pop_size: options.pop_size ?? 28,
        top_k: options.top_k ?? 8,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphazero-v6-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v6_pure_agent({
        name: 'alphazero-v6-pure',
        model_path: options.model_path || null,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphazero-v6-qsearch': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v6_qsearch_agent({
        name: 'alphazero-v6-qsearch',
        model_path: options.model_path || null,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphazero-v6-super': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_v6_super_hybrid_agent({
        name: 'alphazero-v6-super',
        model_path: options.model_path || null,
        nnue_model_path: options.nnue_model_path || default_nn,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'alphazero-v6-dual': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      return create_v6_dual_brain_agent({
        name: 'alphazero-v6-dual',
        root_model_path: options.root_model_path || options.model_path || null,
        tree_model_path: options.tree_model_path || null,
        nnue_model_path: options.nnue_model_path || default_nn,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v7-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v7_pure_agent({
        name: 'thornet-v7-pure',
        model_path: options.model_path || DEFAULT_V7_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v7-bc-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v7_pure_agent({
        name: 'thornet-v7-bc-pure',
        model_path: options.model_path || DEFAULT_V7_BC_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v7-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      let nnue_payload = options.nnue_payload || null;
      if (!nnue_payload && fs.existsSync(options.nnue_model_path || default_nn)) {
        nnue_payload = JSON.parse(fs.readFileSync(options.nnue_model_path || default_nn, 'utf8'));
      }
      return create_v7_h2_agent({
        name: 'thornet-v7-h2',
        model_path: options.model_path || DEFAULT_V7_JSON_PATH,
        nnue_payload,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v8-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v7_pure_agent({
        name: 'thornet-v8-pure',
        model_path: options.model_path || DEFAULT_V8_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v8-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      let nnue_payload = options.nnue_payload || null;
      if (!nnue_payload && fs.existsSync(options.nnue_model_path || default_nn)) {
        nnue_payload = JSON.parse(fs.readFileSync(options.nnue_model_path || default_nn, 'utf8'));
      }
      return create_v7_h2_agent({
        name: 'thornet-v8-h2',
        model_path: options.model_path || DEFAULT_V8_JSON_PATH,
        nnue_payload,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v9-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v7_pure_agent({
        name: 'thornet-v9-pure',
        model_path: options.model_path || process.env.THORVARIUM_V9_MODEL || DEFAULT_V9_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v9-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)
          ? DEFAULT_NNUE_V7_MODEL_PATH
          : fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)
            ? DEFAULT_NNUE_V6_MODEL_PATH
            : DEFAULT_NNUE_V3_MODEL_PATH;
      let nnue_payload = options.nnue_payload || null;
      if (!nnue_payload && fs.existsSync(options.nnue_model_path || default_nn)) {
        nnue_payload = JSON.parse(fs.readFileSync(options.nnue_model_path || default_nn, 'utf8'));
      }
      return create_v7_h2_agent({
        name: 'thornet-v9-h2',
        model_path: options.model_path || process.env.THORVARIUM_V9_MODEL || DEFAULT_V9_JSON_PATH,
        nnue_payload,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v10-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_v7_pure_agent({
        name: 'thornet-v10-pure',
        model_path: options.model_path || process.env.THORVARIUM_V10_MODEL || DEFAULT_V10_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v10-h2': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : DEFAULT_NNUE_V7_MODEL_PATH;
      let nnue_payload = options.nnue_payload || null;
      if (!nnue_payload && fs.existsSync(options.nnue_model_path || default_nn)) {
        nnue_payload = JSON.parse(fs.readFileSync(options.nnue_model_path || default_nn, 'utf8'));
      }
      return create_v7_h2_agent({
        name: 'thornet-v10-h2',
        model_path: options.model_path || process.env.THORVARIUM_V10_MODEL || DEFAULT_V10_JSON_PATH,
        nnue_payload,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thornet-v10-do': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
        ? DEFAULT_NNUE_V10_MODEL_PATH
        : DEFAULT_NNUE_V7_MODEL_PATH;
      let nnue_payload = options.nnue_payload || null;
      if (!nnue_payload && fs.existsSync(options.nnue_model_path || default_nn)) {
        nnue_payload = JSON.parse(fs.readFileSync(options.nnue_model_path || default_nn, 'utf8'));
      }
      return create_v7_h2_agent({
        name: 'thornet-v10-do',
        model_path: options.model_path || process.env.THORVARIUM_V10_MODEL || DEFAULT_V10_JSON_PATH,
        nnue_payload,
        weights,
        evolved_loadouts,
        v7_value_blend: 0.0,
        h2_weight: 0.0,
        ...options,
      });
    }
    case 'thorstrat-pure': {
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_thorstrat_pure_agent({
        name: 'thorstrat-pure',
        model_path: options.model_path || process.env.THORVARIUM_THORSTRAT_MODEL || DEFAULT_THORSTRAT_JSON_PATH,
        evolved_loadouts,
        ...options,
      });
    }
    case 'thorstrat-do': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      const default_nn = fs.existsSync(DEFAULT_THORSTRAT_NNUE_PATH)
        ? DEFAULT_THORSTRAT_NNUE_PATH
        : fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)
          ? DEFAULT_NNUE_V10_MODEL_PATH
          : DEFAULT_NNUE_V7_MODEL_PATH;
      let nnue_payload = options.nnue_payload || null;
      if (!nnue_payload && fs.existsSync(options.nnue_model_path || default_nn)) {
        nnue_payload = JSON.parse(fs.readFileSync(options.nnue_model_path || default_nn, 'utf8'));
      }
      return create_thorstrat_do_agent({
        name: 'thorstrat-do',
        model_path: options.model_path || process.env.THORVARIUM_THORSTRAT_MODEL || DEFAULT_THORSTRAT_JSON_PATH,
        nnue_payload,
        weights,
        evolved_loadouts,
        ...options,
      });
    }
    case 'nnue-v10-native': {
      const weights = options.weights || load_evolved_weights(options.weights_path);
      const evolved_loadouts =
        options.evolved_loadouts !== undefined ? options.evolved_loadouts : load_evolved_loadouts();
      return create_rhea_double_oracle_agent({
        name: 'nnue-v10-native',
        paradigm: 'native-cpp-nnue-v10-108feat-double-oracle',
        weights,
        evolved_loadouts,
        nnue_model_path: options.model_path || DEFAULT_NNUE_V10_MODEL_PATH,
        nn_blend: options.nn_blend ?? 0.70,
        ...options,
      });
    }
    default:
      throw new Error(`Agente desconhecido: "${id}"`);
  }
}

function list_available_agents() {
  const base = [
    'random',
    'legacy-facil',
    'legacy-medio',
    'legacy-dificil',
  ];
  if (fs.existsSync(HARDCORE_AI_PATH)) {
    base.push('hardcore');
  }
  base.push('evolved-nash', 'rhea-do-native');
  if (fs.existsSync(DEFAULT_NNUE_V2_MODEL_PATH)) {
    base.push('nnue-v2-native');
  }
  base.push('rhea-do-h2');
  if (fs.existsSync(DEFAULT_NNUE_V2_MODEL_PATH)) {
    base.push('nnue-h2-native');
  }
  if (fs.existsSync(DEFAULT_NNUE_V3_MODEL_PATH)) {
    base.push('nnue-v3-native', 'nnue-v3-h2');
  }
  if (fs.existsSync(DEFAULT_NNUE_V4_MODEL_PATH)) {
    base.push('nnue-v4-native');
  }
  if (fs.existsSync(DEFAULT_NNUE_V5_MODEL_PATH)) {
    base.push('nnue-v5-native');
  }
  if (fs.existsSync(DEFAULT_NNUE_V6_MODEL_PATH)) {
    base.push('nnue-v6-native');
  }
  if (fs.existsSync(DEFAULT_NNUE_V7_MODEL_PATH)) {
    base.push('nnue-v7-native');
  }
  if (fs.existsSync(DEFAULT_POLICY_MODEL_PATH)) {
    base.push('policy-pure', 'alphazero-native');
  }
  if (fs.existsSync(DEFAULT_ALPHASTAR_JSON_PATH)) {
    base.push('alphastar-pure', 'alphastar-search', 'alphastar-h2', 'alphastar-deep', 'sm-mcts-v6', 'super-hybrid-v6');
  }
  if (fs.existsSync(process.env.THORVARIUM_V6_MODEL || DEFAULT_V6_JSON_PATH)) {
    base.push('alphazero-v6-pure', 'alphazero-v6-qsearch', 'alphazero-v6-super', 'alphazero-v6-dual');
  }
  if (fs.existsSync(process.env.THORVARIUM_V7_MODEL || DEFAULT_V7_JSON_PATH)) {
    base.push('thornet-v7-pure', 'thornet-v7-h2');
  }
  if (fs.existsSync(process.env.THORVARIUM_V8_MODEL || DEFAULT_V8_JSON_PATH)) {
    base.push('thornet-v8-pure', 'thornet-v8-h2');
  }
  if (fs.existsSync(process.env.THORVARIUM_V9_MODEL || DEFAULT_V9_JSON_PATH)) {
    base.push('thornet-v9-pure', 'thornet-v9-h2');
  }
  if (fs.existsSync(process.env.THORVARIUM_V10_MODEL || DEFAULT_V10_JSON_PATH)) {
    base.push('thornet-v10-pure', 'thornet-v10-h2', 'thornet-v10-do');
  }
  if (fs.existsSync(process.env.THORVARIUM_THORSTRAT_MODEL || DEFAULT_THORSTRAT_JSON_PATH)) {
    base.push('thorstrat-pure', 'thorstrat-do');
  }
  if (fs.existsSync(DEFAULT_NNUE_V10_MODEL_PATH)) {
    base.push('nnue-v10-native');
  }
  if (fs.existsSync(DEFAULT_V7_BC_JSON_PATH)) {
    base.push('thornet-v7-bc-pure');
  }
  return base;
}

module.exports = {
  create_agent,
  list_available_agents,
  load_evolved_weights,
  load_evolved_loadouts,
  DEFAULT_EVOLVED_MODEL_PATH,
  DEFAULT_LOADOUTS_MODEL_PATH,
  DEFAULT_NNUE_V2_MODEL_PATH,
};
