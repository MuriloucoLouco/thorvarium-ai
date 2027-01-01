'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { WEAPONS, mulberry32 } = require('../../engine/js/index.js');
const {
  extract_ship_policy_features,
  decode_ship_policy_output,
  decode_ship_policy_v2_output,
  decode_ship_policy_v3_output,
} = require('./policy_features.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');

const DEFAULT_POLICY_V3_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'policy_v3.json');
const DEFAULT_POLICY_V2_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'policy_v2.json');
const DEFAULT_POLICY_V1_PATH = path.join(__dirname, '..', '..', 'models', 'legacy', 'policy_v1.json');
const DEFAULT_POLICY_MODEL_PATH = fs.existsSync(DEFAULT_POLICY_V3_PATH)
  ? DEFAULT_POLICY_V3_PATH
  : fs.existsSync(DEFAULT_POLICY_V2_PATH)
    ? DEFAULT_POLICY_V2_PATH
    : DEFAULT_POLICY_V1_PATH;

class ExportedPolicyNet {
  constructor(json) {
    this.version = json.version || 1;
    this.arch = json.arch;
    this.layers = json.layers.map((L) => {
      const fan_out = L.w.length;
      const fan_in = L.w[0].length;
      const w = new Float32Array(fan_out * fan_in);
      for (let o = 0; o < fan_out; o += 1) {
        for (let i = 0; i < fan_in; i += 1) {
          w[o * fan_in + i] = L.w[o][i];
        }
      }
      const b = Float32Array.from(L.b);
      return { fan_in, fan_out, w, b };
    });
  }

  forward(input) {
    let cur = input;
    const n = this.layers.length;
    for (let l = 0; l < n; l += 1) {
      const { fan_in, fan_out, w, b } = this.layers[l];
      const next = new Float32Array(fan_out);
      const act = l < n - 1;
      for (let o = 0; o < fan_out; o += 1) {
        let sum = b[o];
        const row = o * fan_in;
        for (let i = 0; i < fan_in; i += 1) sum += w[row + i] * cur[i];
        next[o] = act ? Math.tanh(sum) : sum;
      }
      cur = next;
    }
    return cur;
  }
}

const _cache = new Map();
function load_policy_net(model_path = DEFAULT_POLICY_MODEL_PATH) {
  if (!model_path || !fs.existsSync(model_path)) return null;
  if (_cache.has(model_path)) return _cache.get(model_path);
  const net = new ExportedPolicyNet(JSON.parse(fs.readFileSync(model_path, 'utf8')));
  _cache.set(model_path, net);
  return net;
}

function plan_team_with_policy(eng, team, net, { noise_std = 0, rng = null } = {}) {
  const ships = eng.get_team_ships(team, false);
  const moves = [];
  for (const ship of ships) {
    if (!ship.alive || ship.disabled) {
      moves.push({
        ship_id: ship.id,
        x: Math.round(ship.x),
        y: Math.round(ship.y),
        rotation: Math.round(ship.rotation),
        arma: WEAPONS.NONE,
        tx: Math.round(ship.x),
        ty: Math.round(ship.y),
      });
      continue;
    }
    const feat = extract_ship_policy_features(eng, ship);
    const out = net.forward(feat);
    if (net.version >= 3) {
      moves.push(decode_ship_policy_v3_output(eng, ship, out, { temp: noise_std > 0 ? 0.9 : 0.7, rng }));
    } else if (net.version >= 2) {
      moves.push(decode_ship_policy_v2_output(eng, ship, out, { temp: noise_std > 0 ? 0.95 : 0.75, rng }));
    } else {
      moves.push(decode_ship_policy_output(eng, ship, out, { noise_std, rng }));
    }
  }
  return moves;
}

function generate_policy_seeds(eng, team, count, rng, net) {
  if (!net || count <= 0) return [];
  const seeds = [];
  // Semente 0: saída determinística (média) da Policy Network
  seeds.push(plan_team_with_policy(eng, team, net, { noise_std: 0, rng: null }));
  // Sementes 1..count-1: amostras estocásticas para diversidade tática
  for (let i = 1; i < count; i += 1) {
    const std = 0.14 + 0.08 * i;
    seeds.push(plan_team_with_policy(eng, team, net, { noise_std: std, rng }));
  }
  return seeds;
}

/**
 * Agente Policy-Pure: roda a Policy Network treinada em PyTorch sem nenhuma busca (< 1 ms/turno).
 */
function create_policy_pure_agent({
  name = 'policy-pure',
  model_path = DEFAULT_POLICY_MODEL_PATH,
  evolved_loadouts = null,
} = {}) {
  const net = load_policy_net(model_path);
  return {
    name,
    paradigm: 'dl-policy-pure-pytorch',
    choose_loadout({ equipe, seed, rng }) {
      const r = rng || mulberry32(seed || 1);
      return pick_evolved_loadout(evolved_loadouts, equipe, r);
    },
    plan_turn(eng, team, { seed = 1, rng } = {}) {
      const r = rng || mulberry32(seed || 1);
      if (!net) return [];
      return plan_team_with_policy(eng, team, net, { noise_std: 0.04, rng: r });
    },
  };
}

module.exports = {
  DEFAULT_POLICY_MODEL_PATH,
  DEFAULT_POLICY_V2_PATH,
  ExportedPolicyNet,
  load_policy_net,
  plan_team_with_policy,
  generate_policy_seeds,
  create_policy_pure_agent,
};
