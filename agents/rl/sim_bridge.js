'use strict';

const readline = require('node:readline');
const { BattleEngine, ARENA, WEAPONS, clamp, flash_rotation_deg, sanitize_moves, mulberry32 } = require('../../engine/js/index.js');
const { create_agent } = require('../registry.js');

/**
 * Ponte vetorizada JSONL (N ambientes paralelos em 1 processo Node) entre BattleEngine e PPO PyTorch.
 * Extrai tokens de entidade [6 naves x 14 features] para arquitetura Entity Self-Attention.
 */
function extract_entity_tokens(eng, team) {
  const flip = team === 2 ? -1 : 1;
  const cx = ARENA.min_x + ARENA.width * 0.5;
  const cy = ARENA.min_y + ARENA.height * 0.5;
  const hw = ARENA.width * 0.5;
  const hh = ARENA.height * 0.5;

  const own = eng.get_team_ships(team, false);
  const opp = eng.get_enemy_ships(team, false);
  const all = [...own, ...opp];

  return all.map((s, idx) => {
    const is_enemy = idx >= 3;
    if (!s || !s.alive) return new Array(14).fill(0);
    const sx = is_enemy && s.cloaked ? s.prev_x : s.x;
    const sy = is_enemy && s.cloaked ? s.prev_y : s.y;
    return [
      1,
      is_enemy ? -1 : 1,
      Math.max(0, s.hp) / Math.max(1, s.max_hp || 1000),
      ((sx - cx) / hw) * flip,
      ((sy - cy) / hh) * flip,
      ((sx - (s.prev_x ?? sx)) / 360) * flip,
      ((sy - (s.prev_y ?? sy)) / 360) * flip,
      (s.speed || 240) / 360,
      s.disabled ? 1 : 0,
      is_enemy ? (s.cloaked ? 1 : 0) : (s.can_cloak ? 1 : 0),
      s.arma1 === WEAPONS.LASER || s.arma2 === WEAPONS.LASER ? 1 : 0,
      s.arma1 === WEAPONS.TORPEDO || s.arma2 === WEAPONS.TORPEDO ? 1 : 0,
      s.arma1 === WEAPONS.GRENADE || s.arma2 === WEAPONS.GRENADE ? 1 : 0,
      Math.min(1, (eng.round || 1) / 30),
    ];
  });
}

function decode_joint_action(eng, team, actions) {
  const flip = team === 2 ? -1 : 1;
  const own = eng.get_team_ships(team, false);
  const opp = eng.get_enemy_ships(team, false);
  const alive_opp = opp.filter((s) => s.alive);
  const moves = [];

  for (let i = 0; i < own.length; i += 1) {
    const ship = own[i];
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
    const [bin, t_idx, w_slot] = actions[i] || [0, 0, 1];
    const ring = bin >= 16 ? 1 : 0;
    const sector = bin % 16;
    const ang = (sector / 16) * Math.PI * 2;
    const rad = ring === 0 ? 0.45 : 0.88;
    const x = clamp(Math.round(ship.x + Math.cos(ang) * rad * flip * ship.speed), ARENA.min_x, ARENA.max_x);
    const y = clamp(Math.round(ship.y + Math.sin(ang) * rad * flip * ship.speed), ARENA.min_y, ARENA.max_y);

    const tgt = (opp[t_idx] && opp[t_idx].alive ? opp[t_idx] : alive_opp[0]) || ship;
    const ex = tgt.cloaked ? tgt.prev_x : tgt.x;
    const ey = tgt.cloaked ? tgt.prev_y : tgt.y;
    const tx = clamp(Math.round(ex + (ex - (tgt.prev_x ?? ex)) * 0.15), ARENA.min_x, ARENA.max_x);
    const ty = clamp(Math.round(ey + (ey - (tgt.prev_y ?? ey)) * 0.15), ARENA.min_y, ARENA.max_y);

    let arma = w_slot === 1 ? ship.arma1 : w_slot === 2 ? ship.arma2 : WEAPONS.NONE;
    if (arma === WEAPONS.CLOAK && !ship.can_cloak) arma = w_slot === 1 ? ship.arma2 : ship.arma1;

    moves.push({
      ship_id: ship.id,
      x,
      y,
      rotation: Math.round(flash_rotation_deg(tx - x, ty - y)),
      arma,
      tx,
      ty,
    });
  }
  return sanitize_moves(eng, team, moves);
}

const rl = readline.createInterface({ input: process.stdin, terminal: false });
const opp_cache = new Map();
const loadout_src = create_agent('hardcore');
let envs = [];

function get_opp(id) {
  if (!opp_cache.has(id)) opp_cache.set(id, create_agent(id));
  return opp_cache.get(id);
}

function reset_slot(slot_idx, seed, opponent_id, team) {
  const opp_agent = get_opp(opponent_id || 'legacy-facil');
  const rng = mulberry32(seed);
  const c1 = (team === 1 ? loadout_src : opp_agent).choose_loadout({ equipe: 1, seed: seed * 31 + 1, rng });
  const c2 = (team === 2 ? loadout_src : opp_agent).choose_loadout({ equipe: 2, seed: seed * 31 + 2, rng });
  const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });
  envs[slot_idx] = { eng, opp_agent, team, seed, opponent_id };
  return extract_entity_tokens(eng, team);
}

rl.on('line', async (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  if (req.cmd === 'init_vec') {
    const n = req.num_envs || 8;
    envs = new Array(n);
    const obs_batch = [];
    for (let i = 0; i < n; i += 1) {
      obs_batch.push(reset_slot(i, (req.base_seed || 1) + i, req.opponent || 'legacy-facil', i % 2 === 0 ? 1 : 2));
    }
    process.stdout.write(`${JSON.stringify({ obs_batch })}\n`);
  } else if (req.cmd === 'step_vec') {
    const actions_batch = req.actions_batch;
    const opponent_id = req.opponent || 'legacy-facil';
    const next_seed_base = req.next_seed || 1000;
    const obs_batch = [];
    const rewards = [];
    const dones = [];
    const wins = [];

    for (let i = 0; i < envs.length; i += 1) {
      const slot = envs[i];
      const { eng, opp_agent, team, seed } = slot;
      const opp_team = team === 1 ? 2 : 1;

      const hp_own_before = eng.get_team_ships(team, true).reduce((s, x) => s + x.hp, 0);
      const hp_opp_before = eng.get_team_ships(opp_team, true).reduce((s, x) => s + x.hp, 0);

      const my_moves = decode_joint_action(eng, team, actions_batch[i]);
      const opp_moves = sanitize_moves(
        eng,
        opp_team,
        await opp_agent.plan_turn(eng, opp_team, { time_budget_ms: 15, seed: seed * 100 + eng.round })
      );

      if (team === 1) eng.resolve_turn(my_moves, opp_moves);
      else eng.resolve_turn(opp_moves, my_moves);

      const hp_own_after = eng.get_team_ships(team, true).reduce((s, x) => s + x.hp, 0);
      const hp_opp_after = eng.get_team_ships(opp_team, true).reduce((s, x) => s + x.hp, 0);

      const dmg_delta = ((hp_opp_before - hp_opp_after) - (hp_own_before - hp_own_after)) / 2400.0;
      const done = Boolean(eng.outcome) || eng.round > 35;
      let win = 0;
      let reward = dmg_delta;

      if (done) {
        const won =
          (team === 1 && (eng.outcome === 'team1' || eng.outcome === 'team1_win')) ||
          (team === 2 && (eng.outcome === 'team2' || eng.outcome === 'team2_win'));
        const lost =
          (team === 1 && (eng.outcome === 'team2' || eng.outcome === 'team2_win')) ||
          (team === 2 && (eng.outcome === 'team1' || eng.outcome === 'team1_win'));
        if (won) { reward += 1.0; win = 1; }
        else if (lost) { reward -= 1.0; win = -1; }
        obs_batch.push(reset_slot(i, next_seed_base + i, opponent_id, team === 1 ? 2 : 1));
      } else {
        obs_batch.push(extract_entity_tokens(eng, team));
      }
      rewards.push(reward);
      dones.push(done);
      wins.push(win);
    }

    process.stdout.write(`${JSON.stringify({ obs_batch, rewards, dones, wins })}\n`);
  }
});
