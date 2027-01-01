'use strict';

/**
 * Turn-by-turn strategic & tactical autopsy for ThorNet-v9.
 * Instruments matches of thornet-v9-h2 and thornet-v9-pure against v7-h2 and v8-h2,
 * separating WINS vs LOSSES across coordination, weapon mix, geometry/pincer,
 * hit rates, hazard damage, first-kill snowballs, and value-head blind spots.
 */

const { performance } = require('node:perf_hooks');
const { BattleEngine, WEAPONS, ARENA, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { v7_forward_native } = require('../../engine/native/index.js');
const { create_agent } = require('../../agents/registry.js');
const { load_thornet, DEFAULT_V9_JSON_PATH } = require('../../agents/rl/thornet_agent.js');

const WEAPON_NAMES = {
  0: 'NONE',
  [WEAPONS.TORPEDO]: 'TORPEDO',
  [WEAPONS.LASER]: 'LASER',
  [WEAPONS.GRENADE]: 'GRENADE',
  [WEAPONS.TRIPLE_TORPEDO]: 'TRIPLE',
  [WEAPONS.EMP]: 'EMP',
  [WEAPONS.SHIELD]: 'SHIELD',
  [WEAPONS.CLOAK]: 'CLOAK',
};

function make_bucket() {
  return {
    games: 0,
    rounds_sum: 0,
    turns: 0,
    ship_turns: 0,
    focus_opps: 0,
    focus_hits: 0,
    low_hp_shots: 0,
    off_shots: 0,
    weapon_counts: {},
    torp_fired: 0,
    torp_hits: 0,
    gren_fired: 0,
    gren_hits: 0,
    dmg_dealt: 0,
    dmg_taken: 0,
    eng_dist_sum: 0,
    ally_spread_sum: 0,
    clump_turns: 0,
    pincer_deg_sum: 0,
    pincer_turns: 0,
    wall_hug_ships: 0,
    speed_ratio_sum: 0,
    ast_self_dmg: 0,
    bh_deaths: 0,
    first_kill_us: 0,
    first_kill_them: 0,
    had_lead_t5_and_lost: 0,
    early_loss_le6: 0,
    overconfident_turns: 0, // V_v9 > +0.25 while taking >= 250 net HP swing
    v_t1_sum: 0,
    v_t4_sum: 0,
    v_t4_cnt: 0,
    max_neg_swing_sum: 0,
    by_cen: [0, 0, 0],
  };
}

function dist(ax, ay, bx, by) {
  return Math.hypot(ax - bx, ay - by);
}

function run_instrumented_series(label, agentAName, agentBName, { pairs = 12, budget = 100, seedBase = 3000 }) {
  const aA = create_agent(agentAName, { threads: 1 });
  const aB = create_agent(agentBName, { threads: 1 });
  const v9Net = load_thornet(DEFAULT_V9_JSON_PATH);

  const stats = { win: make_bucket(), loss: make_bucket(), draw: make_bucket() };

  for (let i = 0; i < pairs * 2; i += 1) {
    const pairIdx = Math.floor(i / 2);
    const swap = i % 2 === 1;
    const cenario = pairIdx % 3;
    const seed = seedBase + pairIdx * 41;
    const rng = mulberry32(seed);
    const scenario = generate_scenario(cenario, rng);

    const ag1 = swap ? aB : aA;
    const ag2 = swap ? aA : aB;
    const v9Team = swap ? 2 : 1;

    const l1 = ag1.choose_loadout({ equipe: 1, seed: seed * 13 + 1, rng });
    const l2 = ag2.choose_loadout({ equipe: 2, seed: seed * 13 + 2, rng });
    const eng = new BattleEngine({
      team1_choices: { ...l1, equipe: 1, scenario },
      team2_choices: { ...l2, equipe: 2, scenario },
      version: 'v2',
    });

    const gLog = {
      turns: 0,
      ship_turns: 0,
      focus_opps: 0,
      focus_hits: 0,
      low_hp_shots: 0,
      off_shots: 0,
      weapon_counts: {},
      torp_fired: 0,
      torp_hits: 0,
      gren_fired: 0,
      gren_hits: 0,
      dmg_dealt: 0,
      dmg_taken: 0,
      eng_dist_sum: 0,
      ally_spread_sum: 0,
      clump_turns: 0,
      pincer_deg_sum: 0,
      pincer_turns: 0,
      wall_hug_ships: 0,
      speed_ratio_sum: 0,
      ast_self_dmg: 0,
      bh_deaths: 0,
      first_kill: null,
      had_lead_t5: false,
      overconfident_turns: 0,
      v_t1: 0,
      v_t4: null,
      max_neg_swing: 0,
    };

    for (let r = 1; r <= 32 && !eng.outcome; r += 1) {
      const preHpUs = [...eng.ships.values()].filter((s) => s.team === v9Team && s.alive).reduce((a, s) => a + s.hp, 0);
      const preHpEn = [...eng.ships.values()].filter((s) => s.team !== v9Team && s.alive).reduce((a, s) => a + s.hp, 0);
      const preAliveUs = [...eng.ships.values()].filter((s) => s.team === v9Team && s.alive);
      const preAliveEn = [...eng.ships.values()].filter((s) => s.team !== v9Team && s.alive);

      if (r === 5 && preHpUs > preHpEn + 150) gLog.had_lead_t5 = true;

      // V9 value head prediction before turn
      const v9Fwd = v7_forward_native(eng, v9Net.raw_weights, v9Net.cfg, v9Team);
      const vPred = v9Fwd.value;
      if (r === 1) gLog.v_t1 = vPred;
      if (r === 4) gLog.v_t4 = vPred;

      const m1 = ag1.plan_turn(eng, 1, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 1 });
      const m2 = ag2.plan_turn(eng, 2, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 2 });
      const mUs = v9Team === 1 ? m1 : m2;

      // Geometry of alive allies
      if (preAliveUs.length >= 2 && preAliveEn.length >= 1) {
        let ed = 0, ec = 0;
        for (const u of preAliveUs) for (const e of preAliveEn) { ed += dist(u.x, u.y, e.x, e.y); ec += 1; }
        gLog.eng_dist_sum += ed / ec;

        let sp = 0, sc = 0, clumped = false;
        for (let a = 0; a < preAliveUs.length; a += 1) {
          for (let b = a + 1; b < preAliveUs.length; b += 1) {
            const d = dist(preAliveUs[a].x, preAliveUs[a].y, preAliveUs[b].x, preAliveUs[b].y);
            sp += d; sc += 1;
            if (d < 100) clumped = true;
          }
        }
        gLog.ally_spread_sum += sp / sc;
        if (clumped) gLog.clump_turns += 1;

        // Pincer angular spread around enemy centroid
        const ecx = preAliveEn.reduce((s, e) => s + e.x, 0) / preAliveEn.length;
        const ecy = preAliveEn.reduce((s, e) => s + e.y, 0) / preAliveEn.length;
        const angs = preAliveUs.map((u) => Math.atan2(u.y - ecy, u.x - ecx)).sort((a, b) => a - b);
        let maxGap = 0;
        for (let k = 0; k < angs.length; k += 1) {
          const next = k + 1 < angs.length ? angs[k + 1] : angs[0] + 2 * Math.PI;
          maxGap = Math.max(maxGap, next - angs[k]);
        }
        const arcDeg = ((2 * Math.PI - maxGap) * 180) / Math.PI;
        gLog.pincer_deg_sum += arcDeg;
        gLog.pincer_turns += 1;
      }

      // Analyze orders
      const lowestEn = preAliveEn.slice().sort((a, b) => a.hp - b.hp)[0];
      const aimTargetCounts = new Map();
      let activeShooters = 0;

      for (const ord of mUs) {
        const sh = eng.ships.get(ord.ship_id ?? ord.id);
        if (!sh || !sh.alive) continue;
        gLog.ship_turns += 1;

        const wName = WEAPON_NAMES[ord.arma] || String(ord.arma);
        gLog.weapon_counts[wName] = (gLog.weapon_counts[wName] || 0) + 1;
        if (ord.arma === WEAPONS.TORPEDO) gLog.torp_fired += 1;
        if (ord.arma === WEAPONS.TRIPLE_TORPEDO) gLog.torp_fired += 3;
        if (ord.arma === WEAPONS.GRENADE) gLog.gren_fired += 1;

        const moveD = dist(sh.x, sh.y, ord.x, ord.y);
        gLog.speed_ratio_sum += Math.min(1, moveD / Math.max(1, sh.speed));
        if (sh.x < 86 || sh.x > 616 || sh.y < 88 || sh.y > 468) gLog.wall_hug_ships += 1;

        if (ord.arma !== 0 && ord.arma !== WEAPONS.SHIELD && ord.arma !== WEAPONS.CLOAK && preAliveEn.length > 0) {
          activeShooters += 1;
          gLog.off_shots += 1;
          let nearestEn = preAliveEn[0], bestD = Infinity;
          for (const e of preAliveEn) {
            const d = dist(ord.tx, ord.ty, e.x, e.y);
            if (d < bestD) { bestD = d; nearestEn = e; }
          }
          if (bestD < 140) {
            aimTargetCounts.set(nearestEn.id, (aimTargetCounts.get(nearestEn.id) || 0) + 1);
            if (lowestEn && nearestEn.id === lowestEn.id) gLog.low_hp_shots += 1;
          }
        }
      }

      if (activeShooters >= 2 && preAliveEn.length >= 2) {
        gLog.focus_opps += 1;
        const maxSame = Math.max(0, ...aimTargetCounts.values());
        if (maxSame >= 2) gLog.focus_hits += 1;
      }

      const turnRes = eng.resolve_turn(m1, m2);
      const events = (turnRes && turnRes.events) || [];
      for (const ev of events) {
        const shooterShip = ev.shooter ? eng.ships.get(ev.shooter) : null;
        if (ev.type === 'torpedo_hit' && shooterShip && shooterShip.team === v9Team) gLog.torp_hits += 1;
        if (ev.type === 'grenade_hit' && shooterShip && shooterShip.team === v9Team) gLog.gren_hits += 1;
        if (ev.type === 'asteroid_hit' && ev.target) {
          const ts = eng.ships.get(ev.target);
          if (ts && ts.team === v9Team) gLog.ast_self_dmg += ev.dmg || 0;
        }
        if (ev.type === 'black_hole_kill' && ev.target) {
          const ts = eng.ships.get(ev.target);
          if (ts && ts.team === v9Team) gLog.bh_deaths += 1;
        }
      }

      const postHpUs = [...eng.ships.values()].filter((s) => s.team === v9Team && s.alive).reduce((a, s) => a + s.hp, 0);
      const postHpEn = [...eng.ships.values()].filter((s) => s.team !== v9Team && s.alive).reduce((a, s) => a + s.hp, 0);
      const postAliveUsCnt = [...eng.ships.values()].filter((s) => s.team === v9Team && s.alive).length;
      const postAliveEnCnt = [...eng.ships.values()].filter((s) => s.team !== v9Team && s.alive).length;

      const dealt = Math.max(0, preHpEn - postHpEn);
      const taken = Math.max(0, preHpUs - postHpUs);
      gLog.dmg_dealt += dealt;
      gLog.dmg_taken += taken;

      const netSwing = dealt - taken;
      if (netSwing < gLog.max_neg_swing) gLog.max_neg_swing = netSwing;
      if (vPred > 0.25 && netSwing <= -250) gLog.overconfident_turns += 1;

      if (!gLog.first_kill) {
        const usLost = postAliveUsCnt < preAliveUs.length;
        const enLost = postAliveEnCnt < preAliveEn.length;
        if (enLost && !usLost) gLog.first_kill = 'us';
        else if (usLost && !enLost) gLog.first_kill = 'them';
      }

      gLog.turns += 1;
    }

    let outcome = 'draw';
    if ((eng.outcome === 'team1' || eng.outcome === 'team1_win') && v9Team === 1) outcome = 'win';
    else if ((eng.outcome === 'team2' || eng.outcome === 'team2_win') && v9Team === 2) outcome = 'win';
    else if (eng.outcome === 'team1' || eng.outcome === 'team1_win' || eng.outcome === 'team2' || eng.outcome === 'team2_win') outcome = 'loss';

    const b = stats[outcome];
    b.games += 1;
    b.by_cen[cenario] += 1;
    b.rounds_sum += gLog.turns;
    b.turns += gLog.turns;
    b.ship_turns += gLog.ship_turns;
    b.focus_opps += gLog.focus_opps;
    b.focus_hits += gLog.focus_hits;
    b.low_hp_shots += gLog.low_hp_shots;
    b.off_shots += gLog.off_shots;
    for (const [k, v] of Object.entries(gLog.weapon_counts)) b.weapon_counts[k] = (b.weapon_counts[k] || 0) + v;
    b.torp_fired += gLog.torp_fired;
    b.torp_hits += gLog.torp_hits;
    b.gren_fired += gLog.gren_fired;
    b.gren_hits += gLog.gren_hits;
    b.dmg_dealt += gLog.dmg_dealt;
    b.dmg_taken += gLog.dmg_taken;
    b.eng_dist_sum += gLog.eng_dist_sum;
    b.ally_spread_sum += gLog.ally_spread_sum;
    b.clump_turns += gLog.clump_turns;
    b.pincer_deg_sum += gLog.pincer_deg_sum;
    b.pincer_turns += gLog.pincer_turns;
    b.wall_hug_ships += gLog.wall_hug_ships;
    b.speed_ratio_sum += gLog.speed_ratio_sum;
    b.ast_self_dmg += gLog.ast_self_dmg;
    b.bh_deaths += gLog.bh_deaths;
    if (gLog.first_kill === 'us') b.first_kill_us += 1;
    if (gLog.first_kill === 'them') b.first_kill_them += 1;
    if (outcome === 'loss' && gLog.had_lead_t5) b.had_lead_t5_and_lost += 1;
    if (outcome === 'loss' && gLog.turns <= 6) b.early_loss_le6 += 1;
    b.overconfident_turns += gLog.overconfident_turns;
    b.v_t1_sum += gLog.v_t1;
    if (gLog.v_t4 !== null) { b.v_t4_sum += gLog.v_t4; b.v_t4_cnt += 1; }
    b.max_neg_swing_sum += gLog.max_neg_swing;
  }

  const fmt = (b) => {
    if (b.games === 0) return { games: 0 };
    const pct = (num, den) => den > 0 ? `${((num / den) * 100).toFixed(1)}%` : 'n/a';
    const wep = Object.entries(b.weapon_counts)
      .sort((a, c) => c[1] - a[1])
      .map(([k, v]) => `${k}:${((v / Math.max(1, b.ship_turns)) * 100).toFixed(1)}%`)
      .join(' ');
    return {
      games: b.games,
      by_cen: `C0:${b.by_cen[0]} C1:${b.by_cen[1]} C2:${b.by_cen[2]}`,
      avg_rounds: (b.rounds_sum / b.games).toFixed(1),
      focus_fire: pct(b.focus_hits, b.focus_opps),
      focus_low_hp: pct(b.low_hp_shots, b.off_shots),
      dmg_dealt_turn: (b.dmg_dealt / Math.max(1, b.turns)).toFixed(0),
      dmg_taken_turn: (b.dmg_taken / Math.max(1, b.turns)).toFixed(0),
      torp_acc: pct(b.torp_hits, b.torp_fired),
      gren_acc: pct(b.gren_hits, b.gren_fired),
      eng_dist: (b.eng_dist_sum / Math.max(1, b.pincer_turns)).toFixed(0),
      ally_spread: (b.ally_spread_sum / Math.max(1, b.pincer_turns)).toFixed(0),
      clump_rate: pct(b.clump_turns, b.pincer_turns),
      pincer_deg: (b.pincer_deg_sum / Math.max(1, b.pincer_turns)).toFixed(1),
      wall_hug: pct(b.wall_hug_ships, b.ship_turns),
      speed_ratio: pct(b.speed_ratio_sum, b.ship_turns),
      first_kill_us: `${b.first_kill_us}/${b.games}`,
      first_kill_them: `${b.first_kill_them}/${b.games}`,
      early_loss_le6: `${b.early_loss_le6}/${b.games}`,
      blew_t5_lead: `${b.had_lead_t5_and_lost}/${b.games}`,
      overconf_turns_per_game: (b.overconfident_turns / b.games).toFixed(2),
      avg_v_t1: (b.v_t1_sum / b.games).toFixed(3),
      avg_v_t4: b.v_t4_cnt > 0 ? (b.v_t4_sum / b.v_t4_cnt).toFixed(3) : 'n/a',
      avg_worst_swing: (b.max_neg_swing_sum / b.games).toFixed(0),
      weapons: wep,
    };
  };

  console.log(`\n=== STRATEGIC AUTOPSY: ${label} (${pairs * 2} games @ ${budget}ms) ===`);
  console.log('WINS:  ', JSON.stringify(fmt(stats.win)));
  console.log('LOSSES:', JSON.stringify(fmt(stats.loss)));
  console.log('DRAWS: ', JSON.stringify(fmt(stats.draw)));
}

const t0 = performance.now();
run_instrumented_series('v9-h2 vs v7-h2', 'thornet-v9-h2', 'thornet-v7-h2', { pairs: 12, budget: 100, seedBase: 3100 });
run_instrumented_series('v9-h2 vs v8-h2', 'thornet-v9-h2', 'thornet-v8-h2', { pairs: 12, budget: 100, seedBase: 4100 });
run_instrumented_series('v9-pure vs v8-pure', 'thornet-v9-pure', 'thornet-v8-pure', { pairs: 24, budget: 50, seedBase: 5100 });
console.log(`\nCompleted in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
