'use strict';

/**
 * Autópsia tática real de Thorvarium 2 (v7-pure vs v5-pure e v7-100ms vs v5-100ms):
 * Mede com dados reais:
 *   1. Taxa de acerto / esquiva por arma (Torpedo, Laser, Granada, Triple)
 *   2. Coordenação das 3 naves:
 *      - Focus-Fire (2+ naves no mesmo alvo)
 *      - Cerco / Flanqueamento (abertura angular das 3 naves em torno do centroide inimigo)
 *      - Encurralamento na borda (edge < 60px) de vencedores vs perdedores
 *      - Agrupamento (distância média entre aliadas)
 *   3. Uso de armas especiais (Shield, EMP, Cloak, Grenade)
 *   4. Causa de morte (burst 1-turno, 2v1/3v1, parede, splash)
 */

const { BattleEngine, mulberry32, generate_scenario, WEAPONS, ARENA } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function edge_dist(s) {
  return Math.min(s.x - ARENA.min_x, ARENA.max_x - s.x, s.y - ARENA.min_y, ARENA.max_y - s.y);
}

// Angular span of team's alive ships around enemy centroid (in degrees, 0..360)
// Higher = surrounding/flanking from multiple angles!
function surround_angle_deg(own, enemies) {
  if (own.length < 2 || enemies.length === 0) return 0;
  let ex = 0, ey = 0;
  for (const e of enemies) { ex += e.x; ey += e.y; }
  ex /= enemies.length; ey /= enemies.length;
  const angs = own.map((s) => Math.atan2(s.y - ey, s.x - ex)).sort((a, b) => a - b);
  let maxGap = 0;
  for (let i = 0; i < angs.length; i += 1) {
    const nxt = i + 1 < angs.length ? angs[i + 1] : angs[0] + Math.PI * 2;
    const gap = nxt - angs[i];
    if (gap > maxGap) maxGap = gap;
  }
  return (Math.PI * 2 - maxGap) * (180 / Math.PI);
}

function avg_ally_dist(own) {
  if (own.length < 2) return 0;
  let s = 0, c = 0;
  for (let i = 0; i < own.length; i += 1) {
    for (let j = i + 1; j < own.length; j += 1) {
      s += dist(own[i], own[j]);
      c += 1;
    }
  }
  return s / c;
}

function run_autopsy(label, idA, idB, nGames, budget) {
  const agentA = create_agent(idA, { threads: 1 });
  const agentB = create_agent(idB, { threads: 1 });

  const stats = {
    turns: 0,
    shots: { [WEAPONS.TORPEDO]: 0, [WEAPONS.LASER]: 0, [WEAPONS.GRENADE]: 0, [WEAPONS.TRIPLE_TORPEDO]: 0, [WEAPONS.SHIELD]: 0, [WEAPONS.EMP]: 0, [WEAPONS.CLOAK]: 0 },
    // Track damage dealt per team-turn by offensive shots
    off_turns: 0,
    zero_dmg_off_turns: 0,
    total_dmg_per_shot_num: 0,
    total_off_shots: 0,
    // Coordination
    focus2_turns: 0,
    focus3_turns: 0,
    multi_ship_turns: 0,
    // Winner vs Loser geometry
    win_surround_sum: 0, win_surround_n: 0,
    lose_surround_sum: 0, lose_surround_n: 0,
    win_edge_low: 0, win_ship_turns: 0,
    lose_edge_low: 0, lose_ship_turns: 0,
    win_spread_sum: 0, win_spread_n: 0,
    lose_spread_sum: 0, lose_spread_n: 0,
    // Deaths
    deaths: 0,
    death_near_wall: 0,
    death_burst_400: 0,
    death_focused_2plus: 0,
  };

  for (let g = 0; g < nGames; g += 1) {
    const seed = 60000 + g * 29;
    const cen = g % 3;
    const rng = mulberry32(seed);
    const scenario = generate_scenario(cen, rng);
    const l1 = agentA.choose_loadout({ equipe: 1, seed: seed * 13 + 1, rng });
    const l2 = agentB.choose_loadout({ equipe: 2, seed: seed * 13 + 2, rng });
    const eng = new BattleEngine({
      team1_choices: { ...l1, equipe: 1, scenario },
      team2_choices: { ...l2, equipe: 2, scenario },
      version: 'v2',
    });

    const turnLogs = [];
    for (let r = 1; r <= 30 && !eng.outcome; r += 1) {
      const m1 = agentA.plan_turn(eng, 1, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 1 });
      const m2 = agentB.plan_turn(eng, 2, { time_budget_ms: budget, seed: seed * 97 + r * 2 + 2 });

      const preHp = {};
      const preEdge = {};
      const t1Alive = [], t2Alive = [];
      for (const s of eng.ships.values()) {
        preHp[s.id] = s.alive ? s.hp : 0;
        if (s.alive) {
          preEdge[s.id] = edge_dist(s);
          if (s.team === 1) t1Alive.push(s);
          else t2Alive.push(s);
        }
      }

      // Check targeting / focus-fire for both teams
      const checkTeamMoves = (moves, own, enemies) => {
        const tgtCounts = new Map();
        let offCount = 0;
        for (const m of moves) {
          if (stats.shots[m.arma] !== undefined) stats.shots[m.arma] += 1;
          if ([WEAPONS.TORPEDO, WEAPONS.LASER, WEAPONS.GRENADE, WEAPONS.TRIPLE_TORPEDO].includes(m.arma)) {
            offCount += 1;
            // Find closest enemy to aim point (tx, ty)
            let bestE = null, bestD = 1e9;
            for (const e of enemies) {
              const d = Math.hypot(e.x - m.tx, e.y - m.ty);
              if (d < bestD) { bestD = d; bestE = e.id; }
            }
            if (bestE !== null) tgtCounts.set(bestE, (tgtCounts.get(bestE) || 0) + 1);
          }
        }
        if (own.length >= 2) {
          stats.multi_ship_turns += 1;
          let maxC = 0;
          for (const c of tgtCounts.values()) if (c > maxC) maxC = c;
          if (maxC >= 2) stats.focus2_turns += 1;
          if (maxC >= 3) stats.focus3_turns += 1;
        }
        return { offCount, tgtCounts };
      };

      const info1 = checkTeamMoves(m1, t1Alive, t2Alive);
      const info2 = checkTeamMoves(m2, t2Alive, t1Alive);

      const sur1 = surround_angle_deg(t1Alive, t2Alive);
      const sur2 = surround_angle_deg(t2Alive, t1Alive);
      const spr1 = avg_ally_dist(t1Alive);
      const spr2 = avg_ally_dist(t2Alive);
      const low1 = t1Alive.filter((s) => edge_dist(s) < 60).length;
      const low2 = t2Alive.filter((s) => edge_dist(s) < 60).length;

      eng.resolve_turn(m1, m2);
      stats.turns += 1;

      // Post-turn damage & deaths
      let dmgTo2 = 0, dmgTo1 = 0;
      for (const s of eng.ships.values()) {
        const post = s.alive ? s.hp : 0;
        const dealt = Math.max(0, preHp[s.id] - post);
        if (s.team === 2) dmgTo2 += dealt;
        else dmgTo1 += dealt;

        if (preHp[s.id] > 0 && !s.alive) {
          stats.deaths += 1;
          if (preEdge[s.id] < 60) stats.death_near_wall += 1;
          if (preHp[s.id] >= 400) stats.death_burst_400 += 1;
          const oppTgt = s.team === 2 ? info1.tgtCounts : info2.tgtCounts;
          if ((oppTgt.get(s.id) || 0) >= 2) stats.death_focused_2plus += 1;
        }
      }

      if (info1.offCount > 0) {
        stats.off_turns += 1;
        if (dmgTo2 === 0) stats.zero_dmg_off_turns += 1;
        stats.total_dmg_per_shot_num += dmgTo2;
        stats.total_off_shots += info1.offCount;
      }
      if (info2.offCount > 0) {
        stats.off_turns += 1;
        if (dmgTo1 === 0) stats.zero_dmg_off_turns += 1;
        stats.total_dmg_per_shot_num += dmgTo1;
        stats.total_off_shots += info2.offCount;
      }

      turnLogs.push({ sur1, sur2, spr1, spr2, low1, low2, n1: t1Alive.length, n2: t2Alive.length });
    }

    const w = (eng.outcome === 'team1' || eng.outcome === 'team1_win') ? 1 : ((eng.outcome === 'team2' || eng.outcome === 'team2_win') ? 2 : 0);
    if (w !== 0) {
      for (const tl of turnLogs) {
        if (w === 1) {
          if (tl.n1 >= 2) { stats.win_surround_sum += tl.sur1; stats.win_surround_n += 1; stats.win_spread_sum += tl.spr1; stats.win_spread_n += 1; }
          if (tl.n2 >= 2) { stats.lose_surround_sum += tl.sur2; stats.lose_surround_n += 1; stats.lose_spread_sum += tl.spr2; stats.lose_spread_n += 1; }
          stats.win_edge_low += tl.low1; stats.win_ship_turns += tl.n1;
          stats.lose_edge_low += tl.low2; stats.lose_ship_turns += tl.n2;
        } else {
          if (tl.n2 >= 2) { stats.win_surround_sum += tl.sur2; stats.win_surround_n += 1; stats.win_spread_sum += tl.spr2; stats.win_spread_n += 1; }
          if (tl.n1 >= 2) { stats.lose_surround_sum += tl.sur1; stats.lose_surround_n += 1; stats.lose_spread_sum += tl.spr1; stats.lose_spread_n += 1; }
          stats.win_edge_low += tl.low2; stats.win_ship_turns += tl.n2;
          stats.lose_edge_low += tl.low1; stats.lose_ship_turns += tl.n1;
        }
      }
    }
  }

  const totShots = Object.values(stats.shots).reduce((a, b) => a + b, 0) || 1;
  console.log(`\n=== AUTÓPSIA TÁTICA: ${label} (${nGames} jogos, ${stats.turns} turnos) ===`);
  console.log(`  [ESQUIVA / DANO] Dano médio/tiro ofensivo = ${(stats.total_dmg_per_shot_num / Math.max(1, stats.total_off_shots)).toFixed(1)} HP | Turnos ofensivos com 0 dano (esquiva total) = ${(stats.zero_dmg_off_turns / Math.max(1, stats.off_turns) * 100).toFixed(1)}%`);
  console.log(`  [COORDENAÇÃO]    Focus-Fire >=2 naves: ${(stats.focus2_turns / Math.max(1, stats.multi_ship_turns) * 100).toFixed(1)}% | Focus-Fire 3/3: ${(stats.focus3_turns / Math.max(1, stats.multi_ship_turns) * 100).toFixed(1)}%`);
  console.log(`  [CERCO ANGULAR]  Vencedor: ${(stats.win_surround_sum / Math.max(1, stats.win_surround_n)).toFixed(1)}° | Perdedor: ${(stats.lose_surround_sum / Math.max(1, stats.lose_surround_n)).toFixed(1)}° (quanto maior, mais flanqueado/cercado!)`);
  console.log(`  [ESPAÇAMENTO]    Vencedor: ${(stats.win_spread_sum / Math.max(1, stats.win_spread_n)).toFixed(0)} px | Perdedor: ${(stats.lose_spread_sum / Math.max(1, stats.lose_spread_n)).toFixed(0)} px`);
  console.log(`  [BORDA <60px]    Vencedor: ${(stats.win_edge_low / Math.max(1, stats.win_ship_turns) * 100).toFixed(1)}% | Perdedor: ${(stats.lose_edge_low / Math.max(1, stats.lose_ship_turns) * 100).toFixed(1)}%`);
  console.log(`  [MORTES (n=${stats.deaths})] Perto da parede: ${(stats.death_near_wall / Math.max(1, stats.deaths) * 100).toFixed(1)}% | Burst >=400 HP em 1 turno: ${(stats.death_burst_400 / Math.max(1, stats.deaths) * 100).toFixed(1)}% | Focado por >=2 naves: ${(stats.death_focused_2plus / Math.max(1, stats.deaths) * 100).toFixed(1)}%`);
  console.log(
    `  [ARMAS]          Torp=${(stats.shots[WEAPONS.TORPEDO]/totShots*100).toFixed(1)}% ` +
    `Gran=${(stats.shots[WEAPONS.GRENADE]/totShots*100).toFixed(1)}% ` +
    `Laser=${(stats.shots[WEAPONS.LASER]/totShots*100).toFixed(1)}% ` +
    `Triple=${(stats.shots[WEAPONS.TRIPLE_TORPEDO]/totShots*100).toFixed(1)}% ` +
    `Shield=${(stats.shots[WEAPONS.SHIELD]/totShots*100).toFixed(1)}% ` +
    `EMP=${(stats.shots[WEAPONS.EMP]/totShots*100).toFixed(1)}% ` +
    `Cloak=${(stats.shots[WEAPONS.CLOAK]/totShots*100).toFixed(1)}%`
  );
}

run_autopsy('v7-pure vs v5-pure', 'thornet-v7-pure', 'alphastar-pure', 45, 50);
run_autopsy('v7-100ms vs v5-100ms', 'thornet-v7-h2', 'alphastar-h2', 24, 100);
