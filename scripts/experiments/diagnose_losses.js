'use strict';

/**
 * Benchmark A/B espelhado com diagnóstico compacto de derrotas (~15 linhas).
 * Compara qualquer agente `--agent` contra `--opp` em cenários 0, 1, 2 espelhados.
 *
 * Uso:
 *   node scripts/diagnose_losses.js --agent super-hybrid-v6 --opp alphastar-h2 --budget 500 --pairs 32 --workers 8 --threads 1
 */

const os = require('node:os');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, mulberry32, generate_scenario } = require('../../engine/js/index.js');
const { create_agent } = require('../../agents/registry.js');

function parse_args(argv) {
  const opts = {
    agent: 'super-hybrid-v6',
    opp: 'alphastar-h2',
    budget: 500,
    pairs: 32,
    workers: 8,
    threads: 1,
    max_rounds: 32,
    model_path: null,
    opp_model_path: null,
    seed_offset: 0,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--agent' && argv[i + 1]) opts.agent = argv[++i];
    else if (a === '--opp' && argv[i + 1]) opts.opp = argv[++i];
    else if (a === '--budget' && argv[i + 1]) opts.budget = Math.max(50, Number(argv[++i]) || 500);
    else if (a === '--pairs' && argv[i + 1]) opts.pairs = Math.max(2, Number(argv[++i]) || 32);
    else if (a === '--workers' && argv[i + 1]) opts.workers = Math.max(1, Number(argv[++i]) || 8);
    else if (a === '--threads' && argv[i + 1]) opts.threads = Math.max(1, Number(argv[++i]) || 1);
    else if (a === '--max-rounds' && argv[i + 1]) opts.max_rounds = Math.max(8, Number(argv[++i]) || 32);
    else if (a === '--model' && argv[i + 1]) opts.model_path = path.resolve(argv[++i]);
    else if (a === '--opp-model' && argv[i + 1]) opts.opp_model_path = path.resolve(argv[++i]);
    else if (a === '--seed-offset' && argv[i + 1]) opts.seed_offset = Number(argv[++i]) || 0;
  }
  return opts;
}

function elo_d(wr) {
  if (wr >= 0.999) return '>+600';
  if (wr <= 0.001) return '<-600';
  const d = Math.round(-400 * Math.log10(1 / wr - 1));
  return `${d >= 0 ? '+' : ''}${d}`;
}

function has_weapon(ships, wep) {
  return ships.some((s) => s.arma1 === wep || s.arma2 === wep);
}

if (!isMainThread) {
  const { tasks, opts } = workerData;
  const a_opts = { threads: opts.threads };
  const b_opts = { threads: opts.threads };
  if (opts.model_path) a_opts.model_path = opts.model_path;
  if (opts.opp_model_path) b_opts.model_path = opts.opp_model_path;
  const agentA = create_agent(opts.agent, a_opts);
  const agentB = create_agent(opts.opp, b_opts);

  const results = [];
  for (const t of tasks) {
    const rng_setup = mulberry32(t.seed);
    const cen = t.pair_idx % 3;
    const scenario = generate_scenario(cen, rng_setup);
    const l1_base = agentA.choose_loadout({ equipe: 1, seed: t.seed + 11, rng: rng_setup });
    const l2_base = agentB.choose_loadout({ equipe: 2, seed: t.seed + 29, rng: rng_setup });
    l1_base.scenario = scenario;
    l2_base.scenario = scenario;

    for (let swap = 0; swap < 2; swap += 1) {
      const a_is_t1 = swap === 0;
      const p1 = a_is_t1 ? agentA : agentB;
      const p2 = a_is_t1 ? agentB : agentA;
      const c1 = {
        ...(a_is_t1 ? l1_base : l2_base),
        equipe: 1,
        scenario,
        ships: (a_is_t1 ? l1_base : l2_base).ships.map((s) => ({ ...s })),
      };
      const c2 = {
        ...(a_is_t1 ? l2_base : l1_base),
        equipe: 2,
        scenario,
        ships: (a_is_t1 ? l2_base : l1_base).ships.map((s) => ({ ...s })),
      };
      const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });
      const rng1 = mulberry32(t.seed * 17 + swap * 101 + 3);
      const rng2 = mulberry32(t.seed * 31 + swap * 211 + 7);
      const my_team = a_is_t1 ? 1 : 2;
      const opp_team = a_is_t1 ? 2 : 1;
      const my_ships_init = a_is_t1 ? c1.ships : c2.ships;
      const opp_ships_init = a_is_t1 ? c2.ships : c1.ships;

      let rounds = 0;
      let my_killed_early = 0;
      let early_recorded = false;
      while (!eng.outcome && rounds < opts.max_rounds) {
        const m1 = p1.plan_turn(eng, 1, { time_budget_ms: opts.budget, seed: t.seed + rounds * 13 + swap, rng: rng1 });
        const m2 = p2.plan_turn(eng, 2, { time_budget_ms: opts.budget, seed: t.seed + rounds * 29 + swap + 5, rng: rng2 });
        eng.resolve_turn(m1, m2);
        rounds += 1;
        if (!early_recorded && rounds === 3) {
          early_recorded = true;
          let alive = 0;
          for (const s of eng.ships.values()) if (s.team === my_team && s.alive) alive += 1;
          my_killed_early = 3 - alive;
        }
      }

      let my_hp_end = 0;
      let opp_hp_end = 0;
      for (const s of eng.ships.values()) {
        if (!s.alive) continue;
        if (s.team === my_team) my_hp_end += Math.max(0, s.hp);
        else opp_hp_end += Math.max(0, s.hp);
      }

      let winner = eng.outcome || 'draw';
      if (winner === 'team1_win') winner = 'team1';
      if (winner === 'team2_win') winner = 'team2';
      let a_res = 0.5;
      if (a_is_t1) {
        if (winner === 'team1') a_res = 1.0;
        else if (winner === 'team2') a_res = 0.0;
      } else {
        if (winner === 'team2') a_res = 1.0;
        else if (winner === 'team1') a_res = 0.0;
      }

      results.push({
        pair_idx: t.pair_idx,
        cen,
        a_res,
        rounds,
        timeout: !eng.outcome,
        my_hp_end,
        opp_hp_end,
        my_killed_early,
        has_cloak: has_weapon(my_ships_init, WEAPONS.CLOAK) || has_weapon(opp_ships_init, WEAPONS.CLOAK),
        has_emp: has_weapon(my_ships_init, WEAPONS.EMP) || has_weapon(opp_ships_init, WEAPONS.EMP),
        has_shield: has_weapon(my_ships_init, WEAPONS.SHIELD) || has_weapon(opp_ships_init, WEAPONS.SHIELD),
      });
    }
  }
  parentPort.postMessage(results);
} else {
  const opts = parse_args(process.argv.slice(2));
  const t0 = Date.now();
  const all_tasks = [];
  for (let p = 0; p < opts.pairs; p += 1) {
    all_tasks.push({ pair_idx: p, seed: 5000 + opts.seed_offset + p * 97 });
  }
  const n_workers = Math.min(opts.workers, all_tasks.length, os.cpus().length);
  const buckets = Array.from({ length: n_workers }, () => []);
  all_tasks.forEach((t, idx) => buckets[idx % n_workers].push(t));

  let done = 0;
  const all_res = [];
  for (let w = 0; w < n_workers; w += 1) {
    const worker = new Worker(__filename, { workerData: { tasks: buckets[w], opts } });
    worker.on('message', (res) => {
      all_res.push(...res);
      done += 1;
      if (done === n_workers) {
        let win = 0, draw = 0, loss = 0, rounds = 0;
        const by_cen = [
          { w: 0, d: 0, l: 0 },
          { w: 0, d: 0, l: 0 },
          { w: 0, d: 0, l: 0 },
        ];
        const losses = [];
        const tag_stats = {
          cloak: { w: 0, d: 0, l: 0 },
          emp: { w: 0, d: 0, l: 0 },
          shield: { w: 0, d: 0, l: 0 },
        };
        for (const r of all_res) {
          rounds += r.rounds;
          if (r.a_res > 0.75) {
            win += 1;
            by_cen[r.cen].w += 1;
            if (r.has_cloak) tag_stats.cloak.w += 1;
            if (r.has_emp) tag_stats.emp.w += 1;
            if (r.has_shield) tag_stats.shield.w += 1;
          } else if (r.a_res < 0.25) {
            loss += 1;
            by_cen[r.cen].l += 1;
            losses.push(r);
            if (r.has_cloak) tag_stats.cloak.l += 1;
            if (r.has_emp) tag_stats.emp.l += 1;
            if (r.has_shield) tag_stats.shield.l += 1;
          } else {
            draw += 1;
            by_cen[r.cen].d += 1;
            if (r.has_cloak) tag_stats.cloak.d += 1;
            if (r.has_emp) tag_stats.emp.d += 1;
            if (r.has_shield) tag_stats.shield.d += 1;
          }
        }
        const total = win + draw + loss;
        const wr = (win + 0.5 * draw) / Math.max(1, total);
        const sec = ((Date.now() - t0) / 1000).toFixed(1);
        console.log(
          `[DIAG ${sec}s] ${opts.agent} vs ${opts.opp} @ ${opts.budget}ms (${total}g): ` +
            `${win}W-${draw}D-${loss}L | WR=${(wr * 100).toFixed(1)}% | Elo=${elo_d(wr)} | avgR=${(rounds / total).toFixed(1)}`
        );
        for (let c = 0; c < 3; c += 1) {
          const bc = by_cen[c];
          const tot = bc.w + bc.d + bc.l;
          const cwr = (bc.w + 0.5 * bc.d) / Math.max(1, tot);
          console.log(`  Cen${c}: ${bc.w}W-${bc.d}D-${bc.l}L (${(cwr * 100).toFixed(1)}%, ${elo_d(cwr)})`);
        }
        if (losses.length > 0) {
          const avg_lr = losses.reduce((s, r) => s + r.rounds, 0) / losses.length;
          const early = losses.filter((r) => r.rounds <= 6).length;
          const mid = losses.filter((r) => r.rounds >= 7 && r.rounds <= 14).length;
          const late = losses.filter((r) => r.rounds >= 15).length;
          const avg_my_hp = losses.reduce((s, r) => s + r.my_hp_end, 0) / losses.length;
          const avg_op_hp = losses.reduce((s, r) => s + r.opp_hp_end, 0) / losses.length;
          const early_k = losses.reduce((s, r) => s + r.my_killed_early, 0) / losses.length;
          const t_out = losses.filter((r) => r.timeout).length;
          console.log(
            `  Losses(${losses.length}): avgR=${avg_lr.toFixed(1)} [<=6:${early} 7-14:${mid} >=15:${late}] ` +
              `endHP=${avg_my_hp.toFixed(0)}/${avg_op_hp.toFixed(0)} lostByR3=${early_k.toFixed(2)} timeout=${t_out}`
          );
        }
        const fmt_tag = (k) => {
          const ts = tag_stats[k];
          const tot = ts.w + ts.d + ts.l;
          if (!tot) return `${k}:0g`;
          return `${k}:${(((ts.w + 0.5 * ts.d) / tot) * 100).toFixed(0)}%(${tot}g)`;
        };
        console.log(`  Tags: ${fmt_tag('cloak')} | ${fmt_tag('emp')} | ${fmt_tag('shield')}`);
      }
    });
    worker.on('error', (err) => {
      console.error(err);
      process.exit(1);
    });
  }
}
