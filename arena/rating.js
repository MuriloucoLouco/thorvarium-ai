'use strict';

const { solve_nash_regret_matching } = require('../agents/search/tactical_eval.js');

function fit_bt_elo(N, h2h_games, h2h_score, anchor_idx, anchor_rating, pair_prior = 0.25) {
  const elo = new Float64Array(N).fill(1000);
  const LN10_400 = Math.LN10 / 400;

  for (let pass = 0; pass < 800; pass += 1) {
    let max_step = 0;
    for (let i = 0; i < N; i += 1) {
      let grad = 0;
      let hess = 1e-6;
      let has_games = false;
      for (let j = 0; j < N; j += 1) {
        const g = h2h_games[i][j];
        if (g === 0 || i === j) continue;
        has_games = true;
        const g_eff = g + pair_prior;
        const s_eff = h2h_score[i][j] + 0.5 * pair_prior;
        const e_ij = 1 / (1 + Math.pow(10, (elo[j] - elo[i]) / 400));
        grad += LN10_400 * (s_eff - g_eff * e_ij);
        hess += LN10_400 * LN10_400 * g_eff * e_ij * (1 - e_ij);
      }
      if (!has_games) continue;
      const step = Math.max(-150, Math.min(150, (0.75 * grad) / hess));
      elo[i] += step;
      if (Math.abs(step) > max_step) max_step = Math.abs(step);
    }
    if (max_step < 1e-5) break;
  }

  let shift = 0;
  if (anchor_idx >= 0 && anchor_idx < N) {
    shift = anchor_rating - elo[anchor_idx];
  } else {
    const avg = elo.reduce((a, b) => a + b, 0) / Math.max(1, N);
    shift = 1000 - avg;
  }
  for (let i = 0; i < N; i += 1) elo[i] += shift;
  return elo;
}

function mulberry32_local(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Calcula ratings Elo iterativos (ancorando `anchor_name` em `anchor_rating` quando presente),
 * bootstrap pareado sobre o grafo completo (IC 95% e desvio-padrão incluindo erro acumulado),
 * teste de consistência χ² por aresta, Glicko-2 e Nash Meta-Rating.
 */
function compute_ratings(agent_names, matches, {
  anchor_name = 'legacy-dificil',
  anchor_rating = 1000,
  pair_prior = 1.0,
  bootstrap_iters = 400,
} = {}) {
  const idx_of = new Map(agent_names.map((name, i) => [name, i]));
  const N = agent_names.length;

  const stats = agent_names.map((name) => ({
    name,
    games: 0,
    wins: 0,
    losses: 0,
    draws: 0,
    total_rounds: 0,
    turn_ms_sum: 0,
    turn_count: 0,
  }));

  const h2h_score = Array.from({ length: N }, () => new Float64Array(N));
  const h2h_games = Array.from({ length: N }, () => new Int32Array(N));
  // Group mirrored pairs per unordered edge (lo, hi) for paired graph bootstrap
  const edge_pair_map = new Map();

  for (const m of matches) {
    const i = idx_of.get(m.p1);
    const j = idx_of.get(m.p2);
    if (i === undefined || j === undefined) continue;

    let s1 = 0.5;
    let s2 = 0.5;
    if (m.winner === 'team1') {
      s1 = 1;
      s2 = 0;
      stats[i].wins += 1;
      stats[j].losses += 1;
    } else if (m.winner === 'team2') {
      s1 = 0;
      s2 = 1;
      stats[j].wins += 1;
      stats[i].losses += 1;
    } else {
      stats[i].draws += 1;
      stats[j].draws += 1;
    }

    stats[i].games += 1;
    stats[j].games += 1;
    stats[i].total_rounds += m.rounds || 0;
    stats[j].total_rounds += m.rounds || 0;
    stats[i].turn_ms_sum += m.p1_ms_sum || 0;
    stats[i].turn_count += m.p1_turns || 0;
    stats[j].turn_ms_sum += m.p2_ms_sum || 0;
    stats[j].turn_count += m.p2_turns || 0;

    h2h_score[i][j] += s1;
    h2h_games[i][j] += 1;
    h2h_score[j][i] += s2;
    h2h_games[j][i] += 1;

    const lo = Math.min(i, j);
    const hi = Math.max(i, j);
    const edge_key = `${lo}:${hi}`;
    if (!edge_pair_map.has(edge_key)) edge_pair_map.set(edge_key, { lo, hi, pairs: new Map() });
    const pair_key = `${m.cenario ?? 0}:${m.seed ?? stats[i].games}`;
    const eObj = edge_pair_map.get(edge_key);
    if (!eObj.pairs.has(pair_key)) eObj.pairs.set(pair_key, { g: 0, s_lo: 0 });
    const pObj = eObj.pairs.get(pair_key);
    pObj.g += 1;
    pObj.s_lo += (i === lo ? s1 : s2);
  }

  const anchor_idx = idx_of.has(anchor_name) ? idx_of.get(anchor_name) : -1;
  const elo = fit_bt_elo(N, h2h_games, h2h_score, anchor_idx, anchor_rating, pair_prior);

  // Paired bootstrap over the full ladder graph (captures accumulated uncertainty!)
  const edges_arr = [...edge_pair_map.values()].map((e) => ({
    lo: e.lo,
    hi: e.hi,
    pairs: [...e.pairs.values()],
  }));
  const boot_samples = Array.from({ length: N }, () => []);
  if (bootstrap_iters > 0 && edges_arr.length > 0) {
    const rng = mulberry32_local(20270101);
    const b_games = Array.from({ length: N }, () => new Int32Array(N));
    const b_score = Array.from({ length: N }, () => new Float64Array(N));
    for (let b = 0; b < bootstrap_iters; b += 1) {
      for (let i = 0; i < N; i += 1) {
        b_games[i].fill(0);
        b_score[i].fill(0);
      }
      for (const edge of edges_arr) {
        const P = edge.pairs.length;
        let gSum = 0;
        let sLoSum = 0;
        for (let k = 0; k < P; k += 1) {
          const pick = edge.pairs[Math.floor(rng() * P)];
          gSum += pick.g;
          sLoSum += pick.s_lo;
        }
        b_games[edge.lo][edge.hi] = gSum;
        b_games[edge.hi][edge.lo] = gSum;
        b_score[edge.lo][edge.hi] = sLoSum;
        b_score[edge.hi][edge.lo] = gSum - sLoSum;
      }
      const b_elo = fit_bt_elo(N, b_games, b_score, anchor_idx, anchor_rating, pair_prior);
      for (let i = 0; i < N; i += 1) boot_samples[i].push(b_elo[i]);
    }
  }

  const boot_stats = boot_samples.map((arr, i) => {
    if (arr.length < 2) return { ci_lo: Math.round(elo[i]), ci_hi: Math.round(elo[i]), sd: 0 };
    arr.sort((a, b) => a - b);
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    const sd = Math.sqrt(arr.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (arr.length - 1));
    return {
      ci_lo: Math.round(arr[Math.floor(arr.length * 0.025)]),
      ci_hi: Math.round(arr[Math.floor(arr.length * 0.975)]),
      sd: Math.round(sd),
    };
  });

  // Goodness-of-fit chi2 across all played edges
  const edge_diagnostics = [];
  let chi2 = 0;
  for (let i = 0; i < N; i += 1) {
    for (let j = i + 1; j < N; j += 1) {
      const g = h2h_games[i][j];
      if (g === 0) continue;
      const obs = h2h_score[i][j] / g;
      const pred = 1 / (1 + Math.pow(10, (elo[j] - elo[i]) / 400));
      const var_p = Math.max(1e-6, (pred * (1 - pred)) / g);
      const z = (obs - pred) / Math.sqrt(var_p);
      chi2 += z * z;
      edge_diagnostics.push({
        a: agent_names[i],
        b: agent_names[j],
        games: g,
        score_a: h2h_score[i][j],
        obs_wr: Number(obs.toFixed(4)),
        pred_wr: Number(pred.toFixed(4)),
        z: Number(z.toFixed(2)),
      });
    }
  }
  const active_nodes = stats.filter((s) => s.games > 0).length;
  const chi2_df = Math.max(1, edge_diagnostics.length - Math.max(0, active_nodes - 1));

  // 2) Glicko-2 (1 período de avaliação a partir dos ratings Elo convergidos)
  const SCALE = 173.7178;
  const g_fn = (phi) => 1 / Math.sqrt(1 + (3 * phi * phi) / (Math.PI * Math.PI));
  const e_fn = (mu, mu_j, phi_j) => 1 / (1 + Math.exp(-g_fn(phi_j) * (mu - mu_j)));

  const mu = Array.from(elo, (r) => (r - 1000) / SCALE);
  const phi = new Array(N).fill(350 / SCALE);
  const glicko = [];

  for (let i = 0; i < N; i += 1) {
    let v_inv = 0;
    let delta_sum = 0;
    for (let j = 0; j < N; j += 1) {
      const g = h2h_games[i][j];
      if (g === 0 || i === j) continue;
      const gj = g_fn(phi[j]);
      const ej = e_fn(mu[i], mu[j], phi[j]);
      v_inv += g * gj * gj * ej * (1 - ej);
      delta_sum += gj * (h2h_score[i][j] - g * ej);
    }
    if (v_inv <= 0) {
      glicko.push({ rating: Math.round(elo[i]), rd: 350 });
      continue;
    }
    const v = 1 / v_inv;
    const phi_new = 1 / Math.sqrt(1 / (phi[i] * phi[i]) + 1 / v);
    const mu_new = mu[i] + phi_new * phi_new * delta_sum;
    glicko.push({
      rating: Math.round(1000 + mu_new * SCALE),
      rd: Math.round(phi_new * SCALE),
    });
  }

  // 3) Matriz de winrate (N x N) e Nash Meta-Rating (jogo soma-zero: winrate - 0.5)
  const winrate_matrix = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (__, j) => {
      if (i === j || h2h_games[i][j] === 0) return 0.5;
      return h2h_score[i][j] / h2h_games[i][j];
    })
  );
  const payoff_matrix = winrate_matrix.map((row) => row.map((w) => w - 0.5));
  const nash = solve_nash_regret_matching(payoff_matrix, 2000);

  const leaderboard = stats
    .map((s, i) => ({
      name: s.name,
      elo: Math.round(elo[i]),
      ci_lo: boot_stats[i].ci_lo,
      ci_hi: boot_stats[i].ci_hi,
      elo_sd: boot_stats[i].sd,
      glicko_rating: glicko[i].rating,
      glicko_rd: glicko[i].rd,
      nash_weight: Number((nash.row_strategy[i] || 0).toFixed(4)),
      games: s.games,
      wins: s.wins,
      draws: s.draws,
      losses: s.losses,
      winrate: s.games > 0 ? Number(((s.wins + 0.5 * s.draws) / s.games).toFixed(4)) : 0,
      avg_rounds: s.games > 0 ? Number((s.total_rounds / s.games).toFixed(2)) : 0,
      avg_ms_per_turn: s.turn_count > 0 ? Number((s.turn_ms_sum / s.turn_count).toFixed(2)) : 0,
    }))
    .sort((a, b) => b.elo - a.elo);

  return {
    leaderboard,
    agent_names,
    winrate_matrix,
    chi2: Number(chi2.toFixed(2)),
    chi2_df,
    edge_diagnostics,
  };
}

module.exports = { compute_ratings };
