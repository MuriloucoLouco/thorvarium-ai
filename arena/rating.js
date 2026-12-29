'use strict';

const { solve_nash_regret_matching } = require('../agents/search/tactical_eval.js');

/**
 * Calcula ratings Elo iterativos (ancorando `anchor_name` em `anchor_rating` quando presente),
 * Glicko-2 (rating + RD + intervalo de confiança 95%), matriz de winrate N x N
 * e Nash Meta-Rating (distribuição de equilíbrio sobre a matriz de confrontos).
 */
function compute_ratings(agent_names, matches, { anchor_name = 'legacy-dificil', anchor_rating = 1000 } = {}) {
  const idx_of = new Map(agent_names.map((name, i) => [name, i]));
  const N = agent_names.length;

  // Estatísticas individuais e matriz de confrontos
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
  }

  // 1) Elo por máxima verossimilhança (Bradley-Terry via Newton diagonal amortecido em escala Elo 400)
  // Suavização de Laplace por par jogado (0,5 empate virtual = +0,25 para cada lado) mantém
  // invictos (100%) finitos e invariantes à escala sem comprimir degraus longos.
  const elo = new Float64Array(N).fill(1000);
  const LN10_400 = Math.LN10 / 400;
  const PAIR_PRIOR_G = 1.0;

  for (let pass = 0; pass < 600; pass += 1) {
    let max_step = 0;
    for (let i = 0; i < N; i += 1) {
      if (stats[i].games === 0) continue;
      let grad = 0;
      let hess = 1e-6;
      for (let j = 0; j < N; j += 1) {
        const g = h2h_games[i][j];
        if (g === 0 || i === j) continue;
        const g_eff = g + PAIR_PRIOR_G;
        const s_eff = h2h_score[i][j] + 0.5 * PAIR_PRIOR_G;
        const e_ij = 1 / (1 + Math.pow(10, (elo[j] - elo[i]) / 400));
        grad += LN10_400 * (s_eff - g_eff * e_ij);
        hess += LN10_400 * LN10_400 * g_eff * e_ij * (1 - e_ij);
      }
      const step = Math.max(-150, Math.min(150, (0.75 * grad) / hess));
      elo[i] += step;
      if (Math.abs(step) > max_step) max_step = Math.abs(step);
    }
    if (max_step < 1e-4) break;
  }

  // Ancora no baseline escolhido (ou média 1000)
  let shift = 0;
  if (idx_of.has(anchor_name)) {
    shift = anchor_rating - elo[idx_of.get(anchor_name)];
  } else {
    const avg = elo.reduce((a, b) => a + b, 0) / Math.max(1, N);
    shift = 1000 - avg;
  }
  for (let i = 0; i < N; i += 1) elo[i] += shift;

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
  };
}

module.exports = { compute_ratings };
