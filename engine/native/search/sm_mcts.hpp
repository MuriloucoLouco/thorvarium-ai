#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "../nn/alphastar_cpp.hpp"

namespace thor {

struct SmMctsConfig {
  double budget_ms = 500.0;
  double as_value_blend = 0.35;
  double explore_c = 0.22;         // UCB exploration bonus for active Nash pair selection
  double pw_c = 2.0;               // Progressive Widening constant at internal nodes
  double pw_alpha = 1.6;           // Progressive Widening exponent
  int max_depth = 8;               // Max lookahead depth in plies (variable depth!)
  int max_internal_k = 4;          // Max actions per player at internal tree nodes (keeps K*M compact & sharp)
  int max_nodes = 14000;           // Hard memory cap per tree
  double value_scale = 1400.0;     // Tanh scaling for tactical+NNUE score -> [-1, 1]
  int threads = 1;                 // Root-parallel trees via OpenMP
  uint32_t seed = 1;
};

struct SmMctsResult {
  std::vector<TeamPlan> plans;
  std::vector<double> strategy;
  std::vector<double> q_values;
  std::vector<int> visits;
  int total_sims = 0;
  int total_nodes = 0;
  int max_depth_reached = 0;
  int as_evals = 0;
};

// Pure RM+ bandit helpers (kept for unit tests & bandit-matrix verification)
inline void rm_plus_compute_strategy(
    const std::vector<double>& reg,
    double gamma,
    std::vector<double>& sigma_out,
    std::vector<double>& prob_out) {
  const int n = static_cast<int>(reg.size());
  sigma_out.resize(n);
  prob_out.resize(n);
  if (n <= 0) return;

  double sum_r = 0.0;
  for (int i = 0; i < n; ++i) sum_r += (reg[i] > 0.0 ? reg[i] : 0.0);

  if (sum_r > 1e-12) {
    const double inv = 1.0 / sum_r;
    for (int i = 0; i < n; ++i) sigma_out[i] = (reg[i] > 0.0 ? reg[i] * inv : 0.0);
  } else {
    const double uni = 1.0 / static_cast<double>(n);
    for (int i = 0; i < n; ++i) sigma_out[i] = uni;
  }

  const double eff_gamma = std::max(0.01, std::min(0.5, gamma));
  const double uni_part = eff_gamma / static_cast<double>(n);
  for (int i = 0; i < n; ++i) {
    prob_out[i] = (1.0 - eff_gamma) * sigma_out[i] + uni_part;
  }
}

inline void rm_plus_bandit_update(
    std::vector<double>& reg,
    std::vector<double>& strat_sum,
    const std::vector<double>& sigma,
    const std::vector<double>& prob,
    int played_idx,
    double reward_01,
    double weight) {
  const int n = static_cast<int>(reg.size());
  if (n <= 0 || played_idx < 0 || played_idx >= n) return;
  const double p = std::max(1e-6, prob[played_idx]);
  const double r_over_p = reward_01 / p;
  const double sig_i = sigma[played_idx];

  for (int a = 0; a < n; ++a) {
    const double ind = (a == played_idx) ? 1.0 : 0.0;
    const double delta = (ind - sig_i) * r_over_p;
    reg[a] = std::max(0.0, reg[a] + delta);
    strat_sum[a] += weight * sigma[a];
  }
}

// Fast exact full-information CFR+ / RM+ solver for a K x M zero-sum matrix (zero sampling variance!).
// Returns game value v = row^T * Q * col, and writes normalized Nash strategies into row_out / col_out.
inline double solve_matrix_cfr_plus(
    const double* Q,
    int K,
    int M,
    int iters,
    std::vector<double>& row_out,
    std::vector<double>& col_out) {
  row_out.assign(K, 1.0 / std::max(1, K));
  col_out.assign(M, 1.0 / std::max(1, M));
  if (K <= 0 || M <= 0) return 0.0;
  if (K == 1 && M == 1) return Q[0];

  double reg_r[16] = {0.0};
  double reg_c[16] = {0.0};
  double sum_r[16] = {0.0};
  double sum_c[16] = {0.0};
  double sr[16], sc[16];
  double u_r[16], u_c[16];

  const int kk = std::min(K, 16);
  const int mm = std::min(M, 16);

  for (int t = 1; t <= iters; ++t) {
    double tr = 0.0, tc = 0.0;
    for (int i = 0; i < kk; ++i) tr += reg_r[i];
    for (int j = 0; j < mm; ++j) tc += reg_c[j];
    if (tr > 1e-12) {
      const double inv = 1.0 / tr;
      for (int i = 0; i < kk; ++i) sr[i] = reg_r[i] * inv;
    } else {
      const double u = 1.0 / kk;
      for (int i = 0; i < kk; ++i) sr[i] = u;
    }
    if (tc > 1e-12) {
      const double inv = 1.0 / tc;
      for (int j = 0; j < mm; ++j) sc[j] = reg_c[j] * inv;
    } else {
      const double u = 1.0 / mm;
      for (int j = 0; j < mm; ++j) sc[j] = u;
    }

    double v = 0.0;
    for (int i = 0; i < kk; ++i) {
      double s = 0.0;
      const double* row_q = Q + i * M;
      for (int j = 0; j < mm; ++j) s += row_q[j] * sc[j];
      u_r[i] = s;
      v += sr[i] * s;
    }
    for (int j = 0; j < mm; ++j) {
      double s = 0.0;
      for (int i = 0; i < kk; ++i) s += sr[i] * Q[i * M + j];
      u_c[j] = s;
    }

    const double wt = static_cast<double>(t);
    for (int i = 0; i < kk; ++i) {
      reg_r[i] = std::max(0.0, reg_r[i] + (u_r[i] - v));
      sum_r[i] += wt * sr[i];
    }
    for (int j = 0; j < mm; ++j) {
      reg_c[j] = std::max(0.0, reg_c[j] + (v - u_c[j]));
      sum_c[j] += wt * sc[j];
    }
  }

  double sr_tot = 0.0, sc_tot = 0.0;
  for (int i = 0; i < kk; ++i) sr_tot += sum_r[i];
  for (int j = 0; j < mm; ++j) sc_tot += sum_c[j];
  for (int i = 0; i < kk; ++i) row_out[i] = (sr_tot > 1e-12) ? (sum_r[i] / sr_tot) : (1.0 / kk);
  for (int j = 0; j < mm; ++j) col_out[j] = (sc_tot > 1e-12) ? (sum_c[j] / sc_tot) : (1.0 / mm);

  double eq_val = 0.0;
  for (int i = 0; i < kk; ++i) {
    for (int j = 0; j < mm; ++j) {
      eq_val += row_out[i] * Q[i * M + j] * col_out[j];
    }
  }
  return eq_val;
}

struct SmMctsNode {
  State state{};
  int depth = 0;
  bool is_terminal = false;
  double leaf_val = 0.0; // static neural+NNUE value in [-1, 1]
  double eq_val = 0.0;   // backed-up equilibrium value in [-1, 1]

  AlphaStarNetCPP::Output out_my{};
  AlphaStarNetCPP::Output out_opp{};

  std::vector<TeamPlan> my_actions;
  std::vector<TeamPlan> opp_actions;

  // Exact empirical payoff matrix Q[i * M + j] and visit counts N[i * M + j]
  std::vector<double> q_mat;
  std::vector<int> n_mat;
  std::vector<int> child_idx; // -1 if not expanded yet

  std::vector<double> sigma_my;
  std::vector<double> sigma_opp;
  bool matrix_initialized = false;
  int visits = 0;
};

template <typename EvalFn, typename ResolveFn, typename SanitizeFn, typename CombineFn>
inline SmMctsResult run_sm_mcts_rm_plus(
    const State& root_state,
    int team,
    const std::vector<TeamPlan>& root_my_actions,
    const std::vector<TeamPlan>& root_opp_actions,
    const AlphaStarNetCPP& as_net,
    const SmMctsConfig& cfg,
    EvalFn&& eval_tac_fn,
    ResolveFn&& resolve_turn_fn,
    SanitizeFn&& sanitize_plan_fn,
    CombineFn&& combine_moves_fn) {
  SmMctsResult final_res;
  const int K_root = static_cast<int>(root_my_actions.size());
  const int M_root = static_cast<int>(root_opp_actions.size());
  if (K_root == 0 || M_root == 0) return final_res;

  final_res.plans = root_my_actions;
  final_res.strategy.assign(K_root, 1.0 / K_root);
  final_res.q_values.assign(K_root, 0.0);
  final_res.visits.assign(K_root, 0);

  const int enemy_team = (team == 1) ? 2 : 1;
  const int n_threads = std::max(1, std::min(16, cfg.threads));
  const auto t_start = std::chrono::steady_clock::now();

  auto evaluate_state = [&](SmMctsNode& node, int& local_as_evals, bool need_policy) {
    if (node.state.outcome != 0) {
      node.is_terminal = true;
      const double depth_pen = 0.002 * static_cast<double>(node.depth);
      if (node.state.outcome == team) node.leaf_val = std::max(0.5, 1.0 - depth_pen);
      else if (node.state.outcome == enemy_team) node.leaf_val = std::min(-0.5, -1.0 + depth_pen);
      else node.leaf_val = 0.0;
      node.eq_val = node.leaf_val;
      return;
    }

    const double tac_raw = eval_tac_fn(node.state);
    const double v_tac = std::tanh(tac_raw / cfg.value_scale);

    if (as_net.enabled) {
      as_net.forward_state_pair(node.state, team, node.out_my, enemy_team, node.out_opp, need_policy);
      local_as_evals += 2;
      const double v_as = 0.5 * (static_cast<double>(node.out_my.value) - static_cast<double>(node.out_opp.value));
      node.leaf_val = (1.0 - cfg.as_value_blend) * v_tac + cfg.as_value_blend * v_as;
    } else {
      node.leaf_val = v_tac;
    }
    node.eq_val = node.leaf_val;
  };

  auto init_node_matrix = [&](SmMctsNode& node, Rng& rng) {
    if (node.matrix_initialized) return;
    if (node.my_actions.empty() && as_net.enabled) {
      const int k_init = (node.depth == 1) ? std::min(3, cfg.max_internal_k) : std::min(2, cfg.max_internal_k);
      for (int k = 0; k < k_init; ++k) {
        const float temp = (k == 0) ? 0.0f : (k == 1 ? 0.65f : 0.95f);
        TeamPlan p = as_net.decode_plan_ar(node.state, team, node.out_my, temp, &rng);
        sanitize_plan_fn(node.state, team, p);
        node.my_actions.push_back(p);
      }
    }
    if (node.opp_actions.empty() && as_net.enabled) {
      const int m_init = (node.depth == 1) ? std::min(3, cfg.max_internal_k) : std::min(2, cfg.max_internal_k);
      for (int m = 0; m < m_init; ++m) {
        const float temp = (m == 0) ? 0.0f : (m == 1 ? 0.65f : 0.95f);
        TeamPlan q = as_net.decode_plan_ar(node.state, enemy_team, node.out_opp, temp, &rng);
        sanitize_plan_fn(node.state, enemy_team, q);
        node.opp_actions.push_back(q);
      }
    }
    const int K = static_cast<int>(node.my_actions.size());
    const int M = static_cast<int>(node.opp_actions.size());
    node.q_mat.assign(K * M, node.leaf_val);
    node.n_mat.assign(K * M, 0);
    node.child_idx.assign(K * M, -1);
    node.sigma_my.assign(K, 1.0 / std::max(1, K));
    node.sigma_opp.assign(M, 1.0 / std::max(1, M));
    node.matrix_initialized = true;
  };

  // Pre-evaluate root's exact 1-ply K_root x M_root matrix in parallel (shared across root-parallel trees!)
  // This gives ZERO-variance ground-truth 1-ply foundation before deep tree search begins!
  std::vector<double> root_q0(K_root * M_root, 0.0);
  std::vector<State> root_child_states(K_root * M_root);
  std::vector<AlphaStarNetCPP::Output> root_child_out_my(K_root * M_root);
  std::vector<AlphaStarNetCPP::Output> root_child_out_opp(K_root * M_root);
  std::vector<uint8_t> root_child_term(K_root * M_root, 0);
  int pre_as_evals = 0;

  #pragma omp parallel for schedule(dynamic) reduction(+:pre_as_evals) if(n_threads > 1) num_threads(n_threads)
  for (int idx = 0; idx < K_root * M_root; ++idx) {
    const int i = idx / M_root;
    const int j = idx % M_root;
    State sim = root_state;
    Move combined[7];
    if (team == 1) combine_moves_fn(root_my_actions[i], root_opp_actions[j], combined);
    else combine_moves_fn(root_opp_actions[j], root_my_actions[i], combined);
    resolve_turn_fn(sim, combined);
    root_child_states[idx] = sim;

    if (sim.outcome != 0) {
      root_child_term[idx] = 1;
      if (sim.outcome == team) root_q0[idx] = 0.998;
      else if (sim.outcome == enemy_team) root_q0[idx] = -0.998;
      else root_q0[idx] = 0.0;
    } else {
      const double tac_raw = eval_tac_fn(sim);
      const double v_tac = std::tanh(tac_raw / cfg.value_scale);
      if (as_net.enabled) {
        as_net.forward_state_pair(sim, team, root_child_out_my[idx], enemy_team, root_child_out_opp[idx], true);
        pre_as_evals += 2;
        const double v_as = 0.5 * (static_cast<double>(root_child_out_my[idx].value) -
                                   static_cast<double>(root_child_out_opp[idx].value));
        root_q0[idx] = (1.0 - cfg.as_value_blend) * v_tac + cfg.as_value_blend * v_as;
      } else {
        root_q0[idx] = v_tac;
      }
    }
  }

  // Per-thread root Q-matrix aggregation (Root Parallelization)
  std::vector<std::vector<double>> thr_q_mat(n_threads, root_q0);
  std::vector<std::vector<int>> thr_n_mat(n_threads, std::vector<int>(K_root * M_root, 1));
  std::vector<int> thr_sims(n_threads, 0);
  std::vector<int> thr_nodes(n_threads, 0);
  std::vector<int> thr_max_d(n_threads, 1);
  std::vector<int> thr_as_evals(n_threads, 0);

  #pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (int tid = 0; tid < n_threads; ++tid) {
    Rng local_rng(cfg.seed + static_cast<uint32_t>(tid * 7919 + 17));
    int local_as_evals = 0;
    int local_max_depth = 1;

    std::vector<SmMctsNode> nodes;
    nodes.reserve(std::min(cfg.max_nodes, 2048));
    nodes.emplace_back();
    {
      SmMctsNode& root = nodes[0];
      root.state = root_state;
      root.depth = 0;
      root.my_actions = root_my_actions;
      root.opp_actions = root_opp_actions;
      root.q_mat = root_q0;
      root.n_mat.assign(K_root * M_root, 1);
      root.child_idx.assign(K_root * M_root, -1);
      root.matrix_initialized = true;
      root.visits = K_root * M_root;
      root.eq_val = solve_matrix_cfr_plus(root.q_mat.data(), K_root, M_root, 80, root.sigma_my, root.sigma_opp);
    }

    // Materialize depth-1 children from pre-evaluated states (zero extra forward passes!)
    for (int idx = 0; idx < K_root * M_root; ++idx) {
      const int cid = static_cast<int>(nodes.size());
      nodes[0].child_idx[idx] = cid;
      nodes.emplace_back();
      SmMctsNode& ch = nodes[cid];
      ch.state = root_child_states[idx];
      ch.depth = 1;
      ch.is_terminal = (root_child_term[idx] != 0);
      ch.leaf_val = root_q0[idx];
      ch.eq_val = root_q0[idx];
      ch.out_my = root_child_out_my[idx];
      ch.out_opp = root_child_out_opp[idx];
    }

    struct PathStep {
      int node_idx;
      int cell_idx;
    };
    std::vector<PathStep> path;
    path.reserve(cfg.max_depth + 2);

    int sim_count = 0;
    while (true) {
      if ((sim_count & 3) == 0) {
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        if (elapsed >= cfg.budget_ms) break;
      }

      path.clear();
      int cur_idx = 0;

      // 1. Selection guided by Nash Equilibrium Support + UCB Bonus (GT-CFR style)
      while (true) {
        SmMctsNode& node = nodes[cur_idx];
        if (node.is_terminal || node.depth >= cfg.max_depth) break;
        if (!node.matrix_initialized) init_node_matrix(node, local_rng);

        const int K = static_cast<int>(node.my_actions.size());
        const int M = static_cast<int>(node.opp_actions.size());
        if (K == 0 || M == 0) break;

        // Pick joint pair (i, j) maximizing Nash-prior-weighted exploration score:
        // prioritizes unvisited cells first at internal nodes, then active Nash support cells!
        int best_cell = 0;
        double best_score = -1e18;
        const double sqrt_n = std::sqrt(static_cast<double>(node.visits + 1));
        const double eps_mix = (node.depth == 0) ? 0.12 : 0.18;

        for (int i = 0; i < K; ++i) {
          const double pi = (1.0 - eps_mix) * node.sigma_my[i] + eps_mix / K;
          for (int j = 0; j < M; ++j) {
            const int cell = i * M + j;
            const double pj = (1.0 - eps_mix) * node.sigma_opp[j] + eps_mix / M;
            const double prior_ij = pi * pj;
            const int nij = node.n_mat[cell];
            // Unvisited internal cells get high priority so matrix is populated fast
            const double ucb = (nij == 0)
                ? (10.0 * prior_ij + 1.0 + 0.01 * local_rng.next())
                : (prior_ij * sqrt_n / static_cast<double>(nij + 1) + 0.005 * local_rng.next());
            if (ucb > best_score) {
              best_score = ucb;
              best_cell = cell;
            }
          }
        }

        path.push_back({cur_idx, best_cell});
        const int existing_child = node.child_idx[best_cell];
        if (existing_child >= 0) {
          cur_idx = existing_child;
          continue;
        }

        // Expand new child at (i, j)
        const int i = best_cell / M;
        const int j = best_cell % M;
        State next_st = node.state;
        Move combined[7];
        if (team == 1) combine_moves_fn(node.my_actions[i], node.opp_actions[j], combined);
        else combine_moves_fn(node.opp_actions[j], node.my_actions[i], combined);
        resolve_turn_fn(next_st, combined);

        const int next_depth = node.depth + 1;
        if (next_depth > local_max_depth) local_max_depth = next_depth;

        if (static_cast<int>(nodes.size()) < cfg.max_nodes) {
          const int new_idx = static_cast<int>(nodes.size());
          node.child_idx[best_cell] = new_idx;
          nodes.emplace_back();
          SmMctsNode& child = nodes[new_idx];
          child.state = next_st;
          child.depth = next_depth;
          evaluate_state(child, local_as_evals, next_depth < cfg.max_depth);
          cur_idx = new_idx;
        } else {
          // Memory cap: evaluate without inserting
          SmMctsNode tmp;
          tmp.state = next_st;
          tmp.depth = next_depth;
          evaluate_state(tmp, local_as_evals, false);
          // Directly update leaf step
          const double v_leaf = tmp.eq_val;
          node.n_mat[best_cell] += 1;
          // Blend static 1-ply value (0.55) with deeper backed-up equilibrium value (0.45)
          const double alpha = 1.0 / static_cast<double>(node.n_mat[best_cell]);
          node.q_mat[best_cell] += alpha * (v_leaf - node.q_mat[best_cell]);
          node.visits += 1;
          node.eq_val = solve_matrix_cfr_plus(node.q_mat.data(), K, M, 40, node.sigma_my, node.sigma_opp);
          path.pop_back();
          break;
        }
        break;
      }

      // 2. Exact Equilibrium Backpropagation (GT-CFR / Student of Games style)
      // Each parent cell Q[i][j] tracks the exact backed-up equilibrium value of child(i,j)!
      for (int p = static_cast<int>(path.size()) - 1; p >= 0; --p) {
        const int nid = path[p].node_idx;
        const int cell = path[p].cell_idx;
        SmMctsNode& node = nodes[nid];
        const int cid = node.child_idx[cell];
        const double child_v = (cid >= 0) ? nodes[cid].eq_val : node.q_mat[cell];

        node.n_mat[cell] += 1;
        // For depth 0, ramp deep equilibrium weight smoothly by visit count (prevents 1-leaf noise)
        if (node.depth == 0 && cid >= 0) {
          const double base_v = nodes[cid].leaf_val;
          const double deep_v = nodes[cid].eq_val;
          const double w_deep = 0.45 * std::min(1.0, static_cast<double>(node.n_mat[cell] - 1) / 3.0);
          node.q_mat[cell] = (1.0 - w_deep) * base_v + w_deep * deep_v;
        } else if (cid >= 0) {
          const double base_v = nodes[cid].leaf_val;
          const double deep_v = nodes[cid].eq_val;
          const double w_deep = 0.60 * std::min(1.0, static_cast<double>(node.n_mat[cell] - 1) / 2.0);
          node.q_mat[cell] = (1.0 - w_deep) * base_v + w_deep * deep_v;
        } else {
          node.q_mat[cell] = child_v;
        }

        node.visits += 1;
        const int K = static_cast<int>(node.my_actions.size());
        const int M = static_cast<int>(node.opp_actions.size());
        const int cfr_iters = (node.depth == 0) ? 80 : 35;
        node.eq_val = solve_matrix_cfr_plus(node.q_mat.data(), K, M, cfr_iters, node.sigma_my, node.sigma_opp);
      }

      sim_count += 1;
    }

    thr_q_mat[tid] = nodes[0].q_mat;
    thr_n_mat[tid] = nodes[0].n_mat;
    thr_sims[tid] = sim_count;
    thr_nodes[tid] = static_cast<int>(nodes.size());
    thr_max_d[tid] = local_max_depth;
    thr_as_evals[tid] = local_as_evals;
  }

  // Merge root Q-matrices across threads weighted by cell visit counts,
  // and apply col-wise horizon calibration for cells that only received the initial 1-ply eval.
  std::vector<double> merged_q(K_root * M_root, 0.0);
  std::vector<int> merged_n(K_root * M_root, 0);
  std::vector<double> col_d_sum(M_root, 0.0);
  std::vector<int> col_d_cnt(M_root, 0);
  double glob_d_sum = 0.0;
  int glob_d_cnt = 0;

  for (int idx = 0; idx < K_root * M_root; ++idx) {
    double q_acc = 0.0;
    int n_acc = 0;
    for (int tid = 0; tid < n_threads; ++tid) {
      q_acc += static_cast<double>(thr_n_mat[tid][idx]) * thr_q_mat[tid][idx];
      n_acc += thr_n_mat[tid][idx];
    }
    merged_q[idx] = (n_acc > 0) ? (q_acc / n_acc) : root_q0[idx];
    merged_n[idx] = n_acc;
    if (n_acc > n_threads && !root_child_term[idx]) {
      const double d = merged_q[idx] - root_q0[idx];
      const int j = idx % M_root;
      col_d_sum[j] += d;
      col_d_cnt[j] += 1;
      glob_d_sum += d;
      glob_d_cnt += 1;
    }
  }
  if (glob_d_cnt > 0) {
    const double glob_d = glob_d_sum / glob_d_cnt;
    for (int idx = 0; idx < K_root * M_root; ++idx) {
      if (merged_n[idx] <= n_threads && !root_child_term[idx]) {
        const int j = idx % M_root;
        const double cd = (col_d_cnt[j] > 0) ? (col_d_sum[j] / col_d_cnt[j]) : glob_d;
        merged_q[idx] = std::max(-1.0, std::min(1.0, root_q0[idx] + cd));
      }
    }
  }

  std::vector<double> final_row, final_col;
  solve_matrix_cfr_plus(merged_q.data(), K_root, M_root, 250, final_row, final_col);
  final_res.strategy = final_row;

  for (int i = 0; i < K_root; ++i) {
    double q_vs_nash = 0.0;
    int row_vis = 0;
    for (int j = 0; j < M_root; ++j) {
      q_vs_nash += merged_q[i * M_root + j] * final_col[j];
      row_vis += merged_n[i * M_root + j];
    }
    final_res.q_values[i] = q_vs_nash;
    final_res.visits[i] = row_vis;
  }

  final_res.as_evals = pre_as_evals;
  for (int tid = 0; tid < n_threads; ++tid) {
    final_res.total_sims += thr_sims[tid];
    final_res.total_nodes += thr_nodes[tid];
    if (thr_max_d[tid] > final_res.max_depth_reached) final_res.max_depth_reached = thr_max_d[tid];
    final_res.as_evals += thr_as_evals[tid];
  }
  return final_res;
}

} // namespace thor
