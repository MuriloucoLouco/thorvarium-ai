#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../nn/alphastar_cpp.hpp"
#include "sm_mcts.hpp"

namespace thor {

// Bit flags for SuperHybridAlphaStar ratchet ablations
static constexpr int32_t SH_FLAG_AR_TURN2      = 1 << 0; // decode_plan_ar(temp=0) at Turn 2/3/4
static constexpr int32_t SH_FLAG_NASH_PRUNE    = 1 << 1; // CFR+ Nash-support row & active-column pruning in Stage 2B
static constexpr int32_t SH_FLAG_ENS_VALUE     = 1 << 2; // Dual-brain (v5+v3) ensemble value eval on Stage 2A/2B
static constexpr int32_t SH_FLAG_COORD_POLISH  = 1 << 3; // Stage-1 per-ship coordinate & weapon/target polish
static constexpr int32_t SH_FLAG_NASH_COUNTER  = 1 << 4; // Stage-1 exact CFR+ Nash opp counter-search
static constexpr int32_t SH_FLAG_FAST_H3       = 1 << 5; // Selective H=3 at >= 400ms on top active Nash pairs
static constexpr int32_t SH_FLAG_NNUE_4X4      = 1 << 6; // NNUE-screened 4x4 Turn-2 Mini-Nash + selective H=3
static constexpr int32_t SH_FLAG_WIDE_500      = 1 << 7; // Wider opp_pool (16) for 5.3x faster 500ms Stage-1 engine
static constexpr int32_t SH_FLAG_DEEP_H4       = 1 << 8; // Fast 4-turn continuous tactical physics+NNUE rollouts (Stage 2C)
static constexpr int32_t SH_FLAG_CONT_H2_NASH  = 1 << 9; // Continuous 4x4 Turn-2 Mini-Nash + H=4 continuation (0 discrete bins!)
static constexpr int32_t SH_FLAG_GM_POLISH     = 1 << 10; // Stage-1 per-ship aim (tx,ty) + target-switch coordinate polish (Etapa 1.3)

struct LabStats { double waves=0, do_adds=0, s1_ms=0, opp0=0, cells=0, c2a_nn=0, h2_done=0, h2_plan=0, total_ms=0, s1_evals=0, term_cells=0, s2a_ms=0, polish=0, R1=0; };
inline thread_local LabStats g_ls;
inline thread_local double g_vc = 0.0;
struct SuperHybridResult {
  std::vector<TeamPlan> plans;
  std::vector<double> matrix;
  int top_k = 0;
  int top_m = 0;
  int evals = 0;
  int as_evals = 0;
};

template <typename NetT, typename Net2T, typename EvalFn, typename ResolveFn, typename SanitizeFn, typename CombineFn, typename MutateFn, typename CrossoverFn>
inline SuperHybridResult run_super_hybrid_search(
    const State& base_st,
    int team,
    const std::vector<TeamPlan>& my_seeds,
    std::vector<TeamPlan> opp_pool,
    const NetT& as_net,
    const Net2T& as_net2,
    double ens_blend,
    double as_value_blend,
    double h2_weight,
    double budget_ms,
    int32_t seed,
    int pop_size,
    int top_k,
    int threads,
    int32_t flags,
    EvalFn&& eval_tac_fn,
    ResolveFn&& resolve_turn_fn,
    SanitizeFn&& sanitize_plan_fn,
    CombineFn&& combine_moves_fn,
    MutateFn&& mutate_plan_fn,
    CrossoverFn&& crossover_plan_fn) {
  SuperHybridResult out;
  const int enemy_team = (team == 1) ? 2 : 1;
  const int n_my_seeds = static_cast<int>(my_seeds.size());
  if (n_my_seeds == 0 || opp_pool.empty()) return out;

  if (g_lab.v[12] > 0.5 && (int)opp_pool.size() > (int)g_lab.v[12]) opp_pool.resize((size_t)g_lab.v[12]);
  const bool use_ar_t2 = (flags & SH_FLAG_AR_TURN2) != 0;
  const bool use_nash_prune = (flags & SH_FLAG_NASH_PRUNE) != 0;
  const bool use_ens_val = ((flags & SH_FLAG_ENS_VALUE) != 0) && as_net2.enabled && ens_blend > 0.0;
  const bool use_coord_polish = (flags & SH_FLAG_COORD_POLISH) != 0;
  const bool use_nash_counter = (flags & SH_FLAG_NASH_COUNTER) != 0;
  const bool use_fast_h3 = (flags & SH_FLAG_FAST_H3) != 0;
  const bool use_nnue_4x4 = (flags & SH_FLAG_NNUE_4X4) != 0;
  const bool use_wide_500 = (flags & SH_FLAG_WIDE_500) != 0;
  const bool use_deep_h4 = (flags & SH_FLAG_DEEP_H4) != 0;
  const bool use_cont_h2_nash = (flags & SH_FLAG_CONT_H2_NASH) != 0;
  const bool use_gm_polish = (flags & SH_FLAG_GM_POLISH) != 0;

  Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  g_vc = 0.0; g_ls = LabStats{};
  const double TV = g_lab.v[4];
  auto elapsed_ms = [&]() {
    if (g_lab.v[0] > 0.5) return g_vc;
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int my_alive_cnt = 0, opp_alive_cnt = 0;
  for (int i = 1; i <= 6; ++i) {
    if (!base_st.ships[i].alive) continue;
    if (base_st.ships[i].team == team) my_alive_cnt += 1;
    else opp_alive_cnt += 1;
  }
  const bool is_endgame_duel = (my_alive_cnt <= 2 && opp_alive_cnt <= 2);

  const int t2_samples = (g_lab.v[15] > 0.5 && h2_weight > 0.0) ? (int)g_lab.v[15] : (h2_weight > 0.0)
    ? ((budget_ms >= 7500.0) ? 4 : ((budget_ms >= 350.0) ? 3 : 1))
    : 0;
  const bool do_h3_cfg = (h2_weight > 0.0 && (
      budget_ms >= 3500.0 ||
      (is_endgame_duel && budget_ms >= 1200.0) ||
      (use_fast_h3 && budget_ms >= 400.0)));
  const bool do_h4_cfg = (do_h3_cfg && is_endgame_duel && budget_ms >= 4500.0);
  const double h3_weight = do_h3_cfg ? (do_h4_cfg ? 0.32 : 0.25) : 0.0;
  const int max_opp_pool = (budget_ms >= 15000.0) ? 26
    : (budget_ms >= 8000.0) ? 22
    : (budget_ms >= 4000.0) ? 18
    : (budget_ms >= 1100.0) ? 16
    : (budget_ms >= 350.0) ? (use_wide_500 ? 16 : 12) : 9;

  const int max_opp_eff = (g_lab.v[6] > 0) ? (int)g_lab.v[6] : max_opp_pool;
  const double net_cost_scale = (static_cast<double>(as_net.d_model) / 128.0) *
                                (static_cast<double>(as_net.d_model) / 128.0) *
                                (static_cast<double>(as_net.n_layers) / 3.0);
  const double est_fwd_ms = (g_lab.v[7] > 0 ? g_lab.v[7] : 0.78 * net_cost_scale) * (use_ens_val ? (1.0 + 0.35 * ens_blend) : 1.0);
  const double extra_h3_fwds = do_h4_cfg ? 8.0 : (do_h3_cfg ? 4.5 : 0.0);
  const double eff_k_h2 = (top_k >= 6) ? std::max(4.0, std::ceil(top_k * 0.55)) : static_cast<double>(top_k);
  const bool need_s2_h1_nn = (t2_samples > 0) || (as_value_blend > 1e-6);
  const double est_h1_ms = need_s2_h1_nn
    ? (top_k * std::max<int>(max_opp_eff, g_lab.v[8] > 0.5 ? (int)opp_pool.size() : 0) * 2.0 * est_fwd_ms) / threads
    : 0.0;
  const double est_h2_ms = (t2_samples > 0)
    ? (eff_k_h2 * std::max<int>(max_opp_eff, g_lab.v[8] > 0.5 ? (int)opp_pool.size() : 0) * (use_nnue_4x4 ? 3.5 : ((use_nash_prune ? 0.72 : 1.0) * (2.0 * t2_samples * t2_samples + extra_h3_fwds))) * est_fwd_ms) / threads
    : 0.0;
  const double est_stage2_ms = std::min(budget_ms * 0.58, est_h1_ms + est_h2_ms);
  const double stage1_deadline = (g_lab.v[10] > 0.0) ? budget_ms * g_lab.v[10] : std::max(10.0, budget_ms * 0.90 - est_stage2_ms);

  int evals = 0;
  auto sim_score_fast = [&](const TeamPlan& my_p, const TeamPlan& opp_p) {
    State sim = base_st;
    Move combined[7];
    if (team == 1) combine_moves_fn(my_p, opp_p, combined);
    else combine_moves_fn(opp_p, my_p, combined);
    resolve_turn_fn(sim, combined); g_vc += g_lab.v[1];
    return eval_tac_fn(sim);
  };

  struct ScoredPlan {
    TeamPlan plan;
    double fitness;
  };

  auto eval_my_fast = [&](const TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_fast(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return g_lab.v[5] * mn + (1.0-g_lab.v[5]) * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  g_ls.opp0 = (double)opp_pool.size();
  // Stage 1: Evolution + Double Oracle counter-search
  std::vector<TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : mutate_plan_fn(base_st, team, my_seeds[i % n_my_seeds], 50.0, 30.0, rng);
  }
  std::vector<ScoredPlan> pop(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_fast(init_plans[i])};
  }
  evals += pop_size * static_cast<int>(opp_pool.size());
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; elapsed_ms() < stage1_deadline; ++wave) {
    const int phase = wave % 10; g_ls.waves += 1;
    for (int gen = 0; gen < 3 && elapsed_ms() < stage1_deadline; ++gen) {
      const double sp = std::max(6.0, 48.0 * std::pow(0.84, phase * 2 + gen));
      const double sa = std::max(4.0, 28.0 * std::pow(0.84, phase * 2 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = mutate_plan_fn(base_st, team, crossover_plan_fn(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) child_fit[c] = eval_my_fast(children[c]);
      evals += n_children * static_cast<int>(opp_pool.size());
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    if (elapsed_ms() < stage1_deadline && static_cast<int>(opp_pool.size()) < max_opp_eff) {
      const int check_n = std::min<int>(8, pop.size());
      double pw[16] = {0.0};
      if (use_nash_counter && check_n >= 2) {
        const int om = static_cast<int>(opp_pool.size());
        std::vector<double> sub_q(check_n * std::min(om, 16), 0.0);
        const int mm = std::min(om, 16);
        for (int k = 0; k < check_n; ++k) {
          for (int j = 0; j < mm; ++j) {
            sub_q[k * mm + j] = sim_score_fast(pop[k].plan, opp_pool[j]);
          }
        }
        evals += check_n * mm;
        std::vector<double> r_strat, c_strat;
        solve_matrix_cfr_plus(sub_q.data(), check_n, mm, 60, r_strat, c_strat);
        for (int k = 0; k < check_n; ++k) pw[k] = r_strat[k];
      } else {
        double pw_sum = 0.0;
        const double f_max = pop[0].fitness;
        for (int k = 0; k < check_n; ++k) {
          pw[k] = std::exp(std::max(-6.0, (pop[k].fitness - f_max) / 220.0));
          pw_sum += pw[k];
        }
        for (int k = 0; k < check_n; ++k) pw[k] /= std::max(1e-9, pw_sum);
      }

      const int counter_cands = (budget_ms >= 4000.0) ? 24 : ((budget_ms >= 350.0) ? 16 : 10);
      std::vector<TeamPlan> cand_ops(counter_cands);
      for (int c = 0; c < counter_cands; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        cand_ops[c] = mutate_plan_fn(base_st, enemy_team, base_op, 44.0, 28.0, rng);
      }
      std::vector<double> cand_vals(counter_cands, 1e18);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < counter_cands; ++c) {
        double w_v = 0.0;
        for (int k = 0; k < check_n; ++k) w_v += pw[k] * sim_score_fast(pop[k].plan, cand_ops[c]);
        cand_vals[c] = w_v;
      }
      evals += counter_cands * check_n;
      int best_c = 0;
      for (int c = 1; c < counter_cands; ++c) if (cand_vals[c] < cand_vals[best_c]) best_c = c;
      opp_pool.push_back(cand_ops[best_c]); g_ls.do_adds += 1;
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int i = 0; i < static_cast<int>(pop.size()); ++i) pop[i].fitness = eval_my_fast(pop[i].plan);
      evals += static_cast<int>(pop.size()) * static_cast<int>(opp_pool.size());
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
  }

  g_ls.s1_ms = elapsed_ms(); g_ls.s1_evals = evals;
  // Optional Stage-1 local per-ship coordinate & weapon-swap polish on top 4 elites
  if (use_coord_polish && !pop.empty() && elapsed_ms() < budget_ms * 0.88) {
    const int base_id = (team == 1) ? 1 : 4;
    const int n_polish = std::min<int>(4, pop.size());
    static constexpr double dx_dirs[4] = {14.0, -14.0, 0.0, 0.0};
    static constexpr double dy_dirs[4] = {0.0, 0.0, 14.0, -14.0};
    for (int pi = 0; pi < n_polish && elapsed_ms() < budget_ms * 0.88; ++pi) {
      TeamPlan cur = pop[pi].plan;
      double cur_fit = pop[pi].fitness;
      for (int slot = 0; slot < 3; ++slot) {
        const Ship& sh = base_st.ships[base_id + slot];
        if (!sh.alive) continue;
        // Try small position nudges
        for (int d = 0; d < 4; ++d) {
          TeamPlan cand = cur;
          cand.m[slot].x += dx_dirs[d];
          cand.m[slot].y += dy_dirs[d];
          sanitize_plan_fn(base_st, team, cand);
          const double f = eval_my_fast(cand);
          evals += static_cast<int>(opp_pool.size());
          if (f > cur_fit + 1.0) { cur = cand; cur_fit = f; }
        }
        // Try weapon swap arma1 <-> arma2
        if (sh.arma1 != sh.arma2 && sh.arma2 > 0) {
          TeamPlan cand = cur;
          cand.m[slot].arma = (cand.m[slot].arma == sh.arma1) ? sh.arma2 : sh.arma1;
          sanitize_plan_fn(base_st, team, cand);
          const double f = eval_my_fast(cand);
          evals += static_cast<int>(opp_pool.size());
          if (f > cur_fit + 1.0) { cur = cand; cur_fit = f; }
        }
        // Etapa 1.3: Per-ship aim polish (tx,ty ±28px) + coordinated target switching (Finish Kill / anti-overkill)
        if (use_gm_polish && elapsed_ms() < budget_ms * 0.86) {
          static constexpr double aim_dx[4] = {28.0, -28.0, 0.0, 0.0};
          static constexpr double aim_dy[4] = {0.0, 0.0, 28.0, -28.0};
          for (int d = 0; d < 4; ++d) {
            TeamPlan cand = cur;
            cand.m[slot].tx += aim_dx[d];
            cand.m[slot].ty += aim_dy[d];
            sanitize_plan_fn(base_st, team, cand);
            const double f = eval_my_fast(cand);
            evals += static_cast<int>(opp_pool.size());
            if (f > cur_fit + 1.0) { cur = cand; cur_fit = f; }
          }
          const int opp_base = (team == 1) ? 4 : 1;
          for (int e = 0; e < 3; ++e) {
            const Ship& es = base_st.ships[opp_base + e];
            if (!es.alive) continue;
            const double ex = es.cloaked ? es.prev_x : es.x;
            const double ey = es.cloaked ? es.prev_y : es.y;
            TeamPlan cand = cur;
            cand.m[slot].tx = ex + es.prev_dx * 0.5;
            cand.m[slot].ty = ey + es.prev_dy * 0.5;
            sanitize_plan_fn(base_st, team, cand);
            const double f = eval_my_fast(cand);
            evals += static_cast<int>(opp_pool.size());
            if (f > cur_fit + 1.0) { cur = cand; cur_fit = f; }
          }
        }
      }
      pop[pi] = {cur, cur_fit};
    }
    std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
  }

  // Deduplicate top_k final plans (preserve neural argmax seed if diverse)
  std::vector<TeamPlan> final_plans;
  auto plan_dist = [](const TeamPlan& a, const TeamPlan& b) {
    double d = 0.0;
    for (int i = 0; i < 3; ++i) {
      d += std::hypot(a.m[i].x - b.m[i].x, a.m[i].y - b.m[i].y);
      if (a.m[i].arma != b.m[i].arma) d += 35.0;
    }
    return d;
  };
  for (const auto& sp : pop) {
    if (static_cast<int>(final_plans.size()) >= top_k) break;
    bool dup = false;
    for (const auto& ex : final_plans) {
      if (plan_dist(sp.plan, ex) < 16.0) { dup = true; break; }
    }
    if (!dup) final_plans.push_back(sp.plan);
  }
  if (static_cast<int>(final_plans.size()) < std::min<int>(top_k, pop.size())) {
    for (const auto& sp : pop) {
      if (static_cast<int>(final_plans.size()) >= top_k) break;
      final_plans.push_back(sp.plan);
    }
  }

  const int final_k = static_cast<int>(final_plans.size());
  const int final_m = static_cast<int>(opp_pool.size());
  std::vector<double> mat_buf(static_cast<size_t>(final_k * final_m), 0.0);

  auto solve_mini_nash = [](const double sub[4][4], int R, double rp_out[4] = nullptr, double cp_out[4] = nullptr) -> double {
    if (R == 1) {
      if (rp_out) rp_out[0] = 1.0;
      if (cp_out) cp_out[0] = 1.0;
      return sub[0][0];
    }
    double r_reg[4] = {0, 0, 0, 0}, c_reg[4] = {0, 0, 0, 0};
    double r_sum[4] = {0, 0, 0, 0}, c_sum[4] = {0, 0, 0, 0};
    const int iters = 50;
    for (int it = 1; it <= iters; ++it) {
      double rp[4], cp[4], rs = 0.0, cs = 0.0;
      for (int a = 0; a < R; ++a) { rp[a] = r_reg[a]; rs += rp[a]; }
      for (int b = 0; b < R; ++b) { cp[b] = c_reg[b]; cs += cp[b]; }
      for (int a = 0; a < R; ++a) rp[a] = (rs > 1e-9) ? (rp[a] / rs) : (1.0 / R);
      for (int b = 0; b < R; ++b) cp[b] = (cs > 1e-9) ? (cp[b] / cs) : (1.0 / R);
      const double wt = static_cast<double>(it);
      for (int a = 0; a < R; ++a) r_sum[a] += wt * rp[a];
      for (int b = 0; b < R; ++b) c_sum[b] += wt * cp[b];
      double ev = 0.0, row_u[4] = {0, 0, 0, 0}, col_u[4] = {0, 0, 0, 0};
      for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
          row_u[a] += sub[a][b] * cp[b];
          col_u[b] += sub[a][b] * rp[a];
          ev += rp[a] * sub[a][b] * cp[b];
        }
      }
      for (int a = 0; a < R; ++a) r_reg[a] = std::max(0.0, r_reg[a] + (row_u[a] - ev));
      for (int b = 0; b < R; ++b) c_reg[b] = std::max(0.0, c_reg[b] + (ev - col_u[b]));
    }
    double r_tot = 0.0, c_tot = 0.0;
    for (int a = 0; a < R; ++a) r_tot += r_sum[a];
    for (int b = 0; b < R; ++b) c_tot += c_sum[b];
    double val = 0.0;
    for (int a = 0; a < R; ++a) {
      const double ra = (r_tot > 1e-9) ? (r_sum[a] / r_tot) : (1.0 / R);
      if (rp_out) rp_out[a] = ra;
      for (int b = 0; b < R; ++b) {
        const double cb = (c_tot > 1e-9) ? (c_sum[b] / c_tot) : (1.0 / R);
        if (cp_out && a == 0) cp_out[b] = cb;
        val += ra * sub[a][b] * cb;
      }
    }
    return val;
  };

  using NetOut = typename NetT::Output;
  using Net2Out = typename Net2T::Output;
  auto decode_t2_greedy = [&](const State& s, int tm, const NetOut& net_out, Rng& lrng) -> TeamPlan {
    if (use_ar_t2 && as_net.use_coord) {
      return as_net.decode_plan_ar(s, tm, net_out, 0.0f, &lrng);
    }
    return NetT::decode_greedy(s, tm, net_out);
  };

  // Stage 2A: Exact Turn-1 Physics + Neural V(sim1)
  int as_evals = 0;
  const int total_cells = final_k * final_m;
  const bool do_h2_cfg = (h2_weight > 0.0 && t2_samples >= 1);
  const double v1_blend = do_h2_cfg ? (as_value_blend * (g_lab.v[14] > 0.0 ? g_lab.v[14] : 0.25)) : as_value_blend;
  const double hard_deadline = budget_ms * 0.96;

  std::vector<State> sim1_cache(total_cells);
  std::vector<NetOut> out1_my_cache(total_cells);
  std::vector<NetOut> out1_opp_cache(total_cells);
  std::vector<uint8_t> out1_valid(total_cells, 0);
  std::vector<double> score1_cache(total_cells, 0.0);
  std::vector<uint8_t> sim1_terminal(total_cells, 0);

  #pragma omp parallel for schedule(dynamic) reduction(+:as_evals,evals) if(threads > 1) num_threads(threads)
  for (int idx = 0; idx < total_cells; ++idx) {
    const int i = idx / final_m;
    const int j = idx % final_m;
    State sim1 = base_st;
    Move combined[7];
    if (team == 1) combine_moves_fn(final_plans[i], opp_pool[j], combined);
    else combine_moves_fn(opp_pool[j], final_plans[i], combined);
    resolve_turn_fn(sim1, combined); g_vc += g_lab.v[1];
    evals += 1;
    sim1_cache[idx] = sim1;

    if (sim1.outcome != 0) {
      sim1_terminal[idx] = 1; g_ls.term_cells += 1;
      const double tv = (sim1.outcome == 3) ? 0.0 : ((sim1.outcome == team) ? TV : -TV);
      score1_cache[idx] = tv;
      mat_buf[idx] = tv;
      continue;
    }

    const double v1_tac = eval_tac_fn(sim1);
    if (elapsed_ms() > hard_deadline) {
      score1_cache[idx] = v1_tac;
      mat_buf[idx] = v1_tac;
      continue;
    }

    const bool use_s2_nnue = g_stage2_nnue.enabled && g_stage2_blend > 0.0;
    const bool need_as_fwd = do_h2_cfg || (v1_blend > 1e-6 && (!use_s2_nnue || g_stage2_blend < 0.999));

    double v1_as = 0.0;
    if (need_as_fwd) {
      as_net.forward_state_pair(sim1, team, out1_my_cache[idx], enemy_team, out1_opp_cache[idx], do_h2_cfg); g_vc += g_lab.v[2];
      out1_valid[idx] = 1; g_ls.c2a_nn += 1;
      as_evals += 2;
      v1_as = 0.5 * (static_cast<double>(out1_my_cache[idx].value) - static_cast<double>(out1_opp_cache[idx].value)) * 1800.0;
      if (use_ens_val) {
        Net2Out e_my{}, e_opp{};
        as_net2.forward_state_pair(sim1, team, e_my, enemy_team, e_opp, false);
        as_evals += 2;
        const double v1_as2 = 0.5 * (static_cast<double>(e_my.value) - static_cast<double>(e_opp.value)) * 1800.0;
        v1_as = (1.0 - ens_blend) * v1_as + ens_blend * v1_as2;
      }
    }
    if (use_s2_nnue) {
      double v_s2 = 0.0;
      if (g_stage2_nnue.sizes[0] == 116) {
        float f_my[116], f_op[116];
        extract_features_116_cpp(sim1, team, f_my);
        extract_features_116_cpp(sim1, enemy_team, f_op);
        v_s2 = 0.5 * (static_cast<double>(g_stage2_nnue.forward(f_my)) -
                      static_cast<double>(g_stage2_nnue.forward(f_op))) * 1800.0;
      } else if (g_stage2_nnue.sizes[0] == 80) {
        float f_my[80], f_op[80];
        extract_features_v3(sim1, team, f_my);
        extract_features_v3(sim1, enemy_team, f_op);
        v_s2 = 0.5 * (static_cast<double>(g_stage2_nnue.forward(f_my)) -
                      static_cast<double>(g_stage2_nnue.forward(f_op))) * 1800.0;
      }
      v1_as = need_as_fwd ? ((1.0 - g_stage2_blend) * v1_as + g_stage2_blend * v_s2) : v_s2;
    }
    const double s1 = (1.0 - v1_blend) * v1_tac + v1_blend * v1_as;
    score1_cache[idx] = s1;
    mat_buf[idx] = s1;
  }

  g_ls.s2a_ms = elapsed_ms();
  // Stage 2C (Experiment E2 & E3 & Phase 4): Fast Continuous Multi-Turn Physics+NNUE Rollouts (H=4/5) or Continuous 4x4 Turn-2 Mini-Nash
  if ((use_deep_h4 || use_cont_h2_nash) && elapsed_ms() < budget_ms * 0.94) {
    auto make_cont_rollout_plan = [&](const State& st, int tm, int rep, Rng& lrng) {
      TeamPlan tp{};
      const int base_id = (tm == 1) ? 1 : 4;
      const int opp_base = (tm == 1) ? 4 : 1;

      if (g_fast_policy.enabled) {
        float feat[116];
        float act[24];
        extract_features_116_cpp(st, tm, feat);
        g_fast_policy.forward(feat, act);

        // Mild structured jitter for rep > 0 to sample diverse trajectories
        if (rep > 0) {
          const float j_scale = (rep == 1) ? 0.22f : 0.35f;
          for (int k = 0; k < 3; ++k) {
            act[k * 8 + 0] += static_cast<float>((lrng.next() - 0.5) * 2.0 * j_scale);
            act[k * 8 + 1] += static_cast<float>((lrng.next() - 0.5) * 2.0 * j_scale);
            act[k * 8 + 5] += static_cast<float>((lrng.next() - 0.5) * 2.0 * j_scale);
            act[k * 8 + 6] += static_cast<float>((lrng.next() - 0.5) * 2.0 * j_scale);
            if (rep >= 2) {
              act[k * 8 + 2] += static_cast<float>((lrng.next() - 0.5) * 0.9);
              act[k * 8 + 3] += static_cast<float>((lrng.next() - 0.5) * 0.9);
              act[k * 8 + 4] += static_cast<float>((lrng.next() - 0.5) * 0.9);
            }
          }
        }

        const double flip = (tm == 2) ? -1.0 : 1.0;
        int own_idx[3] = {base_id, base_id + 1, base_id + 2};
        int opp_idx[3] = {opp_base, opp_base + 1, opp_base + 2};
        auto key_hp = [&](int id) { return st.ships[id].alive ? st.ships[id].hp : -1.0; };
        auto sort3 = [&](int a[3]) {
          if (key_hp(a[0]) < key_hp(a[1])) std::swap(a[0], a[1]);
          if (key_hp(a[1]) < key_hp(a[2])) std::swap(a[1], a[2]);
          if (key_hp(a[0]) < key_hp(a[1])) std::swap(a[0], a[1]);
        };
        sort3(own_idx);
        sort3(opp_idx);

        for (int k = 0; k < 3; ++k) {
          const int sid = own_idx[k];
          const int slot = sid - base_id;
          const Ship& s = st.ships[sid];
          tp.m[slot].ship_id = sid;
          if (!s.alive) { tp.m[slot].present = false; continue; }
          tp.m[slot].present = true;
          if (s.disabled) {
            tp.m[slot] = {sid, s.x, s.y, s.rotation, W_NONE, s.x, s.y, true};
            continue;
          }
          const float* a = act + k * 8;
          double dx_n = FastRolloutPolicyCpp::fast_tanh_f(a[0]);
          double dy_n = FastRolloutPolicyCpp::fast_tanh_f(a[1]);
          const double nrm = std::sqrt(dx_n * dx_n + dy_n * dy_n);
          if (nrm > 1.0) { dx_n /= nrm; dy_n /= nrm; }
          tp.m[slot].x = std::clamp(std::rint(s.x + dx_n * s.speed * flip), ARENA_MIN_X, ARENA_MAX_X);
          tp.m[slot].y = std::clamp(std::rint(s.y + dy_n * s.speed * flip), ARENA_MIN_Y, ARENA_MAX_Y);

          int best_j = -1;
          float best_l = -1e9f;
          for (int j = 0; j < 3; ++j) {
            if (st.ships[opp_idx[j]].alive && a[2 + j] > best_l) { best_l = a[2 + j]; best_j = j; }
          }
          double tx = ARENA_MIN_X + ARENA_WIDTH * 0.5;
          double ty = ARENA_MIN_Y + ARENA_HEIGHT * 0.5;
          if (best_j >= 0) {
            const Ship& e = st.ships[opp_idx[best_j]];
            const double ex = e.cloaked ? e.prev_x : e.x;
            const double ey = e.cloaked ? e.prev_y : e.y;
            const double lx = FastRolloutPolicyCpp::fast_tanh_f(a[5]) * 220.0 * flip;
            const double ly = FastRolloutPolicyCpp::fast_tanh_f(a[6]) * 220.0 * flip;
            tx = std::clamp(std::rint(ex + lx), ARENA_MIN_X, ARENA_MAX_X);
            ty = std::clamp(std::rint(ey + ly), ARENA_MIN_Y, ARENA_MAX_Y);
          }
          tp.m[slot].tx = tx;
          tp.m[slot].ty = ty;
          int arma = (a[7] >= 0.0f) ? s.arma1 : s.arma2;
          if (arma == W_CLOAK && !s.can_cloak) arma = (a[7] >= 0.0f) ? s.arma2 : s.arma1;
          tp.m[slot].arma = arma;
        }
        sanitize_plan_fn(st, tm, tp);
        return tp;
      }

      const double strafe_dir = (rep == 0) ? 1.15 : ((rep == 1) ? -1.15 : 0.45);
      const double lead = (rep == 2) ? 0.35 : 0.18;
      for (int k = 0; k < 3; ++k) {
        const int sid = base_id + k;
        const Ship& s = st.ships[sid];
        tp.m[k].ship_id = sid;
        if (!s.alive) { tp.m[k].present = false; continue; }
        tp.m[k].present = true;
        if (s.disabled) {
          tp.m[k] = {sid, s.x, s.y, s.rotation, W_NONE, s.x, s.y, true};
          continue;
        }
        int tgt = -1; double best_sc = 1e18;
        for (int e = 0; e < 3; ++e) {
          const Ship& es = st.ships[opp_base + e];
          if (!es.alive) continue;
          const double dx_e = (es.cloaked ? es.prev_x : es.x) - s.x;
          const double dy_e = (es.cloaked ? es.prev_y : es.y) - s.y;
          const double sc = es.hp + std::sqrt(dx_e * dx_e + dy_e * dy_e) * 0.55;
          if (sc < best_sc) { best_sc = sc; tgt = opp_base + e; }
        }
        if (tgt < 0) {
          tp.m[k] = {sid, s.x, s.y, s.rotation, W_NONE, s.x, s.y, true};
          continue;
        }
        const Ship& es = st.ships[tgt];
        const double ex = es.cloaked ? es.prev_x : es.x;
        const double ey = es.cloaked ? es.prev_y : es.y;
        const double d = std::sqrt((ex - s.x) * (ex - s.x) + (ey - s.y) * (ey - s.y));
        const double ang = std::atan2(ey - s.y, ex - s.x);
        const bool has_emp = (s.arma1 == W_EMP || s.arma2 == W_EMP);
        const bool has_laser = (s.arma1 == W_LASER || s.arma2 == W_LASER);
        const bool has_torp = (s.arma1 == W_TORPEDO || s.arma2 == W_TORPEDO);
        const bool has_gran = (s.arma1 == W_GRENADE || s.arma2 == W_GRENADE);

        if (has_emp && !es.disabled && d <= s.speed + 55.0) {
          const double step = std::min(s.speed, std::max(0.0, d - 28.0));
          tp.m[k].x = s.x + std::cos(ang) * step;
          tp.m[k].y = s.y + std::sin(ang) * step;
          tp.m[k].tx = ex;
          tp.m[k].ty = ey;
          tp.m[k].arma = W_EMP;
        } else {
          const double sign_k = ((k % 2 == 0) ? 1.0 : -1.0);
          const double jitter = (lrng.next() - 0.5) * 0.25;
          const double strafe = ang + strafe_dir * sign_k + jitter;
          const double step = s.speed * 0.82;
          tp.m[k].x = s.x + std::cos(strafe) * step;
          tp.m[k].y = s.y + std::sin(strafe) * step;
          tp.m[k].tx = ex + (ex - es.prev_x) * lead;
          tp.m[k].ty = ey + (ey - es.prev_y) * lead;
          if (st.cenario == 1 && has_gran) tp.m[k].arma = W_GRENADE;
          else if (has_laser) tp.m[k].arma = W_LASER;
          else if (has_torp && d < 390.0 && st.cenario != 1) tp.m[k].arma = W_TORPEDO;
          else if (has_gran) tp.m[k].arma = W_GRENADE;
          else if (has_torp && d < 390.0) tp.m[k].arma = W_TORPEDO;
          else tp.m[k].arma = s.arma1;
        }
      }
      sanitize_plan_fn(st, tm, tp);
      return tp;
    };

    if (use_cont_h2_nash) {
      #pragma omp parallel for schedule(dynamic) reduction(+:evals) if(threads > 1) num_threads(threads)
      for (int idx = 0; idx < total_cells; ++idx) {
        if (sim1_terminal[idx] || elapsed_ms() > budget_ms * 0.96) continue;
        Rng lrng(static_cast<uint32_t>(seed * 257 + idx * 41 + 19));
        const State& sim1 = sim1_cache[idx];
        constexpr int R = 4;
        TeamPlan my_t2[R], opp_t2[R];
        my_t2[0]  = make_cont_rollout_plan(sim1, team, 0, lrng);
        my_t2[1]  = make_cont_rollout_plan(sim1, team, 1, lrng);
        my_t2[2]  = make_cont_rollout_plan(sim1, team, 2, lrng);
        my_t2[3]  = mutate_plan_fn(sim1, team, my_t2[0], 45.0, 28.0, lrng);
        opp_t2[0] = make_cont_rollout_plan(sim1, enemy_team, 0, lrng);
        opp_t2[1] = make_cont_rollout_plan(sim1, enemy_team, 1, lrng);
        opp_t2[2] = make_cont_rollout_plan(sim1, enemy_team, 2, lrng);
        opp_t2[3] = mutate_plan_fn(sim1, enemy_team, opp_t2[0], 45.0, 28.0, lrng);

        double sub[4][4];
        State sim2_arr[4][4];
        uint8_t nonterm[4][4] = {};
        Move combined[7];
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            State sim2 = sim1;
            if (team == 1) combine_moves_fn(my_t2[a], opp_t2[b], combined);
            else combine_moves_fn(opp_t2[b], my_t2[a], combined);
            resolve_turn_fn(sim2, combined); g_vc += g_lab.v[1];
            evals += 1;
            if (sim2.outcome != 0) {
              sub[a][b] = (sim2.outcome == 3) ? 0.0 : ((sim2.outcome == team) ? TV : -TV);
            } else {
              sub[a][b] = eval_tac_fn(sim2);
              sim2_arr[a][b] = sim2;
              nonterm[a][b] = 1;
            }
          }
        }
        double rp[4] = {}, cp[4] = {};
        const double v_h2 = solve_mini_nash(sub, R, rp, cp);
        // Continue 2 more continuous turns (H=4) from the most probable Nash Turn-2 cell
        int best_a = 0, best_b = 0; double best_p = -1.0;
        for (int a = 0; a < R; ++a) for (int b = 0; b < R; ++b) {
          if (nonterm[a][b] && rp[a] * cp[b] > best_p) { best_p = rp[a] * cp[b]; best_a = a; best_b = b; }
        }
        double v_deep = v_h2;
        if (best_p > 0.0) {
          State sim = sim2_arr[best_a][best_b];
          double disc = 0.96;
          bool term = false;
          for (int t = 0; t < 2; ++t) {
            TeamPlan pm = make_cont_rollout_plan(sim, team, t, lrng);
            TeamPlan po = make_cont_rollout_plan(sim, enemy_team, (t + 1) % 3, lrng);
            if (team == 1) combine_moves_fn(pm, po, combined);
            else combine_moves_fn(po, pm, combined);
            resolve_turn_fn(sim, combined); g_vc += g_lab.v[1];
            evals += 1;
            if (sim.outcome != 0) {
              v_deep = 0.65 * v_h2 + 0.35 * disc * ((sim.outcome == 3) ? 0.0 : ((sim.outcome == team) ? TV : -TV));
              term = true;
              break;
            }
            disc *= 0.96;
          }
          if (!term) v_deep = 0.65 * v_h2 + 0.35 * disc * eval_tac_fn(sim);
        }
        mat_buf[idx] = 0.78 * score1_cache[idx] + 0.22 * v_deep;
      }
    } else {
    #pragma omp parallel for schedule(dynamic) reduction(+:evals) if(threads > 1) num_threads(threads)
    for (int idx = 0; idx < total_cells; ++idx) {
      if (sim1_terminal[idx] || elapsed_ms() > budget_ms * 0.96) continue;
      Rng lrng(static_cast<uint32_t>(seed * 197 + idx * 31 + 13));
      double sum_h4 = 0.0;
      constexpr int REPS = 3;
      const int extra_turns = g_fast_policy.enabled ? 4 : 3; // H=5 with trained FastRolloutPolicy, H=4 heuristic
      const double disc_step = g_fast_policy.enabled ? 0.99 : 0.96;
      for (int rep = 0; rep < REPS; ++rep) {
        State sim = sim1_cache[idx];
        double disc = disc_step;
        double val = 0.0;
        bool term = false;
        Move combined[7];
        for (int t = 0; t < extra_turns; ++t) {
          TeamPlan p_my = make_cont_rollout_plan(sim, team, rep, lrng);
          TeamPlan p_op = make_cont_rollout_plan(sim, enemy_team, (rep + 1) % REPS, lrng);
          if (team == 1) combine_moves_fn(p_my, p_op, combined);
          else combine_moves_fn(p_op, p_my, combined);
          resolve_turn_fn(sim, combined); g_vc += g_lab.v[1];
          evals += 1;
          if (sim.outcome != 0) {
            const double tv = (sim.outcome == 3) ? 0.0 : ((sim.outcome == team) ? TV : -TV);
            val = disc * tv;
            term = true;
            break;
          }
          disc *= disc_step;
        }
        if (!term) val = disc * eval_tac_fn(sim);
        sum_h4 += val;
      }
      const double mean_h4 = sum_h4 / REPS;
      mat_buf[idx] = 0.78 * score1_cache[idx] + 0.22 * mean_h4;
    }
    }
  }

  // Stage 2B: Nash-Support Row & Active-Column Pruning + Selective H=2/H=3/H=4
  const double G2 = (g_lab.v[11] > 0.0) ? g_lab.v[11] : 0.90;
  if (do_h2_cfg && elapsed_ms() < budget_ms * G2) {
    std::vector<int> row_order(final_k);
    std::vector<double> row_rank(final_k, 0.0);
    std::vector<double> col_prob(final_m, 1.0 / std::max(1, final_m));
    std::vector<double> row_prob(final_k, 1.0 / std::max(1, final_k));

    if (use_nash_prune && final_k >= 2 && final_m >= 2) {
      solve_matrix_cfr_plus(score1_cache.data(), final_k, final_m, 80, row_prob, col_prob);
      for (int i = 0; i < final_k; ++i) {
        row_order[i] = i;
        double ev_vs_nash = 0.0;
        for (int j = 0; j < final_m; ++j) ev_vs_nash += score1_cache[i * final_m + j] * col_prob[j];
        row_rank[i] = ((row_prob[i] > 0.02) ? 5000.0 : 0.0) + ev_vs_nash;
      }
    } else {
      for (int i = 0; i < final_k; ++i) {
        row_order[i] = i;
        double mn = 1e18, sm = 0.0;
        for (int j = 0; j < final_m; ++j) {
          const double v = score1_cache[i * final_m + j];
          if (v < mn) mn = v;
          sm += v;
        }
        row_rank[i] = 0.65 * mn + 0.35 * (sm / std::max(1, final_m));
      }
    }
    std::sort(row_order.begin(), row_order.end(), [&](int a, int b) { return row_rank[a] > row_rank[b]; });
    const int survive_k = (final_k >= 6)
      ? ((t2_samples >= 3 && budget_ms < 1000.0) ? 5 : std::max(4, static_cast<int>(std::ceil(final_k * 0.55))))
      : final_k;

    // Full column coverage (active_cols = final_m) so no opponent EMP counter is ever blind-spotted
    std::vector<int> col_order(final_m);
    for (int j = 0; j < final_m; ++j) col_order[j] = j;
    const int active_cols = final_m;

    std::vector<int> deep_cells;
    deep_cells.reserve(survive_k * active_cols);
    for (int ri = 0; ri < survive_k; ++ri) {
      const int row_i = row_order[ri];
      for (int cj = 0; cj < active_cols; ++cj) {
        const int col_j = col_order[cj];
        const int idx = row_i * final_m + col_j;
        if (!sim1_terminal[idx] && out1_valid[idx]) deep_cells.push_back(idx);
      }
    }

    std::vector<uint8_t> cell_h2_done(total_cells, 0);
    const int n_deep = static_cast<int>(deep_cells.size()); g_ls.h2_plan = n_deep;
    #pragma omp parallel for schedule(dynamic) reduction(+:as_evals,evals) if(threads > 1) num_threads(threads)
    for (int di = 0; di < n_deep; ++di) {
      const int idx = deep_cells[di];
      const double now_ms = elapsed_ms();
      if (now_ms >= budget_ms * std::max(0.94, G2)) continue;

      const State& sim1 = sim1_cache[idx];
      const double score1 = score1_cache[idx];
      const NetOut& out1_my = out1_my_cache[idx];
      const NetOut& out1_opp = out1_opp_cache[idx];

      // Step A: NNUE-Screened 4x4 Turn-2 Mini-Nash + Selective Transformer & H=3 Refinement
      if (use_nnue_4x4 && budget_ms >= 350.0 && now_ms < budget_ms * 0.87) {
        constexpr int R = 4;
        Rng local_rng(static_cast<uint32_t>(seed * 131 + idx * 17 + 7));
        TeamPlan my_t2[R], opp_t2[R];
        my_t2[0] = decode_t2_greedy(sim1, team, out1_my, local_rng);
        opp_t2[0] = decode_t2_greedy(sim1, enemy_team, out1_opp, local_rng);
        static constexpr float temps[R] = {0.0f, 0.50f, 0.80f, 1.05f};
        for (int r = 1; r < R; ++r) {
          my_t2[r] = as_net.decode_plan_ar(sim1, team, out1_my, temps[r], &local_rng);
          opp_t2[r] = as_net.decode_plan_ar(sim1, enemy_team, out1_opp, temps[r], &local_rng);
        }

        Move combined[7];
        double sub_mat[4][4];
        double tac_mat[4][4];
        State sim2_arr[4][4];
        uint8_t sim2_nonterm[4][4] = {};

        // 1) Simulate all 16 Turn-2 outcomes & score cheaply with NNUE (~0.08ms total)
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            State sim2 = sim1;
            if (team == 1) combine_moves_fn(my_t2[a], opp_t2[b], combined);
            else combine_moves_fn(opp_t2[b], my_t2[a], combined);
            resolve_turn_fn(sim2, combined); g_vc += g_lab.v[1];
            evals += 1;
            if (sim2.outcome != 0) {
              const double tv = (sim2.outcome == 3) ? 0.0 : ((sim2.outcome == team) ? TV : -TV);
              sub_mat[a][b] = tv;
              tac_mat[a][b] = tv;
            } else {
              const double v2_tac = eval_tac_fn(sim2);
              sub_mat[a][b] = v2_tac;
              tac_mat[a][b] = v2_tac;
              sim2_arr[a][b] = sim2;
              sim2_nonterm[a][b] = 1;
            }
          }
        }

        // 2) Solve 4x4 NNUE Mini-Nash to identify top active cells
        double rp2[4] = {0, 0, 0, 0}, cp2[4] = {0, 0, 0, 0};
        solve_mini_nash(sub_mat, R, rp2, cp2);

        struct CellCand { int a, b; double prob; };
        CellCand cands[16];
        int n_cands = 0;
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            if (sim2_nonterm[a][b]) {
              cands[n_cands++] = {a, b, rp2[a] * cp2[b]};
            }
          }
        }
        std::sort(cands, cands + n_cands, [](const CellCand& x, const CellCand& y) { return x.prob > y.prob; });

        // 3) Run Transformer forward ONLY on top <= 3 non-terminal cells + exact delta calibration
        const int n_refine = std::min(3, n_cands);
        uint8_t refined[4][4] = {};
        NetOut out2_my_arr[4][4];
        NetOut out2_opp_arr[4][4];
        double ref_delta_sum = 0.0;
        int ref_cnt = 0;
        for (int ci = 0; ci < n_refine; ++ci) {
          const int a = cands[ci].a;
          const int b = cands[ci].b;
          as_net.forward_state_pair(sim2_arr[a][b], team, out2_my_arr[a][b], enemy_team, out2_opp_arr[a][b], ci < 2); g_vc += g_lab.v[2];
          as_evals += 2;
          const double v2_as = 0.5 * (static_cast<double>(out2_my_arr[a][b].value) -
                                      static_cast<double>(out2_opp_arr[a][b].value)) * 1800.0;
          const double v2_blend = (1.0 - as_value_blend) * tac_mat[a][b] + as_value_blend * v2_as;
          sub_mat[a][b] = v2_blend;
          ref_delta_sum += (v2_blend - tac_mat[a][b]);
          ref_cnt += 1;
          refined[a][b] = 1;
        }
        if (ref_cnt > 0) {
          const double mean_ref_d = ref_delta_sum / ref_cnt;
          for (int a = 0; a < R; ++a) {
            for (int b = 0; b < R; ++b) {
              if (sim2_nonterm[a][b] && !refined[a][b]) sub_mat[a][b] += mean_ref_d;
            }
          }
        }

        // 4) Selective H=3 lookahead on top 1-2 active Nash cells
        if (now_ms < budget_ms * 0.84 && n_refine > 0) {
          const int n_h3 = std::min(2, n_refine);
          double h3_delta_sum = 0.0;
          int h3_cnt = 0;
          uint8_t h3_done[4][4] = {};
          const double local_h3_w = 0.28;
          for (int ci = 0; ci < n_h3; ++ci) {
            if (ci >= 1 && cands[ci].prob < 0.22) break;
            const int a = cands[ci].a;
            const int b = cands[ci].b;
            const State& sim2 = sim2_arr[a][b];
            const TeamPlan my_t3 = decode_t2_greedy(sim2, team, out2_my_arr[a][b], local_rng);
            const TeamPlan opp_t3 = decode_t2_greedy(sim2, enemy_team, out2_opp_arr[a][b], local_rng);
            State sim3 = sim2;
            if (team == 1) combine_moves_fn(my_t3, opp_t3, combined);
            else combine_moves_fn(opp_t3, my_t3, combined);
            resolve_turn_fn(sim3, combined); g_vc += g_lab.v[1];
            evals += 1;
            double s3 = 0.0;
            if (sim3.outcome != 0) {
              s3 = (sim3.outcome == 3) ? 0.0 : ((sim3.outcome == team) ? TV : -TV);
            } else {
              NetOut out3_my{}, out3_opp{};
              as_net.forward_state_pair(sim3, team, out3_my, enemy_team, out3_opp, false); g_vc += g_lab.v[2];
              as_evals += 2;
              const double v3_as = 0.5 * (static_cast<double>(out3_my.value) - static_cast<double>(out3_opp.value)) * 1800.0;
              const double v3_tac = eval_tac_fn(sim3);
              s3 = (1.0 - as_value_blend) * v3_tac + as_value_blend * v3_as;
            }
            const double prev_s2 = sub_mat[a][b];
            sub_mat[a][b] = (1.0 - local_h3_w) * prev_s2 + local_h3_w * s3;
            h3_delta_sum += (sub_mat[a][b] - prev_s2);
            h3_cnt += 1;
            h3_done[a][b] = 1;
          }
          if (h3_cnt > 0) {
            const double mean_h3_d = h3_delta_sum / h3_cnt;
            for (int a = 0; a < R; ++a) {
              for (int b = 0; b < R; ++b) {
                if (sim2_nonterm[a][b] && !h3_done[a][b]) sub_mat[a][b] += mean_h3_d;
              }
            }
          }
        }

        const double score2 = solve_mini_nash(sub_mat, R);
        mat_buf[idx] = (1.0 - h2_weight) * score1 + h2_weight * score2;
        cell_h2_done[idx] = 1; g_ls.h2_done += 1;
        continue;
      }

      const int R = (now_ms < budget_ms * 0.85) ? t2_samples : 1;
      const bool do_h3 = do_h3_cfg && (now_ms < budget_ms * 0.83);
      const bool do_h4 = do_h4_cfg && do_h3 && (now_ms < budget_ms * 0.78);
      Rng local_rng(static_cast<uint32_t>(seed * 131 + idx * 17 + 7));
      TeamPlan my_t2[4], opp_t2[4];
      my_t2[0] = decode_t2_greedy(sim1, team, out1_my, local_rng);
      opp_t2[0] = decode_t2_greedy(sim1, enemy_team, out1_opp, local_rng);
      for (int r = 1; r < R; ++r) {
        const float temp = (r == 1) ? 0.55f : ((r == 2) ? 0.85f : 1.05f);
        my_t2[r] = as_net.decode_plan_ar(sim1, team, out1_my, temp, &local_rng);
        opp_t2[r] = as_net.decode_plan_ar(sim1, enemy_team, out1_opp, temp, &local_rng);
      }

      Move combined[7];
      double sub_mat[4][4];
      State sim2_arr[4][4];
      NetOut out2_my_arr[4][4];
      NetOut out2_opp_arr[4][4];
      uint8_t sim2_nonterm[4][4] = {};

      for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
          State sim2 = sim1;
          if (team == 1) combine_moves_fn(my_t2[a], opp_t2[b], combined);
          else combine_moves_fn(opp_t2[b], my_t2[a], combined);
          resolve_turn_fn(sim2, combined); g_vc += g_lab.v[1];
          evals += 1;

          if (sim2.outcome != 0) {
            sub_mat[a][b] = (sim2.outcome == 3) ? 0.0 : ((sim2.outcome == team) ? TV : -TV);
          } else {
            NetOut out2_my{}, out2_opp{};
            as_net.forward_state_pair(sim2, team, out2_my, enemy_team, out2_opp, do_h3); g_vc += g_lab.v[2];
            as_evals += 2;
            double v2_as = 0.5 * (static_cast<double>(out2_my.value) - static_cast<double>(out2_opp.value)) * 1800.0;
            if (use_ens_val && (a == 0 && b == 0)) {
              Net2Out e2_my{}, e2_opp{};
              as_net2.forward_state_pair(sim2, team, e2_my, enemy_team, e2_opp, false);
              as_evals += 2;
              const double v2_as2 = 0.5 * (static_cast<double>(e2_my.value) - static_cast<double>(e2_opp.value)) * 1800.0;
              v2_as = (1.0 - ens_blend) * v2_as + ens_blend * v2_as2;
            }
            const double v2_tac = eval_tac_fn(sim2);
            sub_mat[a][b] = (1.0 - as_value_blend) * v2_tac + as_value_blend * v2_as;
            if (do_h3) {
              sim2_arr[a][b] = sim2;
              out2_my_arr[a][b] = out2_my;
              out2_opp_arr[a][b] = out2_opp;
              sim2_nonterm[a][b] = 1;
            }
          }
        }
      }

      double score2 = 0.0;
      if (do_h3) {
        double rp2[4] = {0, 0, 0, 0}, cp2[4] = {0, 0, 0, 0};
        solve_mini_nash(sub_mat, R, rp2, cp2);
        int best_a = 0, best_b = 0;
        double best_prob = -1.0;
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            const double p_ab = rp2[a] * cp2[b];
            if (p_ab > best_prob) { best_prob = p_ab; best_a = a; best_b = b; }
          }
        }
        uint8_t h3_exp[4][4] = {};
        double h3_delta_sum = 0.0;
        int h3_cnt = 0;
        for (int a = 0; a < R; ++a) {
          for (int b = 0; b < R; ++b) {
            if (!sim2_nonterm[a][b]) continue;
            const double p_ab = rp2[a] * cp2[b];
            const double min_p = (budget_ms < 1000.0) ? 0.30 : 0.12;
            if (p_ab < min_p && !(a == best_a && b == best_b)) continue;
            const State& sim2 = sim2_arr[a][b];
            const TeamPlan my_t3 = decode_t2_greedy(sim2, team, out2_my_arr[a][b], local_rng);
            const TeamPlan opp_t3 = decode_t2_greedy(sim2, enemy_team, out2_opp_arr[a][b], local_rng);
            State sim3 = sim2;
            if (team == 1) combine_moves_fn(my_t3, opp_t3, combined);
            else combine_moves_fn(opp_t3, my_t3, combined);
            resolve_turn_fn(sim3, combined); g_vc += g_lab.v[1];
            evals += 1;

            double s3 = 0.0;
            if (sim3.outcome != 0) {
              s3 = (sim3.outcome == 3) ? 0.0 : ((sim3.outcome == team) ? TV : -TV);
            } else {
              NetOut out3_my{}, out3_opp{};
              as_net.forward_state_pair(sim3, team, out3_my, enemy_team, out3_opp, do_h4); g_vc += g_lab.v[2];
              as_evals += 2;
              const double v3_as = 0.5 * (static_cast<double>(out3_my.value) - static_cast<double>(out3_opp.value)) * 1800.0;
              const double v3_tac = eval_tac_fn(sim3);
              s3 = (1.0 - as_value_blend) * v3_tac + as_value_blend * v3_as;

              if (do_h4) {
                const TeamPlan my_t4 = decode_t2_greedy(sim3, team, out3_my, local_rng);
                const TeamPlan opp_t4 = decode_t2_greedy(sim3, enemy_team, out3_opp, local_rng);
                State sim4 = sim3;
                if (team == 1) combine_moves_fn(my_t4, opp_t4, combined);
                else combine_moves_fn(opp_t4, my_t4, combined);
                resolve_turn_fn(sim4, combined); g_vc += g_lab.v[1];
                evals += 1;
                double s4 = 0.0;
                if (sim4.outcome != 0) {
                  s4 = (sim4.outcome == 3) ? 0.0 : ((sim4.outcome == team) ? TV : -TV);
                } else {
                  NetOut out4_my{}, out4_opp{};
                  as_net.forward_state_pair(sim4, team, out4_my, enemy_team, out4_opp, false); g_vc += g_lab.v[2];
                  as_evals += 2;
                  const double v4_as = 0.5 * (static_cast<double>(out4_my.value) - static_cast<double>(out4_opp.value)) * 1800.0;
                  const double v4_tac = eval_tac_fn(sim4);
                  s4 = (1.0 - as_value_blend) * v4_tac + as_value_blend * v4_as;
                }
                s3 = 0.65 * s3 + 0.35 * s4;
              }
            }
            const double prev_s2 = sub_mat[a][b];
            sub_mat[a][b] = (1.0 - h3_weight) * prev_s2 + h3_weight * s3;
            h3_delta_sum += (sub_mat[a][b] - prev_s2);
            h3_cnt += 1;
            h3_exp[a][b] = 1;
          }
        }
        if (h3_cnt > 0) {
          const double mean_h3_d = h3_delta_sum / h3_cnt;
          for (int a = 0; a < R; ++a) {
            for (int b = 0; b < R; ++b) {
              if (sim2_nonterm[a][b] && !h3_exp[a][b]) sub_mat[a][b] += mean_h3_d;
            }
          }
        }
        score2 = solve_mini_nash(sub_mat, R);
      } else {
        score2 = solve_mini_nash(sub_mat, R);
      }
      mat_buf[idx] = (1.0 - h2_weight) * score1 + h2_weight * score2;
      cell_h2_done[idx] = 1; g_ls.h2_done += 1;
    }

    // Calibração de escala H=1 -> H=2 nas células/linhas podadas (mantém TODAS as linhas no Nash!)
    if (t2_samples >= 2) {
      double global_d_sum = 0.0;
      int global_d_cnt = 0;
      std::vector<double> col_d_sum(final_m, 0.0);
      std::vector<int> col_d_cnt(final_m, 0);
      for (int idx = 0; idx < total_cells; ++idx) {
        if (!cell_h2_done[idx]) continue;
        const int j = idx % final_m;
        const double d = mat_buf[idx] - score1_cache[idx];
        col_d_sum[j] += d;
        col_d_cnt[j] += 1;
        global_d_sum += d;
        global_d_cnt += 1;
      }
      if (global_d_cnt > 0) {
        const double global_mean = global_d_sum / global_d_cnt;
        for (int idx = 0; idx < total_cells; ++idx) {
          if (cell_h2_done[idx] || sim1_terminal[idx]) continue;
          const int j = idx % final_m;
          const double cd = (col_d_cnt[j] > 0) ? (col_d_sum[j] / col_d_cnt[j]) : global_mean;
          mat_buf[idx] = score1_cache[idx] + cd - 12.0;
        }
      }
    }
  }

  g_ls.total_ms = elapsed_ms(); g_ls.cells = total_cells;
  out.plans = std::move(final_plans);
  out.matrix = std::move(mat_buf);
  out.top_k = final_k;
  out.top_m = final_m;
  out.evals = evals;
  out.as_evals = as_evals;
  return out;
}

} // namespace thor
