#include <node_api.h>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "core/types.hpp"
#include "core/physics.hpp"
#include "core/features.hpp"
#include "core/serialization.hpp"
#include "nn/alphastar_cpp.hpp"
#include "nn/v6_net_cpp.hpp"
#include "nn/thornet_cpp.hpp"
#include "search/sm_mcts.hpp"
#include "search/super_hybrid.hpp"

// ---------------- N-API Bindings ----------------

static bool get_f64_ptr(napi_env env, napi_value val, double** ptr, size_t* len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t offset;
  void* data = nullptr;
  if (napi_get_typedarray_info(env, val, &type, len, &data, &ab, &offset) != napi_ok) return false;
  if (type != napi_float64_array) return false;
  *ptr = static_cast<double*>(data);
  return true;
}

static bool get_f32_ptr(napi_env env, napi_value val, float** ptr, size_t* len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t offset;
  void* data = nullptr;
  if (napi_get_typedarray_info(env, val, &type, len, &data, &ab, &offset) != napi_ok) return false;
  if (type != napi_float32_array) return false;
  *ptr = static_cast<float*>(data);
  return true;
}

static bool get_i32_ptr(napi_env env, napi_value val, int32_t** ptr, size_t* len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t offset;
  void* data = nullptr;
  if (napi_get_typedarray_info(env, val, &type, len, &data, &ab, &offset) != napi_ok) return false;
  if (type != napi_int32_array) return false;
  *ptr = static_cast<int32_t*>(data);
  return true;
}

// simulateTurn(stateF64, moves1F64, moves2F64) -> mutates stateF64 in place
static napi_value napi_simulate_turn(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *m1_ptr, *m2_ptr;
  size_t st_len, m1_len, m2_len;
  if (argc < 3 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &m1_ptr, &m1_len) ||
      !get_f64_ptr(env, args[2], &m2_ptr, &m2_len) ||
      st_len < thor::STATE_DOUBLES) {
    napi_throw_type_error(env, nullptr, "Invalid typed array arguments to simulateTurn");
    return nullptr;
  }

  thor::State st = thor::unpack_state(st_ptr);
  thor::TeamPlan t1 = thor::unpack_team_plan(m1_ptr, 1);
  thor::TeamPlan t2 = thor::unpack_team_plan(m2_ptr, 2);
  thor::Move combined[7];
  thor::combine_moves(t1, t2, combined);
  thor::resolve_turn(st, combined);
  thor::pack_state(st, st_ptr);
  return args[0];
}

// runDoubleOracle(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend, team, budgetMs, seed, popSize, topK, [threads])
// Returns { plans: Float64Array(topK*21), matrix: Float64Array(topK*topM), topK, topM, evals }
static napi_value napi_run_double_oracle(napi_env env, napi_callback_info info) {
  size_t argc = 13;
  napi_value args[13];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;

  if (argc < 12 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runDoubleOracle");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  int32_t team = 1, seed = 1, pop_size = 16, top_k = 6, threads = 1;
  double budget_ms = 50.0;
  napi_get_value_int32(env, args[7], &team);
  napi_get_value_double(env, args[8], &budget_ms);
  napi_get_value_int32(env, args[9], &seed);
  napi_get_value_int32(env, args[10], &pop_size);
  napi_get_value_int32(env, args[11], &top_k);
  if (argc >= 13) napi_get_value_int32(env, args[12], &threads);
  threads = std::max(1, std::min(16, threads));

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / (3 * thor::MOVE_DOUBLES));
  const int n_opp_seeds = static_cast<int>(opp_len / (3 * thor::MOVE_DOUBLES));

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  const double deadline_ms = std::max(8.0, budget_ms * 0.85);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int evals = 0;
  auto sim_score_pure = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    thor::State sim = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim, combined);
    return thor::evaluate_state_cpp(sim, team, w, nn);
  };
  auto sim_score = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    evals += 1;
    return sim_score_pure(my_p, opp_p);
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  // Phase 1: Evolve our population against initial opponent pool
  std::vector<ScoredPlan> pop;
  pop.reserve(pop_size);
  auto eval_my_pure = [&](const thor::TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_pure(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.65 * mn + 0.35 * (sm / std::max<size_t>(1, opp_pool.size()));
  };
  auto eval_my = [&](const thor::TeamPlan& p) {
    evals += static_cast<int>(opp_pool.size());
    return eval_my_pure(p);
  };

  std::vector<thor::TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 52.0, 32.0, rng);
  }
  pop.resize(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_pure(init_plans[i])};
  }
  evals += pop_size * static_cast<int>(opp_pool.size());
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  // Alternating Double Oracle waves: evolve our plans, then evolve best counter-response for opponent!
  const int max_waves = (threads > 1) ? 4 : 3;
  for (int wave = 0; wave < max_waves && elapsed_ms() < deadline_ms * 0.78; ++wave) {
    for (int gen = 0; gen < 3 && elapsed_ms() < deadline_ms * 0.75; ++gen) {
      const double sp = std::max(10.0, 48.0 * std::pow(0.78, wave * 3 + gen));
      const double sa = std::max(6.0, 30.0 * std::pow(0.78, wave * 3 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<thor::TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) {
        child_fit[c] = eval_my_pure(children[c]);
      }
      evals += n_children * static_cast<int>(opp_pool.size());
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    // 2b: Double Oracle opponent counter-search (find continuous counter-plan that minimizes our top-3 plans!)
    if (wave < 2 && elapsed_ms() < deadline_ms * 0.78 && opp_pool.size() < 7) {
      const int check_n = std::min<int>(3, pop.size());
      thor::TeamPlan best_counter = opp_pool[0];
      double best_counter_val = 1e18;
      for (int c = 0; c < 8 && elapsed_ms() < deadline_ms * 0.80; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        auto cand_op = thor::mutate_plan(base_st, enemy_team, base_op, 42.0, 26.0, rng);
        double avg_v = 0.0;
        for (int k = 0; k < check_n; ++k) avg_v += sim_score(pop[k].plan, cand_op);
        avg_v /= check_n;
        if (avg_v < best_counter_val) {
          best_counter_val = avg_v;
          best_counter = cand_op;
        }
      }
      opp_pool.push_back(best_counter);
      // Re-score top elites against expanded opponent pool
      for (auto& item : pop) item.fitness = eval_my(item.plan);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
  }

  // Build final exact payoff matrix of topK x topM
  const int final_k = std::min<int>(top_k, pop.size());
  const int final_m = static_cast<int>(opp_pool.size());

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, final_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, final_k * final_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * final_m, mat_ab, 0, &mat_ta);
  double* mat_out = static_cast<double*>(mat_data);

  for (int i = 0; i < final_k; ++i) {
    thor::pack_team_plan(pop[i].plan, plans_out + i * 21);
    for (int j = 0; j < final_m; ++j) {
      mat_out[i * final_m + j] = sim_score(pop[i].plan, opp_pool[j]);
    }
  }

  napi_value v_k, v_m, v_evals;
  napi_create_int32(env, final_k, &v_k);
  napi_create_int32(env, final_m, &v_m);
  napi_create_int32(env, evals, &v_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  return out_obj;
}

// evalMatrix(stateF64, myPlansF64, oppPlansF64, weightsF64, team) -> Float64Array(K * M)
static napi_value napi_eval_matrix(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  if (argc < 5 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in evalMatrix");
    return nullptr;
  }

  int32_t team = 1;
  napi_get_value_int32(env, args[4], &team);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };
  const thor::NnueNet nn{};

  const int K = static_cast<int>(my_len / 21);
  const int M = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_plans(K), opp_plans(M);
  for (int i = 0; i < K; ++i) {
    my_plans[i] = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, my_plans[i]);
  }
  for (int j = 0; j < M; ++j) {
    opp_plans[j] = thor::unpack_team_plan(opp_ptr + j * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, opp_plans[j]);
  }

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, K * M * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, K * M, mat_ab, 0, &mat_ta);
  double* out = static_cast<double*>(mat_data);

  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < M; ++j) {
      thor::State sim = base_st;
      thor::Move combined[7];
      if (team == 1) thor::combine_moves(my_plans[i], opp_plans[j], combined);
      else thor::combine_moves(opp_plans[j], my_plans[i], combined);
      thor::resolve_turn(sim, combined);
      out[i * M + j] = thor::evaluate_state_cpp(sim, team, w, nn);
    }
  }
  return mat_ta;
}

// runSmMcts(stateF64, myPlansF64, oppPlansF64, weightsF64, team, budgetMs, seed, maxDepth, cExplore)
// Multi-turn DUCT SM-MCTS inside C++ (returns { bestIndex, visits, sims })
static napi_value napi_run_sm_mcts(napi_env env, napi_callback_info info) {
  size_t argc = 9;
  napi_value args[9];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  if (argc < 9 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSmMcts");
    return nullptr;
  }

  int32_t team = 1, seed = 1, max_depth = 3;
  double budget_ms = 50.0, c_explore = 0.85;
  napi_get_value_int32(env, args[4], &team);
  napi_get_value_double(env, args[5], &budget_ms);
  napi_get_value_int32(env, args[6], &seed);
  napi_get_value_int32(env, args[7], &max_depth);
  napi_get_value_double(env, args[8], &c_explore);

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State root_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };
  const thor::NnueNet nn{};

  const int K = static_cast<int>(my_len / 21);
  const int M = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_root(K), opp_root(M);
  for (int i = 0; i < K; ++i) {
    my_root[i] = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(root_st, team, my_root[i]);
  }
  for (int j = 0; j < M; ++j) {
    opp_root[j] = thor::unpack_team_plan(opp_ptr + j * 21, enemy_team);
    thor::sanitize_team_plan(root_st, enemy_team, opp_root[j]);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  const double deadline_ms = std::max(8.0, budget_ms * 0.85);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // Root DUCT stats + 2-ply rollout with mutated continuations
  std::vector<int> my_visits(K, 0), opp_visits(M, 0);
  std::vector<double> my_sum(K, 0.0), opp_sum(M, 0.0);
  int total_visits = 0;
  int sims = 0;

  auto select_ucb = [&](const std::vector<int>& vis, const std::vector<double>& sm) {
    const int n = static_cast<int>(vis.size());
    for (int i = 0; i < n; ++i) if (vis[i] == 0) return i;
    const double log_n = std::log(total_visits + 1.0);
    int best = 0;
    double best_v = -1e18;
    for (int i = 0; i < n; ++i) {
      const double u = (sm[i] / vis[i]) + c_explore * std::sqrt(log_n / vis[i]) + rng.next() * 1e-6;
      if (u > best_v) { best_v = u; best = i; }
    }
    return best;
  };

  // Quick tactical continuation for depth >= 2 inside C++ (aim at closest enemy + advance/strafe)
  auto make_rollout_plan = [&](const thor::State& st, int tm) {
    thor::TeamPlan tp{};
    const int base_id = (tm == 1) ? 1 : 4;
    const int opp_base = (tm == 1) ? 4 : 1;
    for (int k = 0; k < 3; ++k) {
      const int sid = base_id + k;
      const thor::Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) { tp.m[k].present = false; continue; }
      tp.m[k].present = true;
      int tgt = -1; double best_d = 1e18;
      for (int e = 0; e < 3; ++e) {
        const thor::Ship& es = st.ships[opp_base + e];
        if (!es.alive) continue;
        const double d = std::hypot(es.x - s.x, es.y - s.y);
        if (d < best_d) { best_d = d; tgt = opp_base + e; }
      }
      if (tgt < 0) {
        tp.m[k] = {sid, s.x, s.y, s.rotation, thor::W_NONE, s.x, s.y, true};
        continue;
      }
      const thor::Ship& es = st.ships[tgt];
      const double ang = std::atan2(es.y - s.y, es.x - s.x) + (rng.next() - 0.5) * 1.4;
      const double step = s.speed * (0.45 + 0.45 * rng.next());
      tp.m[k].x = s.x + std::cos(ang) * step;
      tp.m[k].y = s.y + std::sin(ang) * step;
      tp.m[k].tx = es.x + (rng.next() - 0.5) * 40.0;
      tp.m[k].ty = es.y + (rng.next() - 0.5) * 40.0;
      tp.m[k].arma = (rng.next() < 0.55) ? s.arma1 : s.arma2;
    }
    thor::sanitize_team_plan(st, tm, tp);
    return tp;
  };

  while (elapsed_ms() < deadline_ms && sims < 3000) {
    const int i = select_ucb(my_visits, my_sum);
    const int j = select_ucb(opp_visits, opp_sum);

    thor::State sim = root_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_root[i], opp_root[j], combined);
    else thor::combine_moves(opp_root[j], my_root[i], combined);
    thor::resolve_turn(sim, combined);
    sims += 1;

    for (int d = 1; d < max_depth && sim.outcome == 0; ++d) {
      auto r_my = make_rollout_plan(sim, team);
      auto r_opp = make_rollout_plan(sim, enemy_team);
      if (team == 1) thor::combine_moves(r_my, r_opp, combined);
      else thor::combine_moves(r_opp, r_my, combined);
      thor::resolve_turn(sim, combined);
      sims += 1;
    }

    const double v = std::tanh(thor::evaluate_state_cpp(sim, team, w, nn) / 1200.0);
    total_visits += 1;
    my_visits[i] += 1;
    my_sum[i] += v;
    opp_visits[j] += 1;
    opp_sum[j] -= v;
  }

  int best_i = 0;
  double best_score = -1e18;
  for (int i = 0; i < K; ++i) {
    const double s = my_visits[i] > 0 ? (my_sum[i] / my_visits[i]) : -1e9;
    if (s > best_score) { best_score = s; best_i = i; }
  }

  napi_value out_obj, v_best, v_vis, v_sims;
  napi_create_object(env, &out_obj);
  napi_create_int32(env, best_i, &v_best);
  napi_create_int32(env, total_visits, &v_vis);
  napi_create_int32(env, sims, &v_sims);
  napi_set_named_property(env, out_obj, "bestIndex", v_best);
  napi_set_named_property(env, out_obj, "visits", v_vis);
  napi_set_named_property(env, out_obj, "sims", v_sims);
  return out_obj;
}

// runDoubleOracleH2: 2-turn horizon (H=2) + EMP-setup lookahead + human-like evasive opponent modeling
static napi_value napi_run_double_oracle_h2(napi_env env, napi_callback_info info) {
  size_t argc = 12;
  napi_value args[12];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;

  if (argc < 12 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len)) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runDoubleOracleH2");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  int32_t team = 1, seed = 1, pop_size = 18, top_k = 6;
  double budget_ms = 50.0;
  napi_get_value_int32(env, args[7], &team);
  napi_get_value_double(env, args[8], &budget_ms);
  napi_get_value_int32(env, args[9], &seed);
  napi_get_value_int32(env, args[10], &pop_size);
  napi_get_value_int32(env, args[11], &top_k);

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));

  // Inject 2 human-like lateral-juke/kiting plans into opp_pool so bot doesn't overfit to predictable bot movement
  auto make_evasive_plan = [&](const thor::State& st, int tm, double side_sign) {
    thor::TeamPlan tp{};
    const int base_id = (tm == 1) ? 1 : 4;
    const int opp_base = (tm == 1) ? 4 : 1;
    for (int k = 0; k < 3; ++k) {
      const int sid = base_id + k;
      const thor::Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) { tp.m[k].present = false; continue; }
      tp.m[k].present = true;
      int tgt = -1; double best_hp = 1e18;
      for (int e = 0; e < 3; ++e) {
        const thor::Ship& es = st.ships[opp_base + e];
        if (!es.alive) continue;
        if (es.hp < best_hp) { best_hp = es.hp; tgt = opp_base + e; }
      }
      if (tgt < 0) {
        tp.m[k] = {sid, s.x, s.y, s.rotation, thor::W_NONE, s.x, s.y, true};
        continue;
      }
      const thor::Ship& es = st.ships[tgt];
      const double ang = std::atan2(es.y - s.y, es.x - s.x);
      // Perpendicular kiting (90 deg + slight retreat)
      const double move_ang = ang + side_sign * (thor::PI * 0.58);
      const double step = s.speed * 0.88;
      tp.m[k].x = s.x + std::cos(move_ang) * step;
      tp.m[k].y = s.y + std::sin(move_ang) * step;
      tp.m[k].tx = es.x;
      tp.m[k].ty = es.y;
      if (s.arma1 == thor::W_LASER || s.arma2 == thor::W_LASER) tp.m[k].arma = thor::W_LASER;
      else if (s.arma1 == thor::W_TORPEDO || s.arma2 == thor::W_TORPEDO) tp.m[k].arma = thor::W_TORPEDO;
      else tp.m[k].arma = s.arma1;
    }
    thor::sanitize_team_plan(st, tm, tp);
    return tp;
  };
  opp_pool.push_back(make_evasive_plan(base_st, enemy_team, 1.0));
  opp_pool.push_back(make_evasive_plan(base_st, enemy_team, -1.0));

  // Fast tactical turn-2 continuation (with EMP-rush & finish-kill awareness)
  auto make_tactical_t2 = [&](const thor::State& st, int tm) {
    thor::TeamPlan tp{};
    const int base_id = (tm == 1) ? 1 : 4;
    const int opp_base = (tm == 1) ? 4 : 1;
    for (int k = 0; k < 3; ++k) {
      const int sid = base_id + k;
      const thor::Ship& s = st.ships[sid];
      tp.m[k].ship_id = sid;
      if (!s.alive) { tp.m[k].present = false; continue; }
      tp.m[k].present = true;
      int tgt = -1; double best_score = 1e18;
      for (int e = 0; e < 3; ++e) {
        const thor::Ship& es = st.ships[opp_base + e];
        if (!es.alive) continue;
        const double sc = es.hp + std::hypot(es.x - s.x, es.y - s.y) * 0.6;
        if (sc < best_score) { best_score = sc; tgt = opp_base + e; }
      }
      if (tgt < 0) {
        tp.m[k] = {sid, s.x, s.y, s.rotation, thor::W_NONE, s.x, s.y, true};
        continue;
      }
      const thor::Ship& es = st.ships[tgt];
      const double d = std::hypot(es.x - s.x, es.y - s.y);
      const double ang = std::atan2(es.y - s.y, es.x - s.x);
      const bool has_emp = (s.arma1 == thor::W_EMP || s.arma2 == thor::W_EMP);
      const bool has_laser = (s.arma1 == thor::W_LASER || s.arma2 == thor::W_LASER);
      const bool has_torp = (s.arma1 == thor::W_TORPEDO || s.arma2 == thor::W_TORPEDO);
      const bool has_gran = (s.arma1 == thor::W_GRENADE || s.arma2 == thor::W_GRENADE);

      if (has_emp && !es.disabled && d <= s.speed + 55.0) {
        // Rush into EMP range and stun!
        const double step = std::min(s.speed, std::max(0.0, d - 28.0));
        tp.m[k].x = s.x + std::cos(ang) * step;
        tp.m[k].y = s.y + std::sin(ang) * step;
        tp.m[k].tx = es.x;
        tp.m[k].ty = es.y;
        tp.m[k].arma = thor::W_EMP;
      } else {
        const double strafe = ang + ((k % 2 == 0) ? 1.25 : -1.25);
        const double step = s.speed * 0.80;
        tp.m[k].x = s.x + std::cos(strafe) * step;
        tp.m[k].y = s.y + std::sin(strafe) * step;
        tp.m[k].tx = es.x;
        tp.m[k].ty = es.y;
        if (st.cenario == 1 && has_gran) tp.m[k].arma = thor::W_GRENADE;
        else if (has_laser) tp.m[k].arma = thor::W_LASER;
        else if (has_torp && d < 380.0 && st.cenario != 1) tp.m[k].arma = thor::W_TORPEDO;
        else if (has_gran) tp.m[k].arma = thor::W_GRENADE;
        else if (has_torp && d < 380.0) tp.m[k].arma = thor::W_TORPEDO;
        else tp.m[k].arma = s.arma1;
      }
    }
    thor::sanitize_team_plan(st, tm, tp);
    return tp;
  };

  const auto t0 = std::chrono::steady_clock::now();
  const double deadline_ms = std::max(10.0, budget_ms * 0.85);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int evals = 0;
  auto sim_score_h2 = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p, bool do_h2) {
    thor::State sim1 = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim1, combined);
    evals += 1;
    const double v1 = thor::evaluate_state_cpp(sim1, team, w, nn);
    if (!do_h2 || sim1.outcome != 0) return v1;

    thor::State sim2 = sim1;
    auto my_t2 = make_tactical_t2(sim1, team);
    auto opp_t2 = make_tactical_t2(sim1, enemy_team);
    if (team == 1) thor::combine_moves(my_t2, opp_t2, combined);
    else thor::combine_moves(opp_t2, my_t2, combined);
    thor::resolve_turn(sim2, combined);
    evals += 1;
    const double v2 = thor::evaluate_state_cpp(sim2, team, w, nn);
    return 0.62 * v1 + 0.38 * v2;
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  auto eval_my = [&](const thor::TeamPlan& p, bool do_h2) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_h2(p, op, do_h2);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.60 * mn + 0.40 * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  // Phase 1: Fast 1-ply exploration + H=2 refinement
  std::vector<ScoredPlan> pop;
  pop.reserve(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    if (i >= 3 && elapsed_ms() > deadline_ms * 0.55) break;
    thor::TeamPlan p = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 55.0, 34.0, rng);
    pop.push_back({p, eval_my(p, false)});
  }
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; wave < 2 && elapsed_ms() < deadline_ms * 0.72; ++wave) {
    for (int gen = 0; gen < 3 && elapsed_ms() < deadline_ms * 0.68; ++gen) {
      const double sp = std::max(10.0, 48.0 * std::pow(0.78, wave * 3 + gen));
      const double sa = std::max(6.0, 30.0 * std::pow(0.78, wave * 3 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      while (static_cast<int>(next_pop.size()) < pop_size && elapsed_ms() < deadline_ms * 0.68) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        auto child = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
        next_pop.push_back({child, eval_my(child, wave >= 1)});
      }
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    if (wave == 0 && elapsed_ms() < deadline_ms * 0.72 && opp_pool.size() < 8) {
      const int check_n = std::min<int>(3, pop.size());
      thor::TeamPlan best_counter = opp_pool[0];
      double best_counter_val = 1e18;
      for (int c = 0; c < 8 && elapsed_ms() < deadline_ms * 0.75; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        auto cand_op = thor::mutate_plan(base_st, enemy_team, base_op, 44.0, 28.0, rng);
        double avg_v = 0.0;
        for (int k = 0; k < check_n; ++k) avg_v += sim_score_h2(pop[k].plan, cand_op, false);
        avg_v /= check_n;
        if (avg_v < best_counter_val) {
          best_counter_val = avg_v;
          best_counter = cand_op;
        }
      }
      opp_pool.push_back(best_counter);
    }
  }

  // Final H=2 exact payoff matrix on top-K x opp_pool
  const int final_k = std::min<int>(top_k, pop.size());
  const int final_m = static_cast<int>(opp_pool.size());

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, final_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, final_k * final_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, final_k * final_m, mat_ab, 0, &mat_ta);
  double* mat_out = static_cast<double*>(mat_data);

  for (int i = 0; i < final_k; ++i) {
    thor::pack_team_plan(pop[i].plan, plans_out + i * 21);
    for (int j = 0; j < final_m; ++j) {
      mat_out[i * final_m + j] = sim_score_h2(pop[i].plan, opp_pool[j], true);
    }
  }

  napi_value v_k, v_m, v_evals;
  napi_create_int32(env, final_k, &v_k);
  napi_create_int32(env, final_m, &v_m);
  napi_create_int32(env, evals, &v_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  return out_obj;
}

// alphastarForward(stateF64, asWeightsF32, team) -> { move_logits, tgt_logits, wep_logits, aim_logits, value }
static napi_value napi_alphastar_forward(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;
  int32_t team = 1;
  if (argc < 3 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &as_ptr, &as_len) ||
      st_len < thor::STATE_DOUBLES || as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid arguments to alphastarForward");
    return nullptr;
  }
  napi_get_value_int32(env, args[2], &team);

  const thor::State st = thor::unpack_state(st_ptr, st_len);
  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  thor::AlphaStarNetCPP::Output out{};
  as_net.forward_state(st, team, out, true);

  auto make_f32 = [&](const float* src, size_t n) {
    napi_value ab, ta;
    void* data = nullptr;
    napi_create_arraybuffer(env, n * sizeof(float), &data, &ab);
    std::memcpy(data, src, n * sizeof(float));
    napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta);
    return ta;
  };

  napi_value obj, v_val, v_coord;
  napi_create_object(env, &obj);
  napi_create_double(env, static_cast<double>(out.value), &v_val);
  napi_get_boolean(env, as_net.use_coord, &v_coord);
  napi_set_named_property(env, obj, "move_logits", make_f32(out.move_logits, static_cast<size_t>(3 * as_net.move_bins)));
  napi_set_named_property(env, obj, "tgt_logits", make_f32(out.tgt_logits, 9));
  napi_set_named_property(env, obj, "wep_logits", make_f32(out.wep_logits, 6));
  napi_set_named_property(env, obj, "aim_logits", make_f32(out.aim_logits, 27));
  napi_set_named_property(env, obj, "own_h", make_f32(out.own_h, static_cast<size_t>(3 * as_net.d_model)));
  napi_set_named_property(env, obj, "use_coord", v_coord);
  napi_set_named_property(env, obj, "value", v_val);
  return obj;
}

// runDoubleOracleAlphaStar(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                          asWeightsF32, asValueBlend, h2Weight, team, budgetMs, seed, popSize, topK, threads)
static napi_value napi_run_double_oracle_alphastar(napi_env env, napi_callback_info info) {
  size_t argc = 16;
  napi_value args[16];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;

  if (argc < 16 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &as_ptr, &as_len) ||
      as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runDoubleOracleAlphaStar");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0, as_value_blend = 0.65, h2_weight = 0.45, budget_ms = 80.0;
  int32_t team = 1, seed = 1, pop_size = 20, top_k = 6, threads = 1;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  napi_get_value_double(env, args[8], &as_value_blend);
  napi_get_value_double(env, args[9], &h2_weight);
  napi_get_value_int32(env, args[10], &team);
  napi_get_value_double(env, args[11], &budget_ms);
  napi_get_value_int32(env, args[12], &seed);
  napi_get_value_int32(env, args[13], &pop_size);
  napi_get_value_int32(env, args[14], &top_k);
  napi_get_value_int32(env, args[15], &threads);
  threads = std::max(1, std::min(16, threads));

  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();

  // Detecta regime de Endgame (<= 2 naves vivas por lado) para aprofundar horizonte e precisão fina
  int my_alive_cnt = 0, opp_alive_cnt = 0;
  for (int i = 1; i <= 6; ++i) {
    if (!base_st.ships[i].alive) continue;
    if (base_st.ships[i].team == team) my_alive_cnt += 1;
    else opp_alive_cnt += 1;
  }
  const bool is_endgame_duel = (my_alive_cnt <= 2 && opp_alive_cnt <= 2);

  // True arbitrary-time anytime scaling (works for 100ms, 500ms, 2s, 5s, 10s, 20s, 42s+ with no fixed wave cap!)
  const int t2_samples = (h2_weight > 0.0)
    ? ((budget_ms >= 7500.0) ? 4 : ((budget_ms >= 1100.0) ? 3 : ((budget_ms >= 350.0) ? 2 : 1)))
    : 0;
  // Com tiling 4x FMA (0.29ms/fwd) + Sequential Halving + H=3 seletivo (~65% menos forwards H=3),
  // destrava H=3 global em >= 3500ms (sobra +1.2s para Stage 1 em 5s!) e em Endgame <=2v2 já em >= 1200ms (H=4 em >= 4500ms)!
  const bool do_h3_cfg = (h2_weight > 0.0 && (budget_ms >= 3500.0 || (is_endgame_duel && budget_ms >= 1200.0)));
  const bool do_h4_cfg = (do_h3_cfg && is_endgame_duel && budget_ms >= 4500.0);
  const double h3_weight = do_h3_cfg ? (do_h4_cfg ? 0.32 : 0.25) : 0.0;
  const int max_opp_pool = (budget_ms >= 15000.0) ? 26
    : (budget_ms >= 8000.0) ? 22
    : (budget_ms >= 4000.0) ? 18
    : (budget_ms >= 1100.0) ? 16
    : (budget_ms >= 350.0) ? 12 : 9;

  // Calibração dinâmica do custo de forward após batch duplo + AVX2 2x4 FMA intrínseco (v3 ~0.24ms/eval em par!)
  const double net_cost_scale = (static_cast<double>(as_net.d_model) / 128.0) *
                                (static_cast<double>(as_net.d_model) / 128.0) *
                                (static_cast<double>(as_net.n_layers) / 3.0);
  const double est_fwd_ms = 0.118 * net_cost_scale;
  // Expansão H=3/H=4 seletiva roda apenas nos ~2 pares ativos do mini-Nash de Turno 2 (em vez de todos os R*R!)
  const double extra_h3_fwds = do_h4_cfg ? 8.0 : (do_h3_cfg ? 4.5 : 0.0);
  const double eff_k_h2 = (top_k >= 6) ? std::max(4.0, std::ceil(top_k * 0.55)) : static_cast<double>(top_k);
  const double est_h1_ms = (top_k * max_opp_pool * 2.0 * est_fwd_ms) / threads;
  const double est_h2_ms = (t2_samples > 0)
    ? (eff_k_h2 * max_opp_pool * (2.0 * t2_samples * t2_samples + extra_h3_fwds) * est_fwd_ms) / threads
    : 0.0;
  const double est_stage2_ms = std::min(budget_ms * 0.58, est_h1_ms + est_h2_ms);
  const double stage1_deadline = std::max(10.0, budget_ms * 0.90 - est_stage2_ms);
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  int evals = 0;
  auto sim_score_fast = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    thor::State sim = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim, combined);
    return thor::evaluate_state_cpp(sim, team, w, nn);
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  auto eval_my_fast = [&](const thor::TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_fast(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.65 * mn + 0.35 * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  // Stage 1: Full-budget clock-driven C++ Double Oracle evolution (no fixed wave cap!)
  std::vector<thor::TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 50.0, 30.0, rng);
  }
  std::vector<ScoredPlan> pop(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_fast(init_plans[i])};
  }
  evals += pop_size * static_cast<int>(opp_pool.size());
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; elapsed_ms() < stage1_deadline; ++wave) {
    // Cyclic annealing so long budgets (>2s) keep exploring fresh basins as well as fine-tuning!
    const int phase = wave % 10;
    for (int gen = 0; gen < 3 && elapsed_ms() < stage1_deadline; ++gen) {
      const double sp = std::max(6.0, 48.0 * std::pow(0.84, phase * 2 + gen));
      const double sa = std::max(4.0, 28.0 * std::pow(0.84, phase * 2 + gen));
      const int elite = std::max(2, static_cast<int>(pop.size()) / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<thor::TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) {
        child_fit[c] = eval_my_fast(children[c]);
      }
      evals += n_children * static_cast<int>(opp_pool.size());
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }

    if (elapsed_ms() < stage1_deadline && static_cast<int>(opp_pool.size()) < max_opp_pool) {
      const int check_n = std::min<int>(8, pop.size());
      // Softmax / Nash-like weights over top elites so opponent counter-search targets our strongest plans!
      double pw[8], pw_sum = 0.0;
      const double f_max = pop[0].fitness;
      for (int k = 0; k < check_n; ++k) {
        pw[k] = std::exp(std::max(-6.0, (pop[k].fitness - f_max) / 220.0));
        pw_sum += pw[k];
      }
      for (int k = 0; k < check_n; ++k) pw[k] /= std::max(1e-9, pw_sum);

      const int counter_cands = (budget_ms >= 4000.0) ? 24 : ((budget_ms >= 350.0) ? 16 : 10);
      std::vector<thor::TeamPlan> cand_ops(counter_cands);
      for (int c = 0; c < counter_cands; ++c) {
        const auto& base_op = opp_pool[c % opp_pool.size()];
        cand_ops[c] = thor::mutate_plan(base_st, enemy_team, base_op, 44.0, 28.0, rng);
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
      for (int c = 1; c < counter_cands; ++c) {
        if (cand_vals[c] < cand_vals[best_c]) best_c = c;
      }
      opp_pool.push_back(cand_ops[best_c]);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int i = 0; i < static_cast<int>(pop.size()); ++i) {
        pop[i].fitness = eval_my_fast(pop[i].plan);
      }
      evals += static_cast<int>(pop.size()) * static_cast<int>(opp_pool.size());
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
  }

  // Pick diverse top-K elites from evolved population
  std::vector<thor::TeamPlan> final_plans;
  final_plans.reserve(top_k);
  for (int i = 0; i < static_cast<int>(pop.size()) && static_cast<int>(final_plans.size()) < top_k; ++i) {
    bool dup = false;
    for (const auto& fp : final_plans) {
      double diff = 0.0;
      for (int k = 0; k < 3; ++k) {
        diff += std::abs(fp.m[k].x - pop[i].plan.m[k].x) + std::abs(fp.m[k].y - pop[i].plan.m[k].y) +
                std::abs(fp.m[k].tx - pop[i].plan.m[k].tx) + std::abs(fp.m[k].ty - pop[i].plan.m[k].ty) +
                (fp.m[k].arma != pop[i].plan.m[k].arma ? 50.0 : 0.0);
      }
      if (diff < 18.0) { dup = true; break; }
    }
    if (!dup) final_plans.push_back(pop[i].plan);
  }
  while (static_cast<int>(final_plans.size()) < std::min<int>(top_k, pop.size())) {
    final_plans.push_back(pop[final_plans.size()].plan);
  }
  // Protege a semente neural greedy pura (my_seeds[0]) contra descarte prematuro pelo filtro raso H=1 do Stage 1,
  // MAS apenas quando não for um erro tático óbvio no Turno 1 (ex.: bater em asteroide/Buraco Negro):
  if (n_my_seeds > 0 && !final_plans.empty() && !pop.empty()) {
    bool has_greedy = false;
    for (const auto& fp : final_plans) {
      double diff = 0.0;
      for (int k = 0; k < 3; ++k) {
        diff += std::abs(fp.m[k].x - my_seeds[0].m[k].x) + std::abs(fp.m[k].y - my_seeds[0].m[k].y) +
                std::abs(fp.m[k].tx - my_seeds[0].m[k].tx) + std::abs(fp.m[k].ty - my_seeds[0].m[k].ty) +
                (fp.m[k].arma != my_seeds[0].m[k].arma ? 50.0 : 0.0);
      }
      if (diff < 28.0) { has_greedy = true; break; }
    }
    if (!has_greedy && eval_my_fast(my_seeds[0]) >= pop[0].fitness - 220.0) {
      final_plans.back() = my_seeds[0];
    }
  }

  const int final_k = static_cast<int>(final_plans.size());
  const int final_m = static_cast<int>(opp_pool.size());

  std::vector<double> mat_buf(static_cast<size_t>(final_k * final_m), 0.0);

  // Fast R x R (up to 4x4) zero-sum Nash value + strategies via regret matching (for Turn-2 subgame)
  auto solve_mini_nash = [](const double sub[4][4], int R, double rp_out[4] = nullptr, double cp_out[4] = nullptr) -> double {
    if (R == 1) {
      if (rp_out) rp_out[0] = 1.0;
      if (cp_out) cp_out[0] = 1.0;
      return sub[0][0];
    }
    double r_reg[4] = {0, 0, 0, 0}, c_reg[4] = {0, 0, 0, 0};
    double r_sum[4] = {0, 0, 0, 0}, c_sum[4] = {0, 0, 0, 0};
    const int iters = 50;
    for (int it = 0; it < iters; ++it) {
      double rp[4], cp[4], rs = 0.0, cs = 0.0;
      for (int a = 0; a < R; ++a) { rp[a] = std::max(0.0, r_reg[a]); rs += rp[a]; }
      for (int b = 0; b < R; ++b) { cp[b] = std::max(0.0, c_reg[b]); cs += cp[b]; }
      for (int a = 0; a < R; ++a) rp[a] = (rs > 1e-9) ? (rp[a] / rs) : (1.0 / R);
      for (int b = 0; b < R; ++b) cp[b] = (cs > 1e-9) ? (cp[b] / cs) : (1.0 / R);
      for (int a = 0; a < R; ++a) r_sum[a] += rp[a];
      for (int b = 0; b < R; ++b) c_sum[b] += cp[b];
      double ev = 0.0;
      double row_u[4] = {0, 0, 0, 0}, col_u[4] = {0, 0, 0, 0};
      for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
          row_u[a] += sub[a][b] * cp[b];
          col_u[b] += sub[a][b] * rp[a];
          ev += rp[a] * sub[a][b] * cp[b];
        }
      }
      for (int a = 0; a < R; ++a) r_reg[a] += (row_u[a] - ev);
      for (int b = 0; b < R; ++b) c_reg[b] += (ev - col_u[b]);
    }
    double val = 0.0;
    for (int a = 0; a < R; ++a) {
      const double ra = r_sum[a] / iters;
      if (rp_out) rp_out[a] = ra;
      for (int b = 0; b < R; ++b) {
        const double cb = c_sum[b] / iters;
        if (cp_out && a == 0) cp_out[b] = cb;
        val += ra * sub[a][b] * cb;
      }
    }
    return val;
  };

  // Stage 2A: Exact Turn-1 Physics + Neural V(sim1) screen across ALL final_k x final_m cells
  int as_evals = 0;
  const int total_cells = final_k * final_m;
  const bool do_h2_cfg = (h2_weight > 0.0 && t2_samples >= 1);
  const double v1_blend = do_h2_cfg ? (as_value_blend * 0.25) : as_value_blend;
  const double hard_deadline = budget_ms * 0.96;

  std::vector<thor::State> sim1_cache(total_cells);
  std::vector<thor::AlphaStarNetCPP::Output> out1_my_cache(total_cells);
  std::vector<thor::AlphaStarNetCPP::Output> out1_opp_cache(total_cells);
  std::vector<uint8_t> out1_valid(total_cells, 0);
  std::vector<double> score1_cache(total_cells, 0.0);
  std::vector<uint8_t> sim1_terminal(total_cells, 0);

  #pragma omp parallel for schedule(dynamic) reduction(+:as_evals,evals) if(threads > 1) num_threads(threads)
  for (int idx = 0; idx < total_cells; ++idx) {
    const int i = idx / final_m;
    const int j = idx % final_m;

    thor::State sim1 = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(final_plans[i], opp_pool[j], combined);
    else thor::combine_moves(opp_pool[j], final_plans[i], combined);
    thor::resolve_turn(sim1, combined);
    evals += 1;
    sim1_cache[idx] = sim1;

    if (sim1.outcome != 0) {
      sim1_terminal[idx] = 1;
      const double tv = (sim1.outcome == 3) ? 0.0 : ((sim1.outcome == team) ? 10000.0 : -10000.0);
      score1_cache[idx] = tv;
      mat_buf[idx] = tv;
      continue;
    }

    const double v1_tac = thor::evaluate_state_cpp(sim1, team, w, nn);
    const double now_ms = elapsed_ms();
    if (now_ms > hard_deadline) {
      score1_cache[idx] = v1_tac;
      mat_buf[idx] = v1_tac;
      continue;
    }

    // Batch duplo (team + enemy_team em 1 única passagem pelos pesos L2/L3 + cache Stage 2A->2B!)
    as_net.forward_state_pair(sim1, team, out1_my_cache[idx], enemy_team, out1_opp_cache[idx], do_h2_cfg);
    out1_valid[idx] = 1;
    as_evals += 2;

    const double v1_as = 0.5 * (static_cast<double>(out1_my_cache[idx].value) - static_cast<double>(out1_opp_cache[idx].value)) * 1800.0;
    const double s1 = (1.0 - v1_blend) * v1_tac + v1_blend * v1_as;
    score1_cache[idx] = s1;
    mat_buf[idx] = s1;
  }

  // Stage 2B: Sequential Halving (Gumbel AlphaZero-inspired) — poda linhas dominadas e concentra H=2/H=3/H=4 nos finalistas!
  std::vector<int> returned_rows(final_k);
  for (int i = 0; i < final_k; ++i) returned_rows[i] = i;

  if (do_h2_cfg && elapsed_ms() < budget_ms * 0.90) {
    std::vector<int> row_order(final_k);
    std::vector<double> row_rank(final_k, 0.0);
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
    std::sort(row_order.begin(), row_order.end(), [&](int a, int b) { return row_rank[a] > row_rank[b]; });
    const int survive_k = (final_k >= 6) ? std::max(4, static_cast<int>(std::ceil(final_k * 0.55))) : final_k;

    std::vector<int> deep_cells;
    deep_cells.reserve(survive_k * final_m);
    for (int ri = 0; ri < survive_k; ++ri) {
      const int row_i = row_order[ri];
      for (int j = 0; j < final_m; ++j) {
        const int idx = row_i * final_m + j;
        if (!sim1_terminal[idx] && out1_valid[idx]) deep_cells.push_back(idx);
      }
    }

    std::vector<uint8_t> cell_h2_done(total_cells, 0);
    const int n_deep = static_cast<int>(deep_cells.size());
    #pragma omp parallel for schedule(dynamic) reduction(+:as_evals,evals) if(threads > 1) num_threads(threads)
    for (int di = 0; di < n_deep; ++di) {
      const int idx = deep_cells[di];
      const double now_ms = elapsed_ms();
      if (now_ms >= budget_ms * 0.94) continue;

      const thor::State& sim1 = sim1_cache[idx];
      const double score1 = score1_cache[idx];
      const thor::AlphaStarNetCPP::Output& out1_my = out1_my_cache[idx];
      const thor::AlphaStarNetCPP::Output& out1_opp = out1_opp_cache[idx];

      const int R = (now_ms < budget_ms * 0.85) ? t2_samples : 1;
      const bool do_h3 = do_h3_cfg && (now_ms < budget_ms * 0.83);
      const bool do_h4 = do_h4_cfg && do_h3 && (now_ms < budget_ms * 0.78);
      thor::Rng local_rng(static_cast<uint32_t>(seed * 131 + idx * 17 + 7));
      thor::TeamPlan my_t2[4], opp_t2[4];
      my_t2[0] = thor::AlphaStarNetCPP::decode_greedy(sim1, team, out1_my);
      opp_t2[0] = thor::AlphaStarNetCPP::decode_greedy(sim1, enemy_team, out1_opp);
      for (int r = 1; r < R; ++r) {
        const double temp = (r == 1) ? 0.55 : ((r == 2) ? 0.85 : 1.05);
        my_t2[r] = as_net.decode_plan_ar(sim1, team, out1_my, temp, &local_rng);
        opp_t2[r] = as_net.decode_plan_ar(sim1, enemy_team, out1_opp, temp, &local_rng);
      }

      thor::Move combined[7];
      double sub_mat[4][4];
      thor::State sim2_arr[4][4];
      thor::AlphaStarNetCPP::Output out2_my_arr[4][4];
      thor::AlphaStarNetCPP::Output out2_opp_arr[4][4];
      uint8_t sim2_nonterm[4][4] = {};

      for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
          thor::State sim2 = sim1;
          if (team == 1) thor::combine_moves(my_t2[a], opp_t2[b], combined);
          else thor::combine_moves(opp_t2[b], my_t2[a], combined);
          thor::resolve_turn(sim2, combined);
          evals += 1;

          if (sim2.outcome != 0) {
            sub_mat[a][b] = (sim2.outcome == 3) ? 0.0 : ((sim2.outcome == team) ? 10000.0 : -10000.0);
          } else {
            thor::AlphaStarNetCPP::Output out2_my{}, out2_opp{};
            as_net.forward_state_pair(sim2, team, out2_my, enemy_team, out2_opp, do_h3);
            as_evals += 2;
            const double v2_as = 0.5 * (static_cast<double>(out2_my.value) - static_cast<double>(out2_opp.value)) * 1800.0;
            const double v2_tac = thor::evaluate_state_cpp(sim2, team, w, nn);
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

      // Expansão H=3/H=4 seletiva APENAS nos pares ativos do mini-Nash de Turno 2 (corta ~65% dos forwards H=3!)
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
            if (p_ab < 0.12 && !(a == best_a && b == best_b)) continue;
            const thor::State& sim2 = sim2_arr[a][b];
            const thor::TeamPlan my_t3 = thor::AlphaStarNetCPP::decode_greedy(sim2, team, out2_my_arr[a][b]);
            const thor::TeamPlan opp_t3 = thor::AlphaStarNetCPP::decode_greedy(sim2, enemy_team, out2_opp_arr[a][b]);
            thor::State sim3 = sim2;
            if (team == 1) thor::combine_moves(my_t3, opp_t3, combined);
            else thor::combine_moves(opp_t3, my_t3, combined);
            thor::resolve_turn(sim3, combined);
            evals += 1;

            double s3 = 0.0;
            if (sim3.outcome != 0) {
              s3 = (sim3.outcome == 3) ? 0.0 : ((sim3.outcome == team) ? 10000.0 : -10000.0);
            } else {
              thor::AlphaStarNetCPP::Output out3_my{}, out3_opp{};
              as_net.forward_state_pair(sim3, team, out3_my, enemy_team, out3_opp, do_h4);
              as_evals += 2;
              const double v3_as = 0.5 * (static_cast<double>(out3_my.value) - static_cast<double>(out3_opp.value)) * 1800.0;
              const double v3_tac = thor::evaluate_state_cpp(sim3, team, w, nn);
              s3 = (1.0 - as_value_blend) * v3_tac + as_value_blend * v3_as;

              if (do_h4) {
                const thor::TeamPlan my_t4 = thor::AlphaStarNetCPP::decode_greedy(sim3, team, out3_my);
                const thor::TeamPlan opp_t4 = thor::AlphaStarNetCPP::decode_greedy(sim3, enemy_team, out3_opp);
                thor::State sim4 = sim3;
                if (team == 1) thor::combine_moves(my_t4, opp_t4, combined);
                else thor::combine_moves(opp_t4, my_t4, combined);
                thor::resolve_turn(sim4, combined);
                evals += 1;
                double s4 = 0.0;
                if (sim4.outcome != 0) {
                  s4 = (sim4.outcome == 3) ? 0.0 : ((sim4.outcome == team) ? 10000.0 : -10000.0);
                } else {
                  thor::AlphaStarNetCPP::Output out4_my{}, out4_opp{};
                  as_net.forward_state_pair(sim4, team, out4_my, enemy_team, out4_opp, false);
                  as_evals += 2;
                  const double v4_as = 0.5 * (static_cast<double>(out4_my.value) - static_cast<double>(out4_opp.value)) * 1800.0;
                  const double v4_tac = thor::evaluate_state_cpp(sim4, team, w, nn);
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
      cell_h2_done[idx] = 1;
    }

    // Calibração de escala H=1 -> H=2 nas linhas podadas quando há Mini-Nash no Turno 2 (t2_samples >= 2):
    // Impede que linhas podadas vençam o Nash por ilusão de horizonte quando o Turno 2 tem perda global!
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

  const int out_k = static_cast<int>(returned_rows.size());
  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, out_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, out_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, out_k * final_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, out_k * final_m, mat_ab, 0, &mat_ta);
  double* mat_out = static_cast<double*>(mat_data);

  for (int ri = 0; ri < out_k; ++ri) {
    const int src_i = returned_rows[ri];
    thor::pack_team_plan(final_plans[src_i], plans_out + ri * 21);
    std::memcpy(mat_out + ri * final_m, mat_buf.data() + src_i * final_m, sizeof(double) * final_m);
  }

  napi_value v_k, v_m, v_evals, v_as_evals;
  napi_create_int32(env, out_k, &v_k);
  napi_create_int32(env, final_m, &v_m);
  napi_create_int32(env, evals, &v_evals);
  napi_create_int32(env, as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

// runSmMctsAlphaStar(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                    asWeightsF32, asValueBlend, team, budgetMs, seed, rootK, maxDepth, threads)
static napi_value napi_run_sm_mcts_alphastar(napi_env env, napi_callback_info info) {
  size_t argc = 15;
  napi_value args[15];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;

  if (argc < 15 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &as_ptr, &as_len) ||
      as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSmMctsAlphaStar");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0, as_value_blend = 0.35, budget_ms = 500.0;
  int32_t team = 1, seed = 1, root_k = 10, max_depth = 8, threads = 1;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  napi_get_value_double(env, args[8], &as_value_blend);
  napi_get_value_int32(env, args[9], &team);
  napi_get_value_double(env, args[10], &budget_ms);
  napi_get_value_int32(env, args[11], &seed);
  napi_get_value_int32(env, args[12], &root_k);
  napi_get_value_int32(env, args[13], &max_depth);
  napi_get_value_int32(env, args[14], &threads);
  threads = std::max(1, std::min(16, threads));
  root_k = std::max(3, std::min(16, root_k));
  max_depth = std::max(2, std::min(12, max_depth));

  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);

  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  thor::Rng rng(static_cast<uint32_t>(seed));
  const auto t0 = std::chrono::steady_clock::now();
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // Stage 1 (28% of budget): Fast NNUE-guided Double Oracle warmup to sharpen continuous root micro-tactics
  const double warmup_deadline = std::max(10.0, std::min(budget_ms * 0.28, 650.0));
  const int pop_size = std::max(root_k * 2 + 8, 28);
  const int max_opp_root = std::max(6, std::min(12, root_k));

  auto sim_score_fast = [&](const thor::TeamPlan& my_p, const thor::TeamPlan& opp_p) {
    thor::State sim = base_st;
    thor::Move combined[7];
    if (team == 1) thor::combine_moves(my_p, opp_p, combined);
    else thor::combine_moves(opp_p, my_p, combined);
    thor::resolve_turn(sim, combined);
    return thor::evaluate_state_cpp(sim, team, w, nn);
  };

  struct ScoredPlan {
    thor::TeamPlan plan;
    double fitness;
  };

  auto eval_my_fast = [&](const thor::TeamPlan& p) {
    double mn = 1e18, sm = 0.0;
    for (const auto& op : opp_pool) {
      const double v = sim_score_fast(p, op);
      if (v < mn) mn = v;
      sm += v;
    }
    return 0.65 * mn + 0.35 * (sm / std::max<size_t>(1, opp_pool.size()));
  };

  std::vector<thor::TeamPlan> init_plans(pop_size);
  for (int i = 0; i < pop_size; ++i) {
    init_plans[i] = (i < n_my_seeds)
      ? my_seeds[i]
      : thor::mutate_plan(base_st, team, my_seeds[i % n_my_seeds], 46.0, 28.0, rng);
  }
  std::vector<ScoredPlan> pop(pop_size);
  #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
  for (int i = 0; i < pop_size; ++i) {
    pop[i] = {init_plans[i], eval_my_fast(init_plans[i])};
  }
  std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });

  for (int wave = 0; elapsed_ms() < warmup_deadline; ++wave) {
    for (int gen = 0; gen < 2 && elapsed_ms() < warmup_deadline; ++gen) {
      const double sp = std::max(6.0, 44.0 * std::pow(0.84, (wave % 8) * 2 + gen));
      const double sa = std::max(4.0, 26.0 * std::pow(0.84, (wave % 8) * 2 + gen));
      const int elite = std::max(2, pop_size / 3);
      std::vector<ScoredPlan> next_pop(pop.begin(), pop.begin() + elite);
      const int n_children = std::max(0, pop_size - elite);
      std::vector<thor::TeamPlan> children(n_children);
      for (int c = 0; c < n_children; ++c) {
        const auto& p1 = pop[static_cast<int>(rng.next() * elite) % elite].plan;
        const int r2_max = std::min<int>(pop.size(), elite + 4);
        const auto& p2 = pop[static_cast<int>(rng.next() * r2_max) % r2_max].plan;
        children[c] = thor::mutate_plan(base_st, team, thor::crossover_plan(p1, p2, rng), sp, sa, rng);
      }
      std::vector<double> child_fit(n_children, 0.0);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < n_children; ++c) child_fit[c] = eval_my_fast(children[c]);
      for (int c = 0; c < n_children; ++c) next_pop.push_back({children[c], child_fit[c]});
      pop = std::move(next_pop);
      std::sort(pop.begin(), pop.end(), [](const ScoredPlan& a, const ScoredPlan& b) { return a.fitness > b.fitness; });
    }
    if (elapsed_ms() < warmup_deadline && static_cast<int>(opp_pool.size()) < max_opp_root) {
      const int check_n = std::min<int>(6, pop.size());
      const int counter_cands = 12;
      std::vector<thor::TeamPlan> cand_ops(counter_cands);
      for (int c = 0; c < counter_cands; ++c) {
        cand_ops[c] = thor::mutate_plan(base_st, enemy_team, opp_pool[c % opp_pool.size()], 42.0, 26.0, rng);
      }
      std::vector<double> cand_vals(counter_cands, 1e18);
      #pragma omp parallel for schedule(dynamic) if(threads > 1) num_threads(threads)
      for (int c = 0; c < counter_cands; ++c) {
        double sm = 0.0;
        for (int k = 0; k < check_n; ++k) sm += sim_score_fast(pop[k].plan, cand_ops[c]);
        cand_vals[c] = sm / check_n;
      }
      int best_c = 0;
      for (int c = 1; c < counter_cands; ++c) if (cand_vals[c] < cand_vals[best_c]) best_c = c;
      opp_pool.push_back(cand_ops[best_c]);
    }
  }

  // Build diverse root action set: neural greedy seed + top evolved elites (deduplicated)
  std::vector<thor::TeamPlan> root_my;
  auto plan_dist = [](const thor::TeamPlan& a, const thor::TeamPlan& b) {
    double d = 0.0;
    for (int i = 0; i < 3; ++i) {
      d += std::hypot(a.m[i].x - b.m[i].x, a.m[i].y - b.m[i].y);
      if (a.m[i].arma != b.m[i].arma) d += 35.0;
    }
    return d;
  };
  if (!my_seeds.empty()) root_my.push_back(my_seeds[0]);
  for (const auto& sp : pop) {
    if (static_cast<int>(root_my.size()) >= root_k) break;
    bool dup = false;
    for (const auto& ex : root_my) {
      if (plan_dist(sp.plan, ex) < 18.0) { dup = true; break; }
    }
    if (!dup) root_my.push_back(sp.plan);
  }
  if (static_cast<int>(root_my.size()) < std::min<int>(root_k, pop.size())) {
    for (const auto& sp : pop) {
      if (static_cast<int>(root_my.size()) >= root_k) break;
      root_my.push_back(sp.plan);
    }
  }
  std::vector<thor::TeamPlan> root_opp;
  for (const auto& op : opp_pool) {
    if (static_cast<int>(root_opp.size()) >= max_opp_root) break;
    bool dup = false;
    for (const auto& ex : root_opp) {
      if (plan_dist(op, ex) < 18.0) { dup = true; break; }
    }
    if (!dup) root_opp.push_back(op);
  }
  if (root_opp.empty() && !opp_pool.empty()) root_opp.push_back(opp_pool[0]);

  // Stage 2 (80%+ of budget): Growing-tree Simultaneous-Move MCTS with RM+ & Progressive Widening
  const double mcts_budget = std::max(10.0, budget_ms - elapsed_ms());
  thor::SmMctsConfig cfg;
  cfg.budget_ms = mcts_budget;
  cfg.as_value_blend = as_value_blend;
  cfg.max_depth = max_depth;
  cfg.threads = threads;
  cfg.seed = static_cast<uint32_t>(seed);

  auto res = thor::run_sm_mcts_rm_plus(
      base_st, team, root_my, root_opp, as_net, cfg,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); });

  const int out_k = static_cast<int>(res.plans.size());
  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, out_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, out_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);

  napi_value strat_ab, strat_ta;
  void* strat_data = nullptr;
  napi_create_arraybuffer(env, out_k * sizeof(double), &strat_data, &strat_ab);
  napi_create_typedarray(env, napi_float64_array, out_k, strat_ab, 0, &strat_ta);
  double* strat_out = static_cast<double*>(strat_data);

  napi_value q_ab, q_ta;
  void* q_data = nullptr;
  napi_create_arraybuffer(env, out_k * sizeof(double), &q_data, &q_ab);
  napi_create_typedarray(env, napi_float64_array, out_k, q_ab, 0, &q_ta);
  double* q_out = static_cast<double*>(q_data);

  napi_value vis_ab, vis_ta;
  void* vis_data = nullptr;
  napi_create_arraybuffer(env, out_k * sizeof(int32_t), &vis_data, &vis_ab);
  napi_create_typedarray(env, napi_int32_array, out_k, vis_ab, 0, &vis_ta);
  int32_t* vis_out = static_cast<int32_t*>(vis_data);

  for (int i = 0; i < out_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
    strat_out[i] = res.strategy[i];
    q_out[i] = res.q_values[i];
    vis_out[i] = res.visits[i];
  }

  napi_value v_k, v_sims, v_nodes, v_depth, v_as_evals;
  napi_create_int32(env, out_k, &v_k);
  napi_create_int32(env, res.total_sims, &v_sims);
  napi_create_int32(env, res.total_nodes, &v_nodes);
  napi_create_int32(env, res.max_depth_reached, &v_depth);
  napi_create_int32(env, res.as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "strategy", strat_ta);
  napi_set_named_property(env, out_obj, "qValues", q_ta);
  napi_set_named_property(env, out_obj, "visits", vis_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "totalSims", v_sims);
  napi_set_named_property(env, out_obj, "totalNodes", v_nodes);
  napi_set_named_property(env, out_obj, "maxDepth", v_depth);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

// testRmPlusMatrix(matrixF64, rows, cols, iters, seed) -> Float64Array(rows) average strategy
static napi_value napi_test_rm_plus_matrix(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  double* mat_ptr = nullptr; size_t mat_len = 0;
  int32_t rows = 0, cols = 0, iters = 20000, seed = 42;
  if (argc < 5 || !get_f64_ptr(env, args[0], &mat_ptr, &mat_len)) {
    napi_throw_type_error(env, nullptr, "Invalid args in testRmPlusMatrix");
    return nullptr;
  }
  napi_get_value_int32(env, args[1], &rows);
  napi_get_value_int32(env, args[2], &cols);
  napi_get_value_int32(env, args[3], &iters);
  napi_get_value_int32(env, args[4], &seed);

  std::vector<double> reg_r(rows, 0.0), strat_r(rows, 0.0), sig_r, prob_r;
  std::vector<double> reg_c(cols, 0.0), strat_c(cols, 0.0), sig_c, prob_c;
  thor::Rng rng(static_cast<uint32_t>(seed));

  auto sample_p = [&](const std::vector<double>& p) {
    double u = rng.next(), acc = 0.0;
    for (int i = 0; i < static_cast<int>(p.size()); ++i) {
      acc += p[i];
      if (u <= acc) return i;
    }
    return static_cast<int>(p.size()) - 1;
  };

  for (int t = 1; t <= iters; ++t) {
    const double gamma = std::max(0.04, 0.25 / std::sqrt(1.0 + 0.005 * t));
    thor::rm_plus_compute_strategy(reg_r, gamma, sig_r, prob_r);
    thor::rm_plus_compute_strategy(reg_c, gamma, sig_c, prob_c);
    const int i = sample_p(prob_r);
    const int j = sample_p(prob_c);
    const double v = mat_ptr[i * cols + j]; // assumed in [-1, 1]
    const double r_r = std::max(0.0, std::min(1.0, 0.5 * (v + 1.0)));
    const double r_c = 1.0 - r_r;
    thor::rm_plus_bandit_update(reg_r, strat_r, sig_r, prob_r, i, r_r, static_cast<double>(t));
    thor::rm_plus_bandit_update(reg_c, strat_c, sig_c, prob_c, j, r_c, static_cast<double>(t));
  }

  double sum = 0.0;
  for (double x : strat_r) sum += x;
  napi_value ab, ta;
  void* data = nullptr;
  napi_create_arraybuffer(env, rows * sizeof(double), &data, &ab);
  napi_create_typedarray(env, napi_float64_array, rows, ab, 0, &ta);
  double* out = static_cast<double*>(data);
  for (int i = 0; i < rows; ++i) out[i] = (sum > 1e-12) ? (strat_r[i] / sum) : (1.0 / rows);
  return ta;
}

// runSuperHybridAlphaStar(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                         asWeightsF32, asWeights2F32, ensBlend, asValueBlend, h2Weight, team, budgetMs, seed,
//                         popSize, topK, threads, flags)
static napi_value napi_run_super_hybrid_alphastar(napi_env env, napi_callback_info info) {
  size_t argc = 19;
  napi_value args[19];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr, *my_ptr, *opp_ptr, *w_ptr;
  size_t st_len, my_len, opp_len, w_len;
  int32_t* nn_sizes_ptr = nullptr; size_t nn_sizes_len = 0;
  float* nn_params_ptr = nullptr; size_t nn_params_len = 0;
  float* as_ptr = nullptr; size_t as_len = 0;
  float* as2_ptr = nullptr; size_t as2_len = 0;

  if (argc < 19 || !get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &as_ptr, &as_len) ||
      as_len < thor::AlphaStarNetCPP::EXPECTED_LEN) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSuperHybridAlphaStar");
    return nullptr;
  }

  thor::NnueNet nn{};
  double nn_blend = 0.0, ens_blend = 0.0, as_value_blend = 0.35, h2_weight = 0.32, budget_ms = 500.0;
  int32_t team = 1, seed = 1, pop_size = 28, top_k = 8, threads = 1, flags = 0;
  napi_get_value_double(env, args[6], &nn_blend);
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  thor::AlphaStarNetCPP as_net2{};
  if (get_f32_ptr(env, args[8], &as2_ptr, &as2_len) && as2_len >= thor::AlphaStarNetCPP::EXPECTED_LEN) {
    as_net2 = thor::AlphaStarNetCPP::from_weights(as2_ptr, as2_len);
  }
  napi_get_value_double(env, args[9], &ens_blend);
  napi_get_value_double(env, args[10], &as_value_blend);
  napi_get_value_double(env, args[11], &h2_weight);
  napi_get_value_int32(env, args[12], &team);
  napi_get_value_double(env, args[13], &budget_ms);
  napi_get_value_int32(env, args[14], &seed);
  napi_get_value_int32(env, args[15], &pop_size);
  napi_get_value_int32(env, args[16], &top_k);
  napi_get_value_int32(env, args[17], &threads);
  napi_get_value_int32(env, args[18], &flags);
  threads = std::max(1, std::min(16, threads));

  const thor::AlphaStarNetCPP as_net = thor::AlphaStarNetCPP::from_weights(as_ptr, as_len);
  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  auto res = thor::run_super_hybrid_search(
      base_st, team, my_seeds, opp_pool, as_net, as_net2, ens_blend,
      as_value_blend, h2_weight, budget_ms, seed, pop_size, top_k, threads, flags,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); },
      [&](const thor::State& s, int tm, const thor::TeamPlan& p, double sp, double sa, thor::Rng& r) {
        return thor::mutate_plan(s, tm, p, sp, sa, r);
      },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Rng& r) {
        return thor::crossover_plan(p1, p2, r);
      });

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);
  for (int i = 0; i < res.top_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
  }

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * res.top_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * res.top_m, mat_ab, 0, &mat_ta);
  std::memcpy(mat_data, res.matrix.data(), sizeof(double) * res.top_k * res.top_m);

  napi_value v_k, v_m, v_evals, v_as_evals;
  napi_create_int32(env, res.top_k, &v_k);
  napi_create_int32(env, res.top_m, &v_m);
  napi_create_int32(env, res.evals, &v_evals);
  napi_create_int32(env, res.as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

// v6Forward(stateF64, v6WeightsF32, v6CfgI32, team)
static napi_value napi_v6_forward(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 6) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v6Forward");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);

  const thor::V6NetCPP net = thor::V6NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V6NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  thor::V6NetCPP::Output out{};
  net.forward_state(st, team, out, true);

  napi_value obj;
  napi_create_object(env, &obj);
  auto mk_f32 = [&](const float* src, size_t n) {
    napi_value ab, ta;
    void* dst = nullptr;
    napi_create_arraybuffer(env, n * sizeof(float), &dst, &ab);
    napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta);
    std::memcpy(dst, src, n * sizeof(float));
    return ta;
  };
  napi_set_named_property(env, obj, "move_logits", mk_f32(out.move_logits, 3 * thor::V6NetCPP::MOVE_BINS));
  napi_set_named_property(env, obj, "tgt_logits", mk_f32(out.tgt_logits, 9));
  napi_set_named_property(env, obj, "wep_logits", mk_f32(out.wep_logits, 6));
  napi_set_named_property(env, obj, "aim_logits", mk_f32(out.aim_logits, 27));
  napi_set_named_property(env, obj, "own_h", mk_f32(out.own_h, 3 * net.d_model));
  napi_set_named_property(env, obj, "pooled", mk_f32(out.pooled, net.d_model));
  napi_value val_v;
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "value", val_v);

  napi_value oa, ea;
  napi_create_array_with_length(env, 3, &oa);
  napi_create_array_with_length(env, 3, &ea);
  for (int k = 0; k < 3; ++k) {
    napi_value b1, b2;
    napi_get_boolean(env, out.own_alive[k], &b1);
    napi_get_boolean(env, out.enemy_alive[k], &b2);
    napi_set_element(env, oa, k, b1);
    napi_set_element(env, ea, k, b2);
  }
  napi_set_named_property(env, obj, "own_alive", oa);
  napi_set_named_property(env, obj, "enemy_alive", ea);
  return obj;
}

// v6SampleK(stateF64, v6WeightsF32, v6CfgI32, team, k, temp, seed)
static napi_value napi_v6_sample_k(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value args[7];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1, k_samples = 4, seed = 1;
  double temp = 1.0;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 6) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v6SampleK");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);
  napi_get_value_int32(env, args[4], &k_samples);
  napi_get_value_double(env, args[5], &temp);
  napi_get_value_int32(env, args[6], &seed);
  k_samples = std::max(1, std::min(32, k_samples));

  const thor::V6NetCPP net = thor::V6NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V6NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  thor::V6NetCPP::Output out{};
  net.forward_state(st, team, out, true);

  thor::Rng rng(static_cast<uint32_t>(seed));
  static constexpr double TEMP_LADDER[5] = {0.0, 0.70, 1.05, 1.40, 1.75};

  napi_value plans_ab, plans_ta, acts_ab, acts_ta, pool_ab, pool_ta;
  void *plans_data = nullptr, *acts_data = nullptr, *pool_data = nullptr;
  napi_create_arraybuffer(env, k_samples * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, k_samples * 21, plans_ab, 0, &plans_ta);
  napi_create_arraybuffer(env, k_samples * 12 * sizeof(int32_t), &acts_data, &acts_ab);
  napi_create_typedarray(env, napi_int32_array, k_samples * 12, acts_ab, 0, &acts_ta);
  napi_create_arraybuffer(env, net.d_model * sizeof(float), &pool_data, &pool_ab);
  napi_create_typedarray(env, napi_float32_array, net.d_model, pool_ab, 0, &pool_ta);
  std::memcpy(pool_data, out.pooled, net.d_model * sizeof(float));

  double* plans_out = static_cast<double*>(plans_data);
  int32_t* acts_out = static_cast<int32_t*>(acts_data);
  for (int i = 0; i < k_samples; ++i) {
    const double t_eff = (i == 0) ? 0.0 : (temp * TEMP_LADDER[std::min(i, 4)]);
    int acts[3][4];
    net.sample_action_ar(out, t_eff, (t_eff > 1e-4) ? &rng : nullptr, acts);
    for (int s = 0; s < 3; ++s) {
      for (int c = 0; c < 4; ++c) acts_out[i * 12 + s * 4 + c] = acts[s][c];
    }
    const thor::TeamPlan tp = thor::V6NetCPP::actions_to_plan(st, team, acts);
    thor::pack_team_plan(tp, plans_out + i * 21);
  }

  napi_value obj, val_v;
  napi_create_object(env, &obj);
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "plans", plans_ta);
  napi_set_named_property(env, obj, "actions", acts_ta);
  napi_set_named_property(env, obj, "pooled", pool_ta);
  napi_set_named_property(env, obj, "value", val_v);
  return obj;
}

// v6PredictQMatrix(v6WeightsF32, v6CfgI32, pooledF32, myActionsI32, K, oppActionsI32, M)
static napi_value napi_v6_predict_q_matrix(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value args[7];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  float* pool_ptr = nullptr; size_t pool_len = 0;
  int32_t* my_ptr = nullptr; size_t my_len = 0;
  int32_t* opp_ptr = nullptr; size_t opp_len = 0;
  int32_t K = 0, M = 0;
  if (!get_f32_ptr(env, args[0], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[1], &cfg_ptr, &cfg_len) || cfg_len < 6 ||
      !get_f32_ptr(env, args[2], &pool_ptr, &pool_len) ||
      !get_i32_ptr(env, args[3], &my_ptr, &my_len) ||
      !get_i32_ptr(env, args[5], &opp_ptr, &opp_len)) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v6PredictQMatrix");
    return nullptr;
  }
  napi_get_value_int32(env, args[4], &K);
  napi_get_value_int32(env, args[6], &M);

  const thor::V6NetCPP net = thor::V6NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!net.enabled || K <= 0 || M <= 0 || pool_len < static_cast<size_t>(net.d_model) ||
      my_len < static_cast<size_t>(K * 12) || opp_len < static_cast<size_t>(M * 12)) {
    napi_throw_error(env, nullptr, "Invalid dimensions in v6PredictQMatrix");
    return nullptr;
  }

  napi_value q_ab, q_ta;
  void* q_data = nullptr;
  napi_create_arraybuffer(env, K * M * sizeof(float), &q_data, &q_ab);
  napi_create_typedarray(env, napi_float32_array, K * M, q_ab, 0, &q_ta);
  net.predict_q_matrix(pool_ptr, my_ptr, K, opp_ptr, M, static_cast<float*>(q_data));
  return q_ta;
}

// runSuperHybridV6(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                  v6WeightsF32, v6CfgI32, as2WeightsF32, ensBlend, asValueBlend, h2Weight,
//                  team, budgetMs, seed, popSize, topK, threads, flags)
static napi_value napi_run_super_hybrid_v6(napi_env env, napi_callback_info info) {
  size_t argc = 20;
  napi_value args[20];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr = nullptr, *my_ptr = nullptr, *opp_ptr = nullptr, *w_ptr = nullptr;
  size_t st_len = 0, my_len = 0, opp_len = 0, w_len = 0;
  int32_t *nn_sizes_ptr = nullptr, *cfg_ptr = nullptr;
  size_t nn_sizes_len = 0, cfg_len = 0;
  float *nn_params_ptr = nullptr, *v6_ptr = nullptr, *as2_ptr = nullptr;
  size_t nn_params_len = 0, v6_len = 0, as2_len = 0;
  double nn_blend = 0.0, ens_blend = 0.0, as_value_blend = 0.45, h2_weight = 0.32, budget_ms = 500.0;
  int32_t team = 1, seed = 1, pop_size = 28, top_k = 8, threads = 1, flags = 0;

  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &v6_ptr, &v6_len) ||
      !get_i32_ptr(env, args[8], &cfg_ptr, &cfg_len) || cfg_len < 6) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSuperHybridV6");
    return nullptr;
  }

  napi_get_value_double(env, args[6], &nn_blend);
  thor::NnueNet nn{};
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2 && nn_params_len > 0) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  thor::AlphaStarNetCPP as_net2{};
  if (get_f32_ptr(env, args[9], &as2_ptr, &as2_len) && as2_len >= thor::AlphaStarNetCPP::EXPECTED_LEN) {
    as_net2 = thor::AlphaStarNetCPP::from_weights(as2_ptr, as2_len);
  }
  napi_get_value_double(env, args[10], &ens_blend);
  napi_get_value_double(env, args[11], &as_value_blend);
  napi_get_value_double(env, args[12], &h2_weight);
  napi_get_value_int32(env, args[13], &team);
  napi_get_value_double(env, args[14], &budget_ms);
  napi_get_value_int32(env, args[15], &seed);
  napi_get_value_int32(env, args[16], &pop_size);
  napi_get_value_int32(env, args[17], &top_k);
  napi_get_value_int32(env, args[18], &threads);
  napi_get_value_int32(env, args[19], &flags);
  threads = std::max(1, std::min(16, threads));

  const thor::V6NetCPP v6_net = thor::V6NetCPP::from_weights(
      v6_ptr, v6_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], cfg_ptr[5]);
  if (!v6_net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V6NetCPP weights or config in runSuperHybridV6");
    return nullptr;
  }

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  auto res = thor::run_super_hybrid_search(
      base_st, team, my_seeds, opp_pool, v6_net, as_net2, ens_blend,
      as_value_blend, h2_weight, budget_ms, seed, pop_size, top_k, threads, flags,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); },
      [&](const thor::State& s, int tm, const thor::TeamPlan& p, double sp, double sa, thor::Rng& r) {
        return thor::mutate_plan(s, tm, p, sp, sa, r);
      },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Rng& r) {
        return thor::crossover_plan(p1, p2, r);
      });

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);
  for (int i = 0; i < res.top_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
  }

  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * res.top_m * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * res.top_m, mat_ab, 0, &mat_ta);
  std::memcpy(mat_data, res.matrix.data(), sizeof(double) * res.top_k * res.top_m);

  napi_value v_k, v_m, v_evals, v_as_evals;
  napi_create_int32(env, res.top_k, &v_k);
  napi_create_int32(env, res.top_m, &v_m);
  napi_create_int32(env, res.evals, &v_evals);
  napi_create_int32(env, res.as_evals, &v_as_evals);

  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", v_k);
  napi_set_named_property(env, out_obj, "topM", v_m);
  napi_set_named_property(env, out_obj, "evals", v_evals);
  napi_set_named_property(env, out_obj, "asEvals", v_as_evals);
  return out_obj;
}

static napi_value napi_set_fast_rollout_policy(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    thor::g_fast_policy.clear();
  } else {
    napi_valuetype vt;
    napi_typeof(env, argv[0], &vt);
    if (vt == napi_null || vt == napi_undefined) {
      thor::g_fast_policy.clear();
    } else {
      napi_typedarray_type t;
      size_t len = 0, byte_off = 0;
      void* data = nullptr;
      napi_value ab;
      if (napi_get_typedarray_info(env, argv[0], &t, &len, &data, &ab, &byte_off) == napi_ok &&
          t == napi_float32_array && len == thor::FastRolloutPolicyCpp::TOTAL_PARAMS) {
        thor::g_fast_policy.load(static_cast<const float*>(data), len);
      } else {
        thor::g_fast_policy.clear();
      }
    }
  }
  napi_value res;
  napi_get_boolean(env, thor::g_fast_policy.enabled, &res);
  return res;
}

static napi_value napi_set_stage2_nnue(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value argv[3];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  thor::g_stage2_nnue = thor::NnueNet();
  thor::g_stage2_blend = 0.0;
  if (argc >= 3) {
    napi_valuetype vt0, vt1;
    napi_typeof(env, argv[0], &vt0);
    napi_typeof(env, argv[1], &vt1);
    if (vt0 != napi_null && vt0 != napi_undefined && vt1 != napi_null && vt1 != napi_undefined) {
      napi_typedarray_type t0, t1;
      size_t len0 = 0, len1 = 0, off0 = 0, off1 = 0;
      void* d0 = nullptr;
      void* d1 = nullptr;
      napi_value ab0, ab1;
      double blend = 0.0;
      napi_get_value_double(env, argv[2], &blend);
      if (napi_get_typedarray_info(env, argv[0], &t0, &len0, &d0, &ab0, &off0) == napi_ok &&
          napi_get_typedarray_info(env, argv[1], &t1, &len1, &d1, &ab1, &off1) == napi_ok &&
          t0 == napi_int32_array && t1 == napi_float32_array && len0 >= 2 && len0 <= 5 && len1 > 0 && blend > 0.0) {
        const int32_t* s_ptr = static_cast<const int32_t*>(d0);
        const float* p_ptr = static_cast<const float*>(d1);
        thor::g_stage2_nnue_buf.assign(p_ptr, p_ptr + len1);
        thor::g_stage2_nnue.n_layers = static_cast<int>(len0) - 1;
        for (size_t k = 0; k < len0; ++k) thor::g_stage2_nnue.sizes[k] = s_ptr[k];
        thor::g_stage2_nnue.params = thor::g_stage2_nnue_buf.data();
        thor::g_stage2_nnue.total_params = static_cast<int>(len1);
        thor::g_stage2_nnue.blend = 1.0;
        thor::g_stage2_nnue.enabled = true;
        thor::g_stage2_blend = std::clamp(blend, 0.0, 1.0);
      }
    }
  }
  napi_value res;
  napi_get_boolean(env, thor::g_stage2_nnue.enabled && thor::g_stage2_blend > 0.0, &res);
  return res;
}

static napi_value napi_v7_forward(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value args[5];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 5) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v7Forward");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);

  float* h_prev_ptr = nullptr; size_t h_prev_len = 0;
  if (argc >= 5 && args[4] != nullptr) {
    get_f32_ptr(env, args[4], &h_prev_ptr, &h_prev_len);
  }

  const int v_bins = (cfg_len >= 6 && cfg_ptr[5] > 0) ? cfg_ptr[5] : 1;
  const bool v8_g = (cfg_len >= 7 && cfg_ptr[6] >= 1);
  const bool v9_r = (cfg_len >= 7 && cfg_ptr[6] >= 2);
  const bool v10_m = (cfg_len >= 7 && cfg_ptr[6] >= 3);
  const bool strat_m = (cfg_len >= 7 && cfg_ptr[6] >= 4);
  const thor::V7NetCPP net = thor::V7NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], v_bins, v8_g, v9_r, v10_m, strat_m);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V7NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  float obs[thor::V7NetCPP::MAX_OBS_FLAT];
  thor::V7NetCPP::encode_obs_v7(st, team, obs, net.v8_geom, net.v10_mode);
  thor::V7NetCPP::Output out{};
  const float* hp = (h_prev_ptr && static_cast<int>(h_prev_len) >= net.d_model) ? h_prev_ptr : nullptr;
  net.forward_obs(obs, out, true, hp);

  napi_value obj;
  napi_create_object(env, &obj);
  auto mk_f32 = [&](const float* src, size_t n) {
    napi_value ab, ta;
    void* dst = nullptr;
    napi_create_arraybuffer(env, n * sizeof(float), &dst, &ab);
    napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta);
    std::memcpy(dst, src, n * sizeof(float));
    return ta;
  };
  napi_set_named_property(env, obj, "obs", mk_f32(obs, thor::V7NetCPP::S * net.in_dim));
  napi_set_named_property(env, obj, "move_logits", mk_f32(out.move_logits, 3 * thor::V7NetCPP::MOVE_BINS));
  napi_set_named_property(env, obj, "tgt_logits", mk_f32(out.tgt_logits, 3 * thor::V7NetCPP::TGT_BINS));
  napi_set_named_property(env, obj, "lead_logits", mk_f32(out.lead_logits, 3 * thor::V7NetCPP::LEAD_BINS));
  napi_set_named_property(env, obj, "wep_logits", mk_f32(out.wep_logits, 3 * thor::V7NetCPP::WEP_BINS));
  napi_set_named_property(env, obj, "pooled", mk_f32(out.pooled, net.d_model));
  if (net.strat_mode) {
    napi_set_named_property(env, obj, "h_next", mk_f32(out.h_next, net.d_model));
  }
  napi_value val_v;
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "value", val_v);

  napi_value oa, ea;
  napi_create_array_with_length(env, 3, &oa);
  napi_create_array_with_length(env, 3, &ea);
  for (int k = 0; k < 3; ++k) {
    napi_value b1, b2;
    napi_get_boolean(env, out.own_alive[k], &b1);
    napi_get_boolean(env, out.enemy_alive[k], &b2);
    napi_set_element(env, oa, k, b1);
    napi_set_element(env, ea, k, b2);
  }
  napi_set_named_property(env, obj, "own_alive", oa);
  napi_set_named_property(env, obj, "enemy_alive", ea);
  return obj;
}

// v7SampleK(stateF64, v7WeightsF32, v7CfgI32, team, k, temp, seed[, hPrevF32])
static napi_value napi_v7_sample_k(napi_env env, napi_callback_info info) {
  size_t argc = 8;
  napi_value args[8];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double* st_ptr = nullptr; size_t st_len = 0;
  float* w_ptr = nullptr; size_t w_len = 0;
  int32_t* cfg_ptr = nullptr; size_t cfg_len = 0;
  int32_t team = 1, k_samples = 4, seed = 1;
  double temp = 1.0;
  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f32_ptr(env, args[1], &w_ptr, &w_len) ||
      !get_i32_ptr(env, args[2], &cfg_ptr, &cfg_len) || cfg_len < 5) {
    napi_throw_type_error(env, nullptr, "Invalid arguments in v7SampleK");
    return nullptr;
  }
  napi_get_value_int32(env, args[3], &team);
  napi_get_value_int32(env, args[4], &k_samples);
  napi_get_value_double(env, args[5], &temp);
  napi_get_value_int32(env, args[6], &seed);
  k_samples = std::max(1, std::min(32, k_samples));

  float* h_prev_ptr = nullptr; size_t h_prev_len = 0;
  if (argc >= 8 && args[7] != nullptr) {
    get_f32_ptr(env, args[7], &h_prev_ptr, &h_prev_len);
  }

  const int v_bins = (cfg_len >= 6 && cfg_ptr[5] > 0) ? cfg_ptr[5] : 1;
  const bool v8_g = (cfg_len >= 7 && cfg_ptr[6] >= 1);
  const bool v9_r = (cfg_len >= 7 && cfg_ptr[6] >= 2);
  const bool v10_m = (cfg_len >= 7 && cfg_ptr[6] >= 3);
  const bool strat_m = (cfg_len >= 7 && cfg_ptr[6] >= 4);
  const thor::V7NetCPP net = thor::V7NetCPP::from_weights(
      w_ptr, w_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], v_bins, v8_g, v9_r, v10_m, strat_m);
  if (!net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V7NetCPP weights or config");
    return nullptr;
  }
  const thor::State st = thor::unpack_state(st_ptr, st_len);
  thor::V7NetCPP::Output out{};
  const float* hp = (h_prev_ptr && static_cast<int>(h_prev_len) >= net.d_model) ? h_prev_ptr : nullptr;
  net.forward_state(st, team, out, false, hp);

  thor::Rng rng(static_cast<uint32_t>(seed));
  static constexpr double TEMP_LADDER[5] = {0.0, 0.70, 1.05, 1.40, 1.75};

  napi_value plans_ab, plans_ta, acts_ab, acts_ta;
  void *plans_data = nullptr, *acts_data = nullptr;
  napi_create_arraybuffer(env, k_samples * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, k_samples * 21, plans_ab, 0, &plans_ta);
  napi_create_arraybuffer(env, k_samples * 12 * sizeof(int32_t), &acts_data, &acts_ab);
  napi_create_typedarray(env, napi_int32_array, k_samples * 12, acts_ab, 0, &acts_ta);

  double* plans_out = static_cast<double*>(plans_data);
  int32_t* acts_out = static_cast<int32_t*>(acts_data);
  for (int i = 0; i < k_samples; ++i) {
    const double t_eff = (i == 0) ? 0.0 : (temp * TEMP_LADDER[std::min(i, 4)]);
    int acts[3][4];
    net.sample_action_ar(out, t_eff, (t_eff > 1e-4) ? &rng : nullptr, acts);
    for (int s = 0; s < 3; ++s) {
      for (int c = 0; c < 4; ++c) acts_out[i * 12 + s * 4 + c] = acts[s][c];
    }
    const thor::TeamPlan tp = thor::V7NetCPP::actions_to_plan(st, team, acts, net.v8_geom);
    thor::pack_team_plan(tp, plans_out + i * 21);
  }

  napi_value obj, val_v;
  napi_create_object(env, &obj);
  napi_create_double(env, static_cast<double>(out.value), &val_v);
  napi_set_named_property(env, obj, "plans", plans_ta);
  napi_set_named_property(env, obj, "actions", acts_ta);
  napi_set_named_property(env, obj, "value", val_v);
  if (net.strat_mode) {
    napi_value hab, hta;
    void* hdst = nullptr;
    napi_create_arraybuffer(env, net.d_model * sizeof(float), &hdst, &hab);
    napi_create_typedarray(env, napi_float32_array, net.d_model, hab, 0, &hta);
    std::memcpy(hdst, out.h_next, net.d_model * sizeof(float));
    napi_set_named_property(env, obj, "h_next", hta);
  }
  return obj;
}

// runSuperHybridV7(stateF64, seedsMyF64, seedsOppF64, weightsF64, nnSizesI32, nnParamsF32, nnBlend,
//                  v7WeightsF32, v7CfgI32, as2WeightsF32, ensBlend, asValueBlend, h2Weight,
//                  team, budgetMs, seed, popSize, topK, threads, flags)
static napi_value napi_run_super_hybrid_v7(napi_env env, napi_callback_info info) {
  size_t argc = 20;
  napi_value args[20];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  double *st_ptr = nullptr, *my_ptr = nullptr, *opp_ptr = nullptr, *w_ptr = nullptr;
  size_t st_len = 0, my_len = 0, opp_len = 0, w_len = 0;
  int32_t *nn_sizes_ptr = nullptr, *cfg_ptr = nullptr;
  size_t nn_sizes_len = 0, cfg_len = 0;
  float *nn_params_ptr = nullptr, *v7_ptr = nullptr, *as2_ptr = nullptr;
  size_t nn_params_len = 0, v7_len = 0, as2_len = 0;
  double nn_blend = 0.0, ens_blend = 0.0, as_value_blend = 0.45, h2_weight = 0.32, budget_ms = 500.0;
  int32_t team = 1, seed = 1, pop_size = 28, top_k = 8, threads = 1, flags = 0;

  if (!get_f64_ptr(env, args[0], &st_ptr, &st_len) ||
      !get_f64_ptr(env, args[1], &my_ptr, &my_len) ||
      !get_f64_ptr(env, args[2], &opp_ptr, &opp_len) ||
      !get_f64_ptr(env, args[3], &w_ptr, &w_len) ||
      !get_f32_ptr(env, args[7], &v7_ptr, &v7_len) ||
      !get_i32_ptr(env, args[8], &cfg_ptr, &cfg_len) || cfg_len < 5) {
    napi_throw_type_error(env, nullptr, "Invalid buffers in runSuperHybridV7");
    return nullptr;
  }

  napi_get_value_double(env, args[6], &nn_blend);
  thor::NnueNet nn{};
  if (nn_blend > 0.0 && get_i32_ptr(env, args[4], &nn_sizes_ptr, &nn_sizes_len) &&
      get_f32_ptr(env, args[5], &nn_params_ptr, &nn_params_len) && nn_sizes_len >= 2 && nn_params_len > 0) {
    nn.enabled = true;
    nn.n_layers = static_cast<int>(nn_sizes_len) - 1;
    for (size_t i = 0; i < nn_sizes_len && i < 5; ++i) nn.sizes[i] = nn_sizes_ptr[i];
    nn.params = nn_params_ptr;
    nn.total_params = static_cast<int>(nn_params_len);
    nn.blend = nn_blend;
  }

  thor::AlphaStarNetCPP as_net2{};
  if (get_f32_ptr(env, args[9], &as2_ptr, &as2_len) && as2_len >= thor::AlphaStarNetCPP::EXPECTED_LEN) {
    as_net2 = thor::AlphaStarNetCPP::from_weights(as2_ptr, as2_len);
  }
  napi_get_value_double(env, args[10], &ens_blend);
  napi_get_value_double(env, args[11], &as_value_blend);
  napi_get_value_double(env, args[12], &h2_weight);
  napi_get_value_int32(env, args[13], &team);
  napi_get_value_double(env, args[14], &budget_ms);
  napi_get_value_int32(env, args[15], &seed);
  napi_get_value_int32(env, args[16], &pop_size);
  napi_get_value_int32(env, args[17], &top_k);
  napi_get_value_int32(env, args[18], &threads);
  napi_get_value_int32(env, args[19], &flags);
  threads = std::max(1, std::min(16, threads));

  const int v_bins = (cfg_len >= 6 && cfg_ptr[5] > 0) ? cfg_ptr[5] : 1;
  const bool v8_g = (cfg_len >= 7 && cfg_ptr[6] >= 1);
  const bool v9_r = (cfg_len >= 7 && cfg_ptr[6] >= 2);
  const bool v10_m = (cfg_len >= 7 && cfg_ptr[6] >= 3);
  const bool strat_m = (cfg_len >= 7 && cfg_ptr[6] >= 4);
  const thor::V7NetCPP v7_net = thor::V7NetCPP::from_weights(
      v7_ptr, v7_len, cfg_ptr[0], cfg_ptr[1], cfg_ptr[2], cfg_ptr[3], cfg_ptr[4], v_bins, v8_g, v9_r, v10_m, strat_m);
  if (!v7_net.enabled) {
    napi_throw_error(env, nullptr, "Invalid V7NetCPP weights or config in runSuperHybridV7");
    return nullptr;
  }

  const int enemy_team = (team == 1) ? 2 : 1;
  const thor::State base_st = thor::unpack_state(st_ptr, st_len);
  const thor::EvalWeights w = {
    w_ptr[0], w_ptr[1], w_ptr[2], w_ptr[3], w_ptr[4],
    w_ptr[5], w_ptr[6], w_ptr[7], w_ptr[8], w_ptr[9]
  };

  const int n_my_seeds = static_cast<int>(my_len / 21);
  const int n_opp_seeds = static_cast<int>(opp_len / 21);
  std::vector<thor::TeamPlan> my_seeds, opp_pool;
  for (int i = 0; i < n_my_seeds; ++i) {
    auto p = thor::unpack_team_plan(my_ptr + i * 21, team);
    thor::sanitize_team_plan(base_st, team, p);
    my_seeds.push_back(p);
  }
  for (int i = 0; i < n_opp_seeds; ++i) {
    auto p = thor::unpack_team_plan(opp_ptr + i * 21, enemy_team);
    thor::sanitize_team_plan(base_st, enemy_team, p);
    opp_pool.push_back(p);
  }

  auto res = thor::run_super_hybrid_search(
      base_st, team, my_seeds, opp_pool, v7_net, as_net2, ens_blend,
      as_value_blend, h2_weight, budget_ms, seed, pop_size, top_k, threads, flags,
      [&](const thor::State& s) { return thor::evaluate_state_cpp(s, team, w, nn); },
      [&](thor::State& s, const thor::Move combined[7]) { thor::resolve_turn(s, combined); },
      [&](const thor::State& s, int tm, thor::TeamPlan& p) { thor::sanitize_team_plan(s, tm, p); },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Move out[7]) { thor::combine_moves(p1, p2, out); },
      [&](const thor::State& s, int tm, const thor::TeamPlan& p, double sp, double sa, thor::Rng& r) {
        return thor::mutate_plan(s, tm, p, sp, sa, r);
      },
      [&](const thor::TeamPlan& p1, const thor::TeamPlan& p2, thor::Rng& r) {
        return thor::crossover_plan(p1, p2, r);
      });

  napi_value out_obj;
  napi_create_object(env, &out_obj);

  napi_value plans_ab, plans_ta;
  void* plans_data = nullptr;
  napi_create_arraybuffer(env, res.top_k * 21 * sizeof(double), &plans_data, &plans_ab);
  napi_create_typedarray(env, napi_float64_array, res.top_k * 21, plans_ab, 0, &plans_ta);
  double* plans_out = static_cast<double*>(plans_data);
  for (int i = 0; i < res.top_k; ++i) {
    thor::pack_team_plan(res.plans[i], plans_out + i * 21);
  }

  const size_t mat_len = static_cast<size_t>(res.top_k * res.top_m);
  napi_value mat_ab, mat_ta;
  void* mat_data = nullptr;
  napi_create_arraybuffer(env, mat_len * sizeof(double), &mat_data, &mat_ab);
  napi_create_typedarray(env, napi_float64_array, mat_len, mat_ab, 0, &mat_ta);
  std::memcpy(mat_data, res.matrix.data(), mat_len * sizeof(double));

  napi_value tk_v, tm_v, ev_v, asev_v;
  napi_create_int32(env, res.top_k, &tk_v);
  napi_create_int32(env, res.top_m, &tm_v);
  napi_create_int32(env, res.evals, &ev_v);
  napi_create_int32(env, res.as_evals, &asev_v);
  napi_set_named_property(env, out_obj, "plans", plans_ta);
  napi_set_named_property(env, out_obj, "matrix", mat_ta);
  napi_set_named_property(env, out_obj, "topK", tk_v);
  napi_set_named_property(env, out_obj, "topM", tm_v);
  napi_set_named_property(env, out_obj, "evals", ev_v);
  napi_set_named_property(env, out_obj, "asEvals", asev_v);
  return out_obj;
}

static napi_value napi_lab(napi_env env, napi_callback_info info) {
  size_t argc = 1; napi_value a[1]; napi_get_cb_info(env, info, &argc, a, nullptr, nullptr);
  double* p=nullptr; size_t l=0;
  if (argc>=1 && get_f64_ptr(env,a[0],&p,&l)) for (size_t i=0;i<l && i<16;++i) thor::g_lab.v[i]=p[i];
  const thor::LabStats& s=thor::g_ls;
  double d[14]={s.waves,s.do_adds,s.s1_ms,s.opp0,s.cells,s.c2a_nn,s.h2_done,s.h2_plan,s.total_ms,s.s1_evals,s.term_cells,s.s2a_ms,0,0};
  napi_value ab,ta; void* q; napi_create_arraybuffer(env,sizeof(d),&q,&ab); std::memcpy(q,d,sizeof(d));
  napi_create_typedarray(env,napi_float64_array,14,ab,0,&ta); return ta;
}
static napi_value Init(napi_env env, napi_value exports) {
  { napi_value f; napi_create_function(env,"lab",NAPI_AUTO_LENGTH,napi_lab,nullptr,&f); napi_set_named_property(env,exports,"lab",f); }
  napi_property_descriptor props[] = {
    {"simulateTurn", nullptr, napi_simulate_turn, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runDoubleOracle", nullptr, napi_run_double_oracle, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runDoubleOracleH2", nullptr, napi_run_double_oracle_h2, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runDoubleOracleAlphaStar", nullptr, napi_run_double_oracle_alphastar, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSuperHybridAlphaStar", nullptr, napi_run_super_hybrid_alphastar, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSuperHybridV6", nullptr, napi_run_super_hybrid_v6, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSuperHybridV7", nullptr, napi_run_super_hybrid_v7, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSmMctsAlphaStar", nullptr, napi_run_sm_mcts_alphastar, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"testRmPlusMatrix", nullptr, napi_test_rm_plus_matrix, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"alphastarForward", nullptr, napi_alphastar_forward, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v6Forward", nullptr, napi_v6_forward, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v6SampleK", nullptr, napi_v6_sample_k, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v6PredictQMatrix", nullptr, napi_v6_predict_q_matrix, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v7Forward", nullptr, napi_v7_forward, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"v7SampleK", nullptr, napi_v7_sample_k, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"evalMatrix", nullptr, napi_eval_matrix, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runSmMcts", nullptr, napi_run_sm_mcts, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setFastRolloutPolicy", nullptr, napi_set_fast_rollout_policy, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setStage2Nnue", nullptr, napi_set_stage2_nnue, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(props) / sizeof(props[0]), props);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
