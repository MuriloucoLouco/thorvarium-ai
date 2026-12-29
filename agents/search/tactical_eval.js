'use strict';

const {
  ARENA,
  WEAPONS,
  GRENADE_RADIUS,
  EMP_RADIUS,
  AUTODESTRUCT_RADIUS,
  segment_hits_asteroid,
  generate_scenario,
  clamp,
  flash_rotation_deg,
} = require('../../engine/js/index.js');

// Pesos padrão parametrizáveis (otimizáveis via CMA-ES / ES na Fase 2)
const DEFAULT_WEIGHTS = Object.freeze({
  hp_own: 1.0,
  hp_enemy: 1.15,
  alive_bonus: 280.0,
  low_hp_enemy_bonus: 140.0,
  disabled_enemy_bonus: 170.0,
  disabled_own_penalty: 190.0,
  cloak_ready_bonus: 45.0,
  center_control: 0.08,
  aoe_spread_penalty: 1.8,
  hazard_penalty: 2.2,
  lead_factor: 0.55,
  strafe_dist_ratio: 0.72,
  kite_dist_ratio: 0.85,
  rush_dist_ratio: 0.92,
  shield_hp_threshold: 0.55,
  autodestruct_hp_threshold: 0.30,
});

// Composições competitivas de alta sinergia para os motores de busca
const STRONG_LOADOUTS = Object.freeze([
  [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.TORPEDO },
  ],
  [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.SHIELD },
  ],
  [
    { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 5, arma1: WEAPONS.SHIELD, arma2: WEAPONS.TORPEDO },
  ],
]);

function choose_competitive_loadout({ equipe, rng }) {
  const raca = rng() < 0.5 ? 1 : 2;
  const cenario = equipe === 2 ? [0, 0, 1, 2][Math.floor(rng() * 4)] : 0;
  const scenario = generate_scenario(cenario, rng);
  const template = STRONG_LOADOUTS[Math.floor(rng() * STRONG_LOADOUTS.length)];
  return {
    equipe,
    raca,
    scenario,
    ships: template.map((s) => ({ ...s })),
  };
}

function dist(ax, ay, bx, by) {
  return Math.hypot(bx - ax, by - ay);
}

/**
 * Avaliador tático de estado sob a perspectiva de `team`.
 * Retorna valor contínuo (positivo = vantagem para `team`, negativo = desvantagem).
 */
function evaluate_state(eng, team, weights = DEFAULT_WEIGHTS) {
  const w = weights || DEFAULT_WEIGHTS;
  const win_tag = team === 1 ? 'team1' : 'team2';
  const lose_tag = team === 1 ? 'team2' : 'team1';

  if (eng.outcome === win_tag) return 10000 - eng.round * 20;
  if (eng.outcome === lose_tag) return -10000 + eng.round * 20;
  if (eng.outcome === 'draw') return 0;

  let score = 0;
  const own = [];
  const enemies = [];
  const cx = ARENA.min_x + ARENA.width * 0.5;
  const cy = ARENA.min_y + ARENA.height * 0.5;

  for (const s of eng.ships.values()) {
    if (!s.alive) continue;
    if (s.team === team) {
      own.push(s);
    } else {
      enemies.push(s);
    }
  }

  if (own.length === 0 && enemies.length === 0) return 0;
  if (enemies.length === 0) return 10000 - eng.round * 20;
  if (own.length === 0) return -10000 + eng.round * 20;

  const enemy_has_aoe = enemies.some(
    (e) =>
      e.arma1 === WEAPONS.GRENADE ||
      e.arma2 === WEAPONS.GRENADE ||
      e.arma1 === WEAPONS.EMP ||
      e.arma2 === WEAPONS.EMP
  );

  for (const s of own) {
    score += s.hp * w.hp_own + w.alive_bonus;
    if (s.disabled) score -= w.disabled_own_penalty;
    if (s.can_cloak && (s.arma1 === WEAPONS.CLOAK || s.arma2 === WEAPONS.CLOAK)) {
      score += w.cloak_ready_bonus;
    }
    const d_center = dist(s.x, s.y, cx, cy);
    score -= d_center * w.center_control;

    if (eng.scenario && eng.scenario.cenario === 1) {
      for (const ast of eng.scenario.asteroids) {
        const d = dist(s.x, s.y, ast.x + ARENA.cx0, ast.y + ARENA.cy0);
        if (d < 65) score -= (65 - d) * w.hazard_penalty;
      }
    }
    if (eng.scenario && eng.scenario.cenario === 2 && eng.scenario.black_hole) {
      const d = dist(s.x, s.y, eng.scenario.black_hole.x + ARENA.cx0, eng.scenario.black_hole.y + ARENA.cy0);
      if (d < 80) score -= (80 - d) * w.hazard_penalty;
    }
  }

  // Penalidade por aglomeração aliada (evita colisão e dano múltiplo de granada/EMP)
  const min_spread = enemy_has_aoe ? GRENADE_RADIUS + 18 : 55;
  for (let i = 0; i < own.length; i += 1) {
    for (let j = i + 1; j < own.length; j += 1) {
      const d = dist(own[i].x, own[i].y, own[j].x, own[j].y);
      if (d < min_spread) {
        score -= (min_spread - d) * w.aoe_spread_penalty;
      }
    }
  }

  for (const e of enemies) {
    score -= e.hp * w.hp_enemy + w.alive_bonus;
    if (e.disabled) score += w.disabled_enemy_bonus;
    if (e.hp <= 220) score += w.low_hp_enemy_bonus;
  }

  return score;
}

function is_safe_point(ship, x, y, scenario, planned) {
  if (x < ARENA.min_x + 16 || x > ARENA.max_x - 16) return false;
  if (y < ARENA.min_y + 16 || y > ARENA.max_y - 16) return false;
  if (scenario && scenario.cenario === 1) {
    if (segment_hits_asteroid(ship.x, ship.y, x, y, scenario, 8)) return false;
    for (const ast of scenario.asteroids) {
      if (dist(x, y, ast.x + ARENA.cx0, ast.y + ARENA.cy0) < 58) return false;
    }
  }
  if (scenario && scenario.cenario === 2 && scenario.black_hole) {
    if (dist(x, y, scenario.black_hole.x + ARENA.cx0, scenario.black_hole.y + ARENA.cy0) < 70) {
      return false;
    }
  }
  for (const p of planned) {
    if (dist(x, y, p.x, p.y) < 48) return false;
  }
  return true;
}

function pick_safe_destination(ship, angle, step_ratio, scenario, planned) {
  const step = ship.speed * clamp(step_ratio, 0.1, 0.96);
  const offsets = [0, 0.45, -0.45, 0.95, -0.95, 1.5, -1.5, Math.PI];
  for (const off of offsets) {
    const a = angle + off;
    const x = clamp(Math.round(ship.x + Math.cos(a) * step), ARENA.min_x + 20, ARENA.max_x - 20);
    const y = clamp(Math.round(ship.y + Math.sin(a) * step), ARENA.min_y + 20, ARENA.max_y - 20);
    if (is_safe_point(ship, x, y, scenario, planned)) {
      return { x, y };
    }
  }
  const x = clamp(Math.round(ship.x + Math.cos(angle) * step * 0.4), ARENA.min_x + 20, ARENA.max_x - 20);
  const y = clamp(Math.round(ship.y + Math.sin(angle) * step * 0.4), ARENA.min_y + 20, ARENA.max_y - 20);
  return { x, y };
}

function predict_enemy_pos(enemy, lead_factor) {
  const vx = (enemy.x - enemy.prev_x) * lead_factor;
  const vy = (enemy.y - enemy.prev_y) * lead_factor;
  return {
    tx: clamp(Math.round(enemy.x + vx), ARENA.min_x, ARENA.max_x),
    ty: clamp(Math.round(enemy.y + vy), ARENA.min_y, ARENA.max_y),
  };
}

function choose_weapon_for_mode(ship, dest, target, enemies, scenario, mode, w) {
  const has = (id) => ship.arma1 === id || ship.arma2 === id;
  if (!target) return { arma: WEAPONS.NONE, tx: dest.x, ty: dest.y };

  const pred = predict_enemy_pos(target, mode === 'static_aim' ? 0 : w.lead_factor);
  const d_target = dist(dest.x, dest.y, pred.tx, pred.ty);
  // Torpedos nascem na posição inicial (ship.x, ship.y) antes do movimento
  const torp_blocked =
    scenario && scenario.cenario === 1 && segment_hits_asteroid(ship.x, ship.y, pred.tx, pred.ty, scenario, 6);
  const laser_blocked =
    scenario && scenario.cenario === 1 && segment_hits_asteroid(dest.x, dest.y, pred.tx, pred.ty, scenario, 4);

  // Autodestruição se crítica e perto de inimigo
  if (has(WEAPONS.AUTODESTRUCT) && ship.hp <= ship.max_hp * w.autodestruct_hp_threshold) {
    const near_enemy = enemies.some((e) => dist(dest.x, dest.y, e.x, e.y) <= AUTODESTRUCT_RADIUS);
    if (near_enemy) return { arma: WEAPONS.AUTODESTRUCT, tx: pred.tx, ty: pred.ty };
  }

  // Modo defensivo: prioriza Shield ou Cloak
  if (mode === 'defensive') {
    if (has(WEAPONS.SHIELD) && ship.hp <= ship.max_hp * w.shield_hp_threshold) {
      return { arma: WEAPONS.SHIELD, tx: pred.tx, ty: pred.ty };
    }
    if (has(WEAPONS.CLOAK) && ship.can_cloak) {
      return { arma: WEAPONS.CLOAK, tx: pred.tx, ty: pred.ty };
    }
  }

  // EMP se perto de QUALQUER inimigo não desabilitado (especialmente alvos lentos)
  if (has(WEAPONS.EMP)) {
    const emp_hit = enemies.some((e) => !e.disabled && dist(dest.x, dest.y, e.x, e.y) <= EMP_RADIUS + 24);
    if (emp_hit || (!target.disabled && d_target <= EMP_RADIUS + 35)) {
      return { arma: WEAPONS.EMP, tx: pred.tx, ty: pred.ty };
    }
  }

  // Granada atravessa asteroides e pune alvos agrupados ou lentos
  if (has(WEAPONS.GRENADE)) {
    const cluster = enemies.filter((e) => dist(pred.tx, pred.ty, e.x, e.y) <= GRENADE_RADIUS).length;
    if (torp_blocked || cluster >= 2 || mode === 'grenade_focus' || (scenario && scenario.cenario === 1 && target.speed <= 180)) {
      return { arma: WEAPONS.GRENADE, tx: pred.tx, ty: pred.ty };
    }
  }

  // Ordem ofensiva padrão: Torpedo (se linha limpa) > Granada > Triple > Laser
  if (!torp_blocked && has(WEAPONS.TORPEDO)) return { arma: WEAPONS.TORPEDO, tx: pred.tx, ty: pred.ty };
  if (has(WEAPONS.GRENADE)) return { arma: WEAPONS.GRENADE, tx: pred.tx, ty: pred.ty };
  if (!torp_blocked && has(WEAPONS.TRIPLE_TORPEDO)) return { arma: WEAPONS.TRIPLE_TORPEDO, tx: pred.tx, ty: pred.ty };
  if (!laser_blocked && has(WEAPONS.LASER)) return { arma: WEAPONS.LASER, tx: pred.tx, ty: pred.ty };
  if (has(WEAPONS.LASER)) return { arma: WEAPONS.LASER, tx: pred.tx, ty: pred.ty };
  if (has(WEAPONS.SHIELD)) return { arma: WEAPONS.SHIELD, tx: pred.tx, ty: pred.ty };
  if (has(WEAPONS.CLOAK) && ship.can_cloak) return { arma: WEAPONS.CLOAK, tx: pred.tx, ty: pred.ty };

  return { arma: ship.arma1 || WEAPONS.NONE, tx: pred.tx, ty: pred.ty };
}

/**
 * Gera K planos táticos coordenados e distintos para a equipe `team`.
 */
function generate_candidates(eng, team, K = 8, rng = Math.random, weights = DEFAULT_WEIGHTS) {
  const w = weights || DEFAULT_WEIGHTS;
  const my_ships = eng.get_team_ships(team, true);
  const enemies = eng.get_enemy_ships(team, true);

  if (my_ships.length === 0) return [[]];

  const sorted_enemies = [...enemies].sort((a, b) => a.hp - b.hp);
  const primary = sorted_enemies[0] || null;
  const secondary = sorted_enemies[1] || primary;

  const archetypes = [
    { name: 'focus_strafe_left', target_pick: 'primary', strafe: 1.15, step: w.strafe_dist_ratio, mode: 'offense' },
    { name: 'focus_strafe_right', target_pick: 'primary', strafe: -1.15, step: w.strafe_dist_ratio, mode: 'offense' },
    { name: 'defensive_kite', target_pick: 'primary', strafe: Math.PI, step: w.kite_dist_ratio, mode: 'defensive' },
    { name: 'rush_emp_grenade', target_pick: 'closest', strafe: 0.0, step: w.rush_dist_ratio, mode: 'emp_rush' },
    { name: 'grenade_evade_left', target_pick: 'primary', strafe: 1.55, step: 0.94, mode: 'grenade_focus' },
    { name: 'secondary_switch', target_pick: 'secondary', strafe: 0.9, step: w.strafe_dist_ratio, mode: 'offense' },
    { name: 'static_aim_evade', target_pick: 'primary', strafe: -1.45, step: w.kite_dist_ratio, mode: 'static_aim' },
  ];

  const plans = [];
  for (let k = 0; k < K; k += 1) {
    const arch =
      k < archetypes.length
        ? archetypes[k]
        : {
            name: `perturbed_${k}`,
            target_pick: k % 2 === 0 ? 'primary' : 'secondary',
            strafe: (rng() - 0.5) * Math.PI * 2,
            step: 0.35 + rng() * 0.58,
            mode: k % 3 === 0 ? 'defensive' : 'offense',
          };

    const planned = [];
    const moves = my_ships.map((ship) => {
      if (ship.disabled) {
        planned.push({ x: ship.x, y: ship.y });
        return {
          ship_id: ship.id,
          x: Math.round(ship.x),
          y: Math.round(ship.y),
          rotation: Math.round(ship.rotation),
          arma: WEAPONS.NONE,
          tx: Math.round(ship.x),
          ty: Math.round(ship.y),
        };
      }

      let target = primary;
      if (arch.target_pick === 'secondary') target = secondary;
      else if (arch.target_pick === 'closest' && enemies.length > 0) {
        target = [...enemies].sort((a, b) => dist(ship.x, ship.y, a.x, a.y) - dist(ship.x, ship.y, b.x, b.y))[0];
      }

      const base_angle = target ? Math.atan2(target.y - ship.y, target.x - ship.x) : rng() * Math.PI * 2;
      let dest;
      const has_emp = ship.arma1 === WEAPONS.EMP || ship.arma2 === WEAPONS.EMP;
      if (arch.mode === 'emp_rush' && has_emp && target && !target.disabled) {
        const d_to_t = dist(ship.x, ship.y, target.x, target.y);
        const emp_step = clamp(Math.max(0, d_to_t - 32) / Math.max(1, ship.speed), 0.12, 0.96);
        dest = pick_safe_destination(ship, base_angle, emp_step, eng.scenario, planned);
      } else {
        dest = pick_safe_destination(ship, base_angle + arch.strafe, arch.step, eng.scenario, planned);
      }
      planned.push(dest);

      const { arma, tx, ty } = choose_weapon_for_mode(
        ship,
        dest,
        target,
        enemies,
        eng.scenario,
        arch.mode,
        w
      );

      return {
        ship_id: ship.id,
        x: dest.x,
        y: dest.y,
        rotation: Math.round(flash_rotation_deg(tx - dest.x, ty - dest.y)),
        arma,
        tx,
        ty,
      };
    });

    plans.push(moves);
  }

  return plans;
}

/**
 * Resolve Equilíbrio de Nash misto em jogo soma-zero M x N via Regret Matching.
 * Retorna { row_strategy, col_strategy, value }.
 */
function solve_nash_regret_matching(matrix, iterations = 200, { use_cfr_plus = false } = {}) {
  const M = matrix.length;
  const N = M > 0 ? matrix[0].length : 0;
  if (M === 0 || N === 0) {
    return { row_strategy: [], col_strategy: [], value: 0 };
  }
  if (M === 1) {
    return { row_strategy: [1], col_strategy: Array(N).fill(1 / N), value: Math.min(...matrix[0]) };
  }

  const row_regret = new Float64Array(M);
  const col_regret = new Float64Array(N);
  const row_sum = new Float64Array(M);
  const col_sum = new Float64Array(N);
  const p = new Float64Array(M);
  const q = new Float64Array(N);

  let w_total = 0;
  for (let iter = 0; iter < iterations; iter += 1) {
    let r_pos = 0;
    for (let i = 0; i < M; i += 1) {
      p[i] = row_regret[i] > 0 ? row_regret[i] : 0;
      r_pos += p[i];
    }
    if (r_pos > 0) {
      for (let i = 0; i < M; i += 1) p[i] /= r_pos;
    } else {
      for (let i = 0; i < M; i += 1) p[i] = 1 / M;
    }

    let c_pos = 0;
    for (let j = 0; j < N; j += 1) {
      q[j] = col_regret[j] > 0 ? col_regret[j] : 0;
      c_pos += q[j];
    }
    if (c_pos > 0) {
      for (let j = 0; j < N; j += 1) q[j] /= c_pos;
    } else {
      for (let j = 0; j < N; j += 1) q[j] = 1 / N;
    }

    const wt = use_cfr_plus ? iter + 1 : 1;
    w_total += wt;
    for (let i = 0; i < M; i += 1) row_sum[i] += wt * p[i];
    for (let j = 0; j < N; j += 1) col_sum[j] += wt * q[j];

    // Valor esperado atual p^T A q
    const row_vals = new Float64Array(M);
    let ev = 0;
    for (let i = 0; i < M; i += 1) {
      let s = 0;
      const row = matrix[i];
      for (let j = 0; j < N; j += 1) s += row[j] * q[j];
      row_vals[i] = s;
      ev += p[i] * s;
    }

    if (use_cfr_plus) {
      for (let i = 0; i < M; i += 1) {
        row_regret[i] = Math.max(0, row_regret[i] + (row_vals[i] - ev));
      }
      for (let j = 0; j < N; j += 1) {
        let col_ev = 0;
        for (let i = 0; i < M; i += 1) col_ev += p[i] * matrix[i][j];
        col_regret[j] = Math.max(0, col_regret[j] + (ev - col_ev));
      }
    } else {
      for (let i = 0; i < M; i += 1) {
        row_regret[i] += row_vals[i] - ev;
      }
      for (let j = 0; j < N; j += 1) {
        let col_ev = 0;
        for (let i = 0; i < M; i += 1) col_ev += p[i] * matrix[i][j];
        col_regret[j] += ev - col_ev;
      }
    }
  }

  let max_p = 0;
  const row_strategy = Array.from(row_sum, (v) => {
    const pr = v / w_total;
    if (pr > max_p) max_p = pr;
    return pr;
  });
  if (use_cfr_plus) {
    let keep_sum = 0;
    for (let i = 0; i < M; i += 1) {
      if (row_strategy[i] < max_p * 0.06) row_strategy[i] = 0;
      keep_sum += row_strategy[i];
    }
    if (keep_sum > 0) {
      for (let i = 0; i < M; i += 1) row_strategy[i] /= keep_sum;
    }
  }
  const col_strategy = Array.from(col_sum, (v) => v / w_total);
  let value = 0;
  for (let i = 0; i < M; i += 1) {
    for (let j = 0; j < N; j += 1) {
      value += row_strategy[i] * matrix[i][j] * col_strategy[j];
    }
  }
  return { row_strategy, col_strategy, value };
}

/**
 * Solver piKL-Hedge (Cicero / Meta Diplomacy) para equilíbrio simultâneo regularizado por KL:
 *   max_{p} E[p^T A q] - lambda * D_KL(p || row_prior)
 * Normaliza a matriz de payoff para escala [-1, 1] de modo que `lambda` seja invariante à escala.
 */
function solve_pikl_hedge(matrix, { row_prior = null, col_prior = null, lambda = 0.06, iterations = 250 } = {}) {
  const M = matrix.length;
  const N = M > 0 ? matrix[0].length : 0;
  if (M === 0 || N === 0) return { row_strategy: [], col_strategy: [], value: 0 };
  if (M === 1) return { row_strategy: [1], col_strategy: Array(N).fill(1 / N), value: Math.min(...matrix[0]) };

  let min_v = Infinity;
  let max_v = -Infinity;
  for (let i = 0; i < M; i += 1) {
    for (let j = 0; j < N; j += 1) {
      const v = matrix[i][j];
      if (v < min_v) min_v = v;
      if (v > max_v) max_v = v;
    }
  }
  const span = Math.max(1e-6, max_v - min_v);
  const norm = (v) => (2 * (v - min_v)) / span - 1;

  const log_rp = new Float64Array(M);
  const log_cp = new Float64Array(N);
  for (let i = 0; i < M; i += 1) {
    const pr = row_prior && row_prior[i] > 0 ? row_prior[i] : 1 / M;
    log_rp[i] = Math.log(Math.max(1e-6, pr));
  }
  for (let j = 0; j < N; j += 1) {
    const pc = col_prior && col_prior[j] > 0 ? col_prior[j] : 1 / N;
    log_cp[j] = Math.log(Math.max(1e-6, pc));
  }

  const row_q = new Float64Array(M);
  const col_q = new Float64Array(N);
  const row_sum = new Float64Array(M);
  const col_sum = new Float64Array(N);
  const p = new Float64Array(M);
  const q = new Float64Array(N);

  const softmax_pikl = (cum_q, log_pr, out, len, inv_denom) => {
    let mx = -Infinity;
    for (let i = 0; i < len; i += 1) {
      const z = (cum_q[i] + lambda * log_pr[i]) * inv_denom;
      out[i] = z;
      if (z > mx) mx = z;
    }
    let s = 0;
    for (let i = 0; i < len; i += 1) {
      out[i] = Math.exp(Math.max(-40, out[i] - mx));
      s += out[i];
    }
    for (let i = 0; i < len; i += 1) out[i] /= Math.max(1e-12, s);
  };

  for (let t = 1; t <= iterations; t += 1) {
    const inv_t = 1 / t;
    const kappa = Math.sqrt(t) * 0.25;
    const inv_denom = 1 / (lambda + kappa * inv_t);
    const mean_rq = new Float64Array(M);
    const mean_cq = new Float64Array(N);
    for (let i = 0; i < M; i += 1) mean_rq[i] = row_q[i] * inv_t;
    for (let j = 0; j < N; j += 1) mean_cq[j] = col_q[j] * inv_t;

    softmax_pikl(mean_rq, log_rp, p, M, inv_denom);
    softmax_pikl(mean_cq, log_cp, q, N, inv_denom);

    for (let i = 0; i < M; i += 1) row_sum[i] += p[i];
    for (let j = 0; j < N; j += 1) col_sum[j] += q[j];

    for (let i = 0; i < M; i += 1) {
      let ev_i = 0;
      const row = matrix[i];
      for (let j = 0; j < N; j += 1) ev_i += norm(row[j]) * q[j];
      row_q[i] += ev_i;
    }
    for (let j = 0; j < N; j += 1) {
      let ev_j = 0;
      for (let i = 0; i < M; i += 1) ev_j -= norm(matrix[i][j]) * p[i];
      col_q[j] += ev_j;
    }
  }

  const row_strategy = Array.from(row_sum, (v) => v / iterations);
  const col_strategy = Array.from(col_sum, (v) => v / iterations);
  let value = 0;
  for (let i = 0; i < M; i += 1) {
    for (let j = 0; j < N; j += 1) value += row_strategy[i] * matrix[i][j] * col_strategy[j];
  }
  return { row_strategy, col_strategy, value };
}

function sample_distribution(probs, rng) {
  const r = rng();
  let acc = 0;
  for (let i = 0; i < probs.length; i += 1) {
    acc += probs[i];
    if (r <= acc) return i;
  }
  return Math.max(0, probs.length - 1);
}

module.exports = {
  DEFAULT_WEIGHTS,
  STRONG_LOADOUTS,
  choose_competitive_loadout,
  evaluate_state,
  generate_candidates,
  solve_nash_regret_matching,
  solve_pikl_hedge,
  sample_distribution,
};
