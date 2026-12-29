'use strict';

const { WEAPONS, clamp } = require('../../engine/js/index.js');
const { DEFAULT_WEIGHTS } = require('./tactical_eval.js');

/**
 * Classifica o regime tático atual da batalha (Opening, Midgame, Endgame Duel,
 * Asteroid Cover, Black Hole, Asymmetric EMP/Kiting) e retorna ajustes de pesos,
 * parâmetros de busca (h2_weight, piKL lambda) e índice de criticidade para Time Management.
 */
function classify_regime(eng, team, base_weights = DEFAULT_WEIGHTS) {
  const own = [];
  const opp = [];
  for (const s of eng.ships.values()) {
    if (!s.alive) continue;
    if (s.team === team) own.push(s);
    else opp.push(s);
  }

  const my_alive = own.length;
  const opp_alive = opp.length;
  const my_hp = own.reduce((a, s) => a + s.hp, 0);
  const opp_hp = opp.reduce((a, s) => a + s.hp, 0);
  const hp_ratio = my_hp / Math.max(1, opp_hp);
  const cenario = eng.scenario ? eng.scenario.cenario : 0;

  const has_emp_or_util = own.some(
    (s) =>
      s.arma1 === WEAPONS.EMP ||
      s.arma2 === WEAPONS.EMP ||
      s.arma1 === WEAPONS.CLOAK ||
      s.arma2 === WEAPONS.CLOAK ||
      s.arma1 === WEAPONS.SHIELD ||
      s.arma2 === WEAPONS.SHIELD
  );

  let regime = 'MIDGAME';
  if (my_alive <= 2 && opp_alive <= 2) {
    regime = 'ENDGAME_DUEL';
  } else if (hp_ratio < 0.72 && has_emp_or_util) {
    regime = 'ASYMMETRIC_EMP';
  } else if (cenario === 2) {
    regime = 'BLACK_HOLE';
  } else if (cenario === 1) {
    regime = 'ASTEROID_COVER';
  } else if (eng.round <= 2 && my_alive === 3 && opp_alive === 3) {
    regime = 'OPENING';
  }

  const w = { ...(base_weights || DEFAULT_WEIGHTS) };
  let h2_mult = 1.0;
  let pikl_lambda = 0.05;

  if (regime === 'ENDGAME_DUEL') {
    // Em finais 1v1/2v1, sobreviver e finalizar o alvo ferido domina tudo
    w.hp_own *= 1.12;
    w.low_hp_enemy_bonus *= 1.25;
    w.center_control *= 0.6;
    h2_mult = 1.15;
    pikl_lambda = 0.03; // confia mais na busca profunda (H=3/H=4)
  } else if (regime === 'ASYMMETRIC_EMP') {
    // Em desvantagem de HP com EMP/Cloak/Shield, incapacitar tanques vale ouro
    w.disabled_enemy_bonus *= 1.45;
    w.hp_own *= 1.2;
    pikl_lambda = 0.04;
  } else if (regime === 'BLACK_HOLE') {
    w.hazard_penalty *= hp_ratio < 0.65 ? 0.6 : 1.1;
    pikl_lambda = 0.055;
  } else if (regime === 'ASTEROID_COVER') {
    w.hazard_penalty *= 1.15;
    pikl_lambda = 0.05;
  } else if (regime === 'OPENING') {
    // Na abertura 3v3, evitar aglomeração contra granadas/PEM e priorizar focus fire
    w.aoe_spread_penalty *= 1.2;
    w.low_hp_enemy_bonus *= 1.15;
    pikl_lambda = 0.065; // mais confiança no prior neural na abertura
  }

  // Índice de criticidade [0.45, 1.80] para Time Management adaptativo
  const ships_in_kill_zone = [...own, ...opp].filter((s) => !s.disabled && s.hp <= 300).length;
  const close_hp = Math.abs(my_hp - opp_hp) <= Math.max(my_hp, opp_hp) * 0.35;
  const obvious_blowout =
    (my_alive >= 3 && opp_alive === 1 && my_hp > opp_hp * 2.5) ||
    (opp_alive >= 3 && my_alive === 1 && opp_hp > my_hp * 2.8);

  let criticality = 1.0;
  if (obvious_blowout) {
    criticality = 0.45;
  } else {
    if (ships_in_kill_zone >= 2) criticality += 0.25;
    else if (ships_in_kill_zone === 1) criticality += 0.12;
    if (close_hp) criticality += 0.15;
    if (regime === 'ENDGAME_DUEL') criticality += 0.20;
    if (cenario !== 0) criticality += 0.08;
  }
  criticality = clamp(criticality, 0.45, 1.80);

  return {
    regime,
    weights: w,
    h2_mult,
    pikl_lambda,
    criticality,
    obvious_blowout,
    my_alive,
    opp_alive,
  };
}

/**
 * Calcula o orçamento efetivo do turno:
 * - Com relógio acumulado de partida (`match_budget_remaining_ms`), redistribui tempo dos turnos fáceis aos críticos.
 * - Com orçamento fixo por turno (`time_budget_ms`), faz early-stop seguro em posições triviais (obvious_blowout)
 *   e nunca ultrapassa `time_budget_ms`.
 */
function allocate_turn_budget(base_budget_ms, regime_info, { match_budget_remaining_ms = null, adaptive_time = true } = {}) {
  if (!adaptive_time) return base_budget_ms;
  if (match_budget_remaining_ms !== null && match_budget_remaining_ms > 0) {
    const est_turns_left = Math.max(3, (regime_info.my_alive + regime_info.opp_alive) * 2.2);
    const fair_share = match_budget_remaining_ms / est_turns_left;
    return clamp(fair_share * regime_info.criticality, Math.min(80, base_budget_ms), match_budget_remaining_ms * 0.35);
  }
  if (regime_info.obvious_blowout && base_budget_ms >= 250) {
    return Math.max(120, Math.round(base_budget_ms * 0.55));
  }
  return base_budget_ms;
}

module.exports = {
  classify_regime,
  allocate_turn_budget,
};
