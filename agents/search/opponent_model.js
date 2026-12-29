'use strict';

const { ARENA, WEAPONS, clamp, flash_rotation_deg } = require('../../engine/js/index.js');

/**
 * Modelagem Online Bayesiana do Oponente (memória intra-partida):
 * Observa o estilo real do adversário turno a turno (agressividade, strafe lateral,
 * foco em naves feridas, uso de armas defensivas) e gera contra-sementes adaptadas
 * para o opp_pool do Double Oracle, mantendo sempre piso Nash seguro.
 */
class OnlineOpponentModel {
  constructor() {
    this.reset();
  }

  reset() {
    this.last_round = 0;
    this.prev_enemy_pos = new Map();
    this.prev_own_pos = new Map();
    // Priors Beta(2, 2) neutros = 0.5
    this.agg_alpha = 2.0;
    this.agg_beta = 2.0;
    this.strafe_alpha = 2.0;
    this.strafe_beta = 2.0;
    this.samples = 0;
  }

  observe(eng, my_team) {
    if (eng.round <= 1 || eng.round < this.last_round) {
      this.reset();
    }
    const enemy_team = my_team === 1 ? 2 : 1;
    const own_now = [];
    const opp_now = [];
    for (const s of eng.ships.values()) {
      if (!s.alive) continue;
      if (s.team === my_team) own_now.push(s);
      else opp_now.push(s);
    }

    if (this.last_round > 0 && eng.round > this.last_round && own_now.length > 0 && opp_now.length > 0) {
      // Centro de massa das nossas naves no turno anterior
      let ocx = 0;
      let ocy = 0;
      let oc = 0;
      for (const [, p] of this.prev_own_pos) {
        ocx += p.x;
        ocy += p.y;
        oc += 1;
      }
      if (oc > 0) {
        ocx /= oc;
        ocy /= oc;
        for (const e of opp_now) {
          const prev = this.prev_enemy_pos.get(e.id);
          if (!prev) continue;
          const dx = e.x - prev.x;
          const dy = e.y - prev.y;
          const step = Math.hypot(dx, dy);
          if (step < 8) continue;

          const to_x = ocx - prev.x;
          const to_y = ocy - prev.y;
          const to_len = Math.max(1, Math.hypot(to_x, to_y));
          const ux = to_x / to_len;
          const uy = to_y / to_len;

          // Projeção radial (+1 avança, -1 recua) e tangencial (strafe)
          const radial = (dx * ux + dy * uy) / step;
          const lateral = Math.abs(dx * -uy + dy * ux) / step;

          if (radial > 0.25) this.agg_alpha += 1.0;
          else if (radial < -0.25) this.agg_beta += 1.0;

          if (lateral > 0.55) this.strafe_alpha += 1.0;
          else this.strafe_beta += 1.0;

          this.samples += 1;
        }
      }
    }

    this.prev_own_pos.clear();
    this.prev_enemy_pos.clear();
    for (const s of own_now) this.prev_own_pos.set(s.id, { x: s.x, y: s.y });
    for (const e of opp_now) this.prev_enemy_pos.set(e.id, { x: e.x, y: e.y });
    this.last_round = eng.round;
  }

  get_profile() {
    const aggression = this.agg_alpha / (this.agg_alpha + this.agg_beta);
    const strafe_rate = this.strafe_alpha / (this.strafe_alpha + this.strafe_beta);
    const confidence = Math.min(1.0, this.samples / 12.0);
    return { aggression, strafe_rate, confidence, samples: this.samples };
  }

  /**
   * Gera 1 plano preditivo do oponente adaptado ao estilo observado na partida atual
   * (retorna null se ainda não houver observações suficientes).
   */
  build_adapted_opp_seed(eng, my_team, rng) {
    const prof = this.get_profile();
    if (prof.samples < 3) return null;

    const enemy_team = my_team === 1 ? 2 : 1;
    const own = [];
    const opp = [];
    for (const s of eng.ships.values()) {
      if (!s.alive) continue;
      if (s.team === my_team) own.push(s);
      else opp.push(s);
    }
    if (own.length === 0 || opp.length === 0) return null;

    // Alvo preferencial: nossa nave mais ferida
    const weakest_own = own.reduce((best, s) => (s.hp < best.hp ? s : best), own[0]);

    const moves = [];
    for (const e of opp) {
      const target = rng() < 0.7 ? weakest_own : own[Math.floor(rng() * own.length)];
      const base_ang = Math.atan2(target.y - e.y, target.x - e.x);
      let ang = base_ang;
      if (prof.strafe_rate > 0.58) {
        ang += (rng() < 0.5 ? 1 : -1) * (Math.PI * 0.48);
      } else if (prof.aggression < 0.42) {
        ang += Math.PI + (rng() - 0.5) * 0.7;
      } else {
        ang += (rng() - 0.5) * 0.5;
      }
      const step = e.speed * clamp(0.55 + prof.aggression * 0.35, 0.35, 0.92);
      const x = clamp(Math.round(e.x + Math.cos(ang) * step), ARENA.min_x + 20, ARENA.max_x - 20);
      const y = clamp(Math.round(e.y + Math.sin(ang) * step), ARENA.min_y + 20, ARENA.max_y - 20);
      const tx = clamp(Math.round(target.x + (target.x - (target.prev_x ?? target.x)) * 0.5), ARENA.min_x, ARENA.max_x);
      const ty = clamp(Math.round(target.y + (target.y - (target.prev_y ?? target.y)) * 0.5), ARENA.min_y, ARENA.max_y);
      const arma =
        e.arma1 === WEAPONS.TORPEDO || e.arma1 === WEAPONS.GRENADE || e.arma1 === WEAPONS.LASER
          ? e.arma1
          : e.arma2 || e.arma1;
      moves.push({
        ship_id: e.id,
        x,
        y,
        rotation: flash_rotation_deg(tx - x, ty - y),
        arma,
        tx,
        ty,
      });
    }
    return moves;
  }
}

module.exports = {
  OnlineOpponentModel,
};
