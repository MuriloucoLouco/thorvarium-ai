"""
Unified GPU Trainer for ThorNet (v7 scalar-tanh, v8 HL-Gauss 51-bin, v9 Relational + Aux + Nash-Dist):
  - Phase 1: Behavior Cloning warm-start from native binary dataset
  - Phase 2: 100% GPU-resident KxM Nash Self-Play + GPU 1-step Best-Response Polish (v9)
             + Selective H=2 + Exact Top-4 Nash Policy Loss (v9) + Dual-Perspective Replay (v9)
             + KataGo-style Auxiliary Physics/Opponent Heads (v9, 0 ms CPU inference cost)
  - Telemetry: metrics.csv (per-scenario C0/C1/C2 MSE, entropy, uniq, aux losses),
               eval_probe_samples.npz, and 4 periodic snapshots.

Local CPU smoke test:
  PYTHONPATH=gpu_pack:. .venv/bin/python gpu_pack/train_thornet.py --smoke-cpu
"""
import argparse
import copy
import csv
import math
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from cfr import batched_cfr_plus
from thornet import ThorNet, TOKENS, FEAT_DIM, FEAT_DIM_V10, MOVE_BINS, TGT_BINS, LEAD_BINS, WEP_BINS, hl_gauss_targets

BC_RECORD_FLOATS = TOKENS * FEAT_DIM + 12 + 1
TOP_NASH_K = 4

# Precomputed mirror lookup tables for 4-mirror data augmentation (flip_x, flip_y)
_MV_FLIP_X = torch.tensor([0] + [1 + ((8 - a) % 16) for a in range(16)] + [17 + ((8 - a) % 16) for a in range(16)], dtype=torch.long)
_MV_FLIP_Y = torch.tensor([0] + [1 + ((16 - a) % 16) for a in range(16)] + [17 + ((16 - a) % 16) for a in range(16)], dtype=torch.long)
_LD_FLIP_X = torch.tensor([0] + [1 + ((4 - a) % 8) for a in range(8)], dtype=torch.long)
_LD_FLIP_Y = torch.tensor([0] + [1 + ((8 - a) % 8) for a in range(8)], dtype=torch.long)


@torch.no_grad()
def _augment_4mirror_batch(obs: torch.Tensor, acts_k: torch.Tensor, aux_opp_act: torch.Tensor):
    """Apply random 4-mirror symmetry (id, flip_x, flip_y, flip_xy) to cure 0.8-0.96 sigma mirror drift."""
    B = obs.shape[0]
    dev = obs.device
    fx = torch.rand((B,), device=dev) < 0.5
    fy = torch.rand((B,), device=dev) < 0.5
    obs = obs.clone()
    acts_k = acts_k.clone()
    aux_opp_act = aux_opp_act.clone()
    if fx.any():
        mvx = _MV_FLIP_X.to(dev)
        ldx = _LD_FLIP_X.to(dev)
        obs[fx, :, 5] = -obs[fx, :, 5]
        obs[fx, :, 7] = -obs[fx, :, 7]
        acts_k[fx, :, :, 0] = mvx[acts_k[fx, :, :, 0].clamp(0, MOVE_BINS - 1)]
        acts_k[fx, :, :, 2] = ldx[acts_k[fx, :, :, 2].clamp(0, LEAD_BINS - 1)]
        aux_opp_act[fx, :, 0] = mvx[aux_opp_act[fx, :, 0].clamp(0, MOVE_BINS - 1)]
        aux_opp_act[fx, :, 2] = ldx[aux_opp_act[fx, :, 2].clamp(0, LEAD_BINS - 1)]
    if fy.any():
        mvy = _MV_FLIP_Y.to(dev)
        ldy = _LD_FLIP_Y.to(dev)
        obs[fy, :, 6] = -obs[fy, :, 6]
        obs[fy, :, 8] = -obs[fy, :, 8]
        acts_k[fy, :, :, 0] = mvy[acts_k[fy, :, :, 0].clamp(0, MOVE_BINS - 1)]
        acts_k[fy, :, :, 2] = ldy[acts_k[fy, :, :, 2].clamp(0, LEAD_BINS - 1)]
        aux_opp_act[fy, :, 0] = mvy[aux_opp_act[fy, :, 0].clamp(0, MOVE_BINS - 1)]
        aux_opp_act[fy, :, 2] = ldy[aux_opp_act[fy, :, 2].clamp(0, LEAD_BINS - 1)]
    return obs, acts_k, aux_opp_act


def _policy_ce_per_sample(lm, lt, ll, lw, act, alive, opp_alive=None):
    """Return per-sample masked policy CE [B] with dead-target safety guard."""
    denom = alive.sum(dim=-1).clamp_min(1.0)  # [B]
    l_mv = (F.cross_entropy(lm.float().reshape(-1, MOVE_BINS), act[:, :, 0].reshape(-1), reduction="none").view(-1, 3) * alive).sum(dim=-1) / denom
    if opp_alive is not None:
        tgt_ok = opp_alive.gather(1, act[:, :, 1].clamp(0, TGT_BINS - 1)).float() * alive
        tg_denom = tgt_ok.sum(dim=-1).clamp_min(1.0)
        l_tg = (F.cross_entropy(lt.float().reshape(-1, TGT_BINS), act[:, :, 1].reshape(-1), reduction="none").view(-1, 3) * tgt_ok).sum(dim=-1) / tg_denom
    else:
        l_tg = (F.cross_entropy(lt.float().reshape(-1, TGT_BINS), act[:, :, 1].reshape(-1), reduction="none").view(-1, 3) * alive).sum(dim=-1) / denom
    l_ld = (F.cross_entropy(ll.float().reshape(-1, LEAD_BINS), act[:, :, 2].reshape(-1), reduction="none").view(-1, 3) * alive).sum(dim=-1) / denom
    l_wp = (F.cross_entropy(lw.float().reshape(-1, WEP_BINS), act[:, :, 3].reshape(-1), reduction="none").view(-1, 3) * alive).sum(dim=-1) / denom
    return l_mv + l_tg + l_ld + 0.6 * l_wp


def compute_loss(net: ThorNet, obs: torch.Tensor, act: torch.Tensor, val_tgt: torch.Tensor, ent_coef: float = 0.0):
    lm, lt, ll, lw, val_logits, pred_v = net.forward_teacher_forced(obs, act)
    alive = (obs[:, :3, 0] > 0.5).float()
    denom = alive.sum().clamp_min(1.0)

    l_mv = (F.cross_entropy(lm.reshape(-1, MOVE_BINS), act[:, :, 0].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_tg = (F.cross_entropy(lt.reshape(-1, TGT_BINS), act[:, :, 1].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_ld = (F.cross_entropy(ll.reshape(-1, LEAD_BINS), act[:, :, 2].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_wp = (F.cross_entropy(lw.reshape(-1, WEP_BINS), act[:, :, 3].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom

    if net.value_bins == 1:
        l_v = F.mse_loss(pred_v, val_tgt)
    else:
        target_dist = hl_gauss_targets(val_tgt, n_bins=net.value_bins, sigma=(None if net.version >= 10 else 0.04))
        l_v = -(target_dist * F.log_softmax(val_logits.float(), dim=-1)).sum(dim=-1).mean()

    loss_pi = l_mv + l_tg + l_ld + 0.6 * l_wp
    if ent_coef > 0.0:
        def head_ent(logits):
            p = F.softmax(logits.float(), dim=-1)
            lp = F.log_softmax(logits.float(), dim=-1)
            return -(p * lp).sum(dim=-1)
        ent = ((head_ent(lm) + head_ent(lt) + head_ent(ll) + head_ent(lw)) * alive).sum() / denom
        loss_pi = loss_pi - ent_coef * ent

    with torch.no_grad():
        v_mse = F.mse_loss(pred_v, val_tgt).item()
        def _ent(logits):
            p = F.softmax(logits.float(), dim=-1)
            return (-(p * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1) * alive).sum() / denom
        ent_mv = _ent(lm).item()
        ent_wp = _ent(lw).item()
        wep_alt = ((act[:, :, 3] == 1).float() * alive).sum().item() / denom.item()
        is_c1 = obs[:, 0, 22] > 0.5
        is_c2 = obs[:, 0, 23] > 0.5
        is_c0 = (~is_c1) & (~is_c2)
        sq = (pred_v - val_tgt) ** 2
        c0_m = sq[is_c0].mean().item() if is_c0.any() else float("nan")
        c1_m = sq[is_c1].mean().item() if is_c1.any() else float("nan")
        c2_m = sq[is_c2].mean().item() if is_c2.any() else float("nan")
    return loss_pi, l_v, (v_mse, ent_mv, ent_wp, wep_alt, c0_m, c1_m, c2_m)


def compute_loss_v9(
    net: ThorNet,
    obs: torch.Tensor,
    acts_k: torch.Tensor,
    pi_k: torch.Tensor,
    val_tgt: torch.Tensor,
    aux_dmg: torch.Tensor,
    aux_kill: torch.Tensor,
    aux_opp_act: torch.Tensor,
    has_aux: torch.Tensor,
    ent_coef: float = 0.0,
):
    """Exact Nash-distribution top-K policy loss + HL-Gauss value loss + KataGo auxiliary losses."""
    tokens, pooled, val_logits, pred_v = net.encode(obs)
    alive = (obs[:, :3, 0] > 0.5).float()
    opp_alive_mask = obs[:, 3:6, 0] > 0.5
    opp_alive_mask = torch.where(opp_alive_mask.any(dim=-1, keepdim=True), opp_alive_mask, torch.ones_like(opp_alive_mask))
    denom = alive.sum().clamp_min(1.0)

    # Exact Nash-weighted CE across top-K support plans (reusing encoded tokens!)
    K_sup = acts_k.shape[1]
    loss_pi_per_sample = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
    lm0 = lw0 = None
    ent_accum = torch.tensor(0.0, device=obs.device)
    for k in range(K_sup):
        wk = pi_k[:, k]
        if (wk <= 1e-6).all():
            continue
        lm, lt, ll, lw = net.policy_logits_from_encoded(obs, tokens, pooled, acts_k[:, k])
        ce_k = _policy_ce_per_sample(lm, lt, ll, lw, acts_k[:, k], alive, opp_alive=opp_alive_mask)
        loss_pi_per_sample = loss_pi_per_sample + wk * ce_k
        if k == 0:
            lm0, lw0 = lm, lw
            if ent_coef > 0.0:
                def head_ent(logits):
                    p = F.softmax(logits.float(), dim=-1)
                    return -(p * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
                ent_accum = ((head_ent(lm) + head_ent(lt) + head_ent(ll) + head_ent(lw)) * alive).sum() / denom

    loss_pi = loss_pi_per_sample.mean() - ent_coef * ent_accum

    target_dist = hl_gauss_targets(val_tgt, n_bins=net.value_bins, sigma=(None if net.version >= 10 else 0.04))
    l_v = -(target_dist * F.log_softmax(val_logits.float(), dim=-1)).sum(dim=-1).mean()

    # KataGo-style auxiliary physics & opponent modeling losses (masked by has_aux)
    l_aux = torch.tensor(0.0, device=obs.device)
    if net.version >= 9 and has_aux.any():
        m = has_aux.float()
        m_sum = m.sum().clamp_min(1.0)
        pred_dmg, pred_kill, olm, olt, oll, olw = net.forward_aux(tokens, pooled)
        alive6 = (obs[:, :6, 0] > 0.5).float() * m.unsqueeze(-1)
        a6_sum = alive6.sum().clamp_min(1.0)
        l_dmg = (((pred_dmg.float() - aux_dmg) ** 2) * alive6).sum() / a6_sum
        l_kill = (F.binary_cross_entropy_with_logits(pred_kill.float(), aux_kill, reduction="none") * alive6).sum() / a6_sum

        opp_alive = (obs[:, 3:6, 0] > 0.5).float() * m.unsqueeze(-1)
        own_alive_mask = obs[:, :3, 0] > 0.5
        own_alive_mask = torch.where(own_alive_mask.any(dim=-1, keepdim=True), own_alive_mask, torch.ones_like(own_alive_mask))
        opp_ce = _policy_ce_per_sample(olm, olt, oll, olw, aux_opp_act, opp_alive, opp_alive=own_alive_mask)
        l_opp = (opp_ce * m).sum() / m_sum
        l_aux = 0.25 * l_dmg + 0.15 * l_kill + 0.20 * l_opp

    with torch.no_grad():
        v_mse = F.mse_loss(pred_v, val_tgt).item()
        def _ent(logits):
            p = F.softmax(logits.float(), dim=-1)
            return (-(p * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1) * alive).sum() / denom
        ent_mv = _ent(lm0).item() if lm0 is not None else 0.0
        ent_wp = _ent(lw0).item() if lw0 is not None else 0.0
        wep_alt = ((acts_k[:, 0, :, 3] == 1).float() * alive).sum().item() / denom.item()
        is_c1 = obs[:, 0, 22] > 0.5
        is_c2 = obs[:, 0, 23] > 0.5
        is_c0 = (~is_c1) & (~is_c2)
        sq = (pred_v - val_tgt) ** 2
        c0_m = sq[is_c0].mean().item() if is_c0.any() else float("nan")
        c1_m = sq[is_c1].mean().item() if is_c1.any() else float("nan")
        c2_m = sq[is_c2].mean().item() if is_c2.any() else float("nan")
    return loss_pi, l_v, l_aux, (v_mse, ent_mv, ent_wp, wep_alt, c0_m, c1_m, c2_m)


class GpuReplayBuffer:
    def __init__(self, cap: int, device: torch.device, v9_mode: bool = False, in_dim: int = FEAT_DIM):
        self.cap, self.device, self.size, self.ptr, self.v9_mode = cap, device, 0, 0, v9_mode
        self.obs = torch.zeros((cap, TOKENS, in_dim), device=device, dtype=torch.float32)
        self.val = torch.zeros((cap,), device=device, dtype=torch.float32)
        if v9_mode:
            self.acts_k = torch.zeros((cap, TOP_NASH_K, 3, 4), device=device, dtype=torch.uint8)
            self.pi_k = torch.zeros((cap, TOP_NASH_K), device=device, dtype=torch.float32)
            self.aux_dmg = torch.zeros((cap, 6), device=device, dtype=torch.float32)
            self.aux_kill = torch.zeros((cap, 6), device=device, dtype=torch.float32)
            self.aux_opp_act = torch.zeros((cap, 3, 4), device=device, dtype=torch.uint8)
            self.has_aux = torch.zeros((cap,), device=device, dtype=torch.bool)
        else:
            self.act = torch.zeros((cap, 3, 4), device=device, dtype=torch.int64)

    def _write_slice(self, s0: int, s1: int, data: dict, o0: int, o1: int):
        self.obs[s0:s1].copy_(data["obs"][o0:o1])
        self.val[s0:s1].copy_(data["val"][o0:o1])
        if self.v9_mode:
            self.acts_k[s0:s1].copy_(data["acts_k"][o0:o1])
            self.pi_k[s0:s1].copy_(data["pi_k"][o0:o1])
            self.aux_dmg[s0:s1].copy_(data["aux_dmg"][o0:o1])
            self.aux_kill[s0:s1].copy_(data["aux_kill"][o0:o1])
            self.aux_opp_act[s0:s1].copy_(data["aux_opp_act"][o0:o1])
            self.has_aux[s0:s1].copy_(data["has_aux"][o0:o1])
        else:
            self.act[s0:s1].copy_(data["act"][o0:o1])

    @torch.no_grad()
    def add(self, **data):
        n = data["obs"].shape[0]
        if n == 0:
            return
        if n >= self.cap:
            self._write_slice(0, self.cap, data, n - self.cap, n)
            self.size, self.ptr = self.cap, 0
            return
        end = self.ptr + n
        if end <= self.cap:
            self._write_slice(self.ptr, end, data, 0, n)
        else:
            first = self.cap - self.ptr
            self._write_slice(self.ptr, self.cap, data, 0, first)
            self._write_slice(0, n - first, data, first, n)
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, bs: int):
        idx = torch.randint(0, self.size, (bs,), device=self.device)
        if self.v9_mode:
            return (
                self.obs[idx], self.acts_k[idx].long(), self.pi_k[idx], self.val[idx],
                self.aux_dmg[idx], self.aux_kill[idx], self.aux_opp_act[idx].long(), self.has_aux[idx],
            )
        return self.obs[idx], self.act[idx], self.val[idx]


@torch.no_grad()
def _mutate_plans(base_plans: torch.Tensor, opp_alive: torch.Tensor) -> torch.Tensor:
    """Mutate 1 ship per plan (move, alive target only, lead, or weapon) for GPU Best-Response Polish."""
    B, P, _, _ = base_plans.shape
    device = base_plans.device
    mut = base_plans.clone()
    ship_idx = torch.randint(0, 3, (B, P), device=device)
    b_i = torch.arange(B, device=device).unsqueeze(1).expand(B, P)
    p_i = torch.arange(P, device=device).unsqueeze(0).expand(B, P)
    mut[b_i, p_i, ship_idx, 0] = torch.randint(0, MOVE_BINS, (B, P), device=device, dtype=mut.dtype)
    flip_t = torch.rand((B, P), device=device) < 0.35
    valid_t = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive)).float()
    new_t = torch.multinomial(valid_t, P, replacement=True).to(mut.dtype)
    mut[b_i, p_i, ship_idx, 1] = torch.where(flip_t, new_t, mut[b_i, p_i, ship_idx, 1])
    flip_l = torch.rand((B, P), device=device) < 0.50
    new_l = torch.randint(0, LEAD_BINS, (B, P), device=device, dtype=mut.dtype)
    mut[b_i, p_i, ship_idx, 2] = torch.where(flip_l, new_l, mut[b_i, p_i, ship_idx, 2])
    flip_w = torch.rand((B, P), device=device) < 0.35
    mut[b_i, p_i, ship_idx, 3] = torch.where(flip_w, 1 - mut[b_i, p_i, ship_idx, 3], mut[b_i, p_i, ship_idx, 3])
    return mut


@torch.no_grad()
def _gpu_best_response_polish(net, eval_pairs, obs_own, own_k, opp_m, q_mat, o_own_km, o_opp_km, rew_km, done_km, shaping, gamma, use_bf16=True):
    """
    1-step evolutionary Best-Response Polish in GPU VRAM:
    Mutates top-2 support plans for Team 1 against opponent's current Nash mixture pi_e0,
    and replaces the 2 lowest-support plans whenever a mutant strictly improves expected payoff.
    """
    N, K, M = q_mat.shape
    if K < 4:
        return own_k, q_mat, o_own_km, o_opp_km, rew_km, done_km, 0

    pi_o0, pi_e0, _ = batched_cfr_plus(q_mat, iters=16)
    P_mut = 2
    top_idx = pi_o0.topk(P_mut, dim=-1).indices  # [N, 2]
    bot_idx = (-pi_o0).topk(P_mut, dim=-1).indices  # [N, 2]

    parents = own_k.gather(1, top_idx.unsqueeze(-1).unsqueeze(-1).expand(N, P_mut, 3, 4))
    opp_alive = obs_own[:, 3:6, 0] > 0.5
    mutants = _mutate_plans(parents, opp_alive)  # [N, 2, 3, 4]

    mo_own, mo_opp, m_rew, m_done = eval_pairs(mutants, opp_m, shaping_weight=shaping)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        _, _, _, mv_o = net.encode(mo_own.reshape(-1, TOKENS, net.in_dim))
        _, _, _, mv_e = net.encode(mo_opp.reshape(-1, TOKENS, net.in_dim))
    mq = m_rew + (1.0 - m_done.float()) * gamma * (0.5 * (mv_o.float() - mv_e.float())).view(N, P_mut, M)

    # Expected payoff vs opponent Nash mixture pi_e0
    mut_ev = (mq * pi_e0.unsqueeze(1)).sum(dim=-1)  # [N, 2]
    old_ev = (q_mat * pi_e0.unsqueeze(1)).sum(dim=-1).gather(1, bot_idx)  # [N, 2]
    better = mut_ev > old_ev + 1e-4  # [N, 2]

    if better.any():
        b_i = torch.arange(N, device=q_mat.device).unsqueeze(1).expand(N, P_mut)
        mask_a = better.unsqueeze(-1).unsqueeze(-1)
        mask_m = better.unsqueeze(-1)
        mask_o = better.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        own_k = own_k.clone()
        q_mat = q_mat.clone()
        o_own_km = o_own_km.clone()
        o_opp_km = o_opp_km.clone()
        rew_km = rew_km.clone()
        done_km = done_km.clone()

        for p in range(P_mut):
            bi = bot_idx[:, p]
            bm = better[:, p]
            if not bm.any():
                continue
            env_ids = torch.nonzero(bm, as_tuple=False).squeeze(-1)
            slot_ids = bi[env_ids]
            own_k[env_ids, slot_ids] = mutants[env_ids, p]
            q_mat[env_ids, slot_ids] = mq[env_ids, p]
            o_own_km[env_ids, slot_ids] = mo_own[env_ids, p]
            o_opp_km[env_ids, slot_ids] = mo_opp[env_ids, p]
            rew_km[env_ids, slot_ids] = m_rew[env_ids, p]
            done_km[env_ids, slot_ids] = m_done[env_ids, p]

    return own_k, q_mat, o_own_km, o_opp_km, rew_km, done_km, N * P_mut * M


def _extract_top_nash(cands: torch.Tensor, pi: torch.Tensor, top_k: int = TOP_NASH_K):
    """Extract top-K support plans [N, top_k, 3, 4] (uint8) and normalized weights [N, top_k]."""
    N, K = pi.shape
    k_eff = min(top_k, K)
    vals, idx = pi.topk(k_eff, dim=-1)
    vals = vals.clamp_min(0.0)
    vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    acts = cands.gather(1, idx.unsqueeze(-1).unsqueeze(-1).expand(N, k_eff, 3, 4)).to(torch.uint8)
    if k_eff < top_k:
        pad_a = torch.zeros((N, top_k - k_eff, 3, 4), device=cands.device, dtype=torch.uint8)
        pad_w = torch.zeros((N, top_k - k_eff), device=pi.device, dtype=torch.float32)
        acts = torch.cat([acts, pad_a], dim=1)
        vals = torch.cat([vals, pad_w], dim=1)
    return acts, vals


def run_warmstart_bc(net: ThorNet, bc_path: str, device: torch.device, epochs: int = 12, lr: float = 1.5e-3):
    if not bc_path or not os.path.exists(bc_path):
        return
    raw = np.fromfile(bc_path, dtype=np.float32).reshape(-1, BC_RECORD_FLOATS)
    n_val = max(500, int(len(raw) * 0.10))
    va, tr = raw[-n_val:], raw[:-n_val]

    def to_t(arr):
        o = torch.from_numpy(arr[:, :288].copy()).view(-1, TOKENS, FEAT_DIM).to(device)
        if net.in_dim > FEAT_DIM:
            pad = torch.zeros((o.shape[0], TOKENS, net.in_dim - FEAT_DIM), device=device, dtype=o.dtype)
            o = torch.cat([o, pad], dim=-1)
        return (
            o,
            torch.from_numpy(arr[:, 288:300].copy()).long().view(-1, 3, 4).to(device),
            torch.from_numpy(arr[:, 300].copy()).to(device),
        )

    o_tr, a_tr, v_tr = to_t(tr)
    o_va, a_va, v_va = to_t(va)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    val_w = 1.5 if net.value_bins == 1 else 1.2
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(o_tr.shape[0], device=device)
        for i in range(0, o_tr.shape[0], 512):
            b = perm[i:i + 512]
            opt.zero_grad(set_to_none=True)
            l_pi, l_v, _ = compute_loss(net, o_tr[b], a_tr[b], v_tr[b])
            (l_pi + val_w * l_v).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in (1, max(1, epochs // 2), epochs):
            net.eval()
            with torch.no_grad():
                vl_pi, vl_v, st = compute_loss(net, o_va, a_va, v_va)
            print(f"  [BC v{net.version} ep={ep:2d}/{epochs}] val_pi={vl_pi.item():.3f} val_v={vl_v.item():.3f} mse={st[0]:.4f}", flush=True)


def save_ckpt(args, net, opt, league, it, steps, evals):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({
        "version": args.version, "preset": args.preset, "iter": it, "steps": steps, "evals": evals,
        "net": net.state_dict(), "opt": opt.state_dict(), "league": [m.state_dict() for m in league],
    }, args.checkpoint)
    net.export_binary(
        os.path.join(args.out_dir, f"thornet_v{args.version}_{args.preset}.json"),
        meta={"version": args.version, "preset": args.preset, "iter": it, "steps": steps, "evals": evals},
    )


def train_rl_gpu(args):
    from cuda_env import CudaVecThorvariumEnv

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    is_v9 = (args.version >= 9)

    net = ThorNet.from_preset(args.preset, version=args.version).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2e-4)
    start_iter = total_steps = total_evals = 0
    league: deque[ThorNet] = deque(maxlen=16)

    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        start_iter, total_steps, total_evals = int(ckpt.get("iter", 0)), int(ckpt.get("steps", 0)), int(ckpt.get("evals", 0))
        for sd in ckpt.get("league", []):
            m = ThorNet.from_preset(args.preset, version=args.version).to(device)
            m.load_state_dict(sd); m.eval(); league.append(m)
        print(f"[RESUME v{args.version}:{args.preset}] iter={start_iter} steps={total_steps:,}", flush=True)
    else:
        run_warmstart_bc(net, args.bc_data, device, epochs=args.bc_epochs)
        os.makedirs(args.out_dir, exist_ok=True)
        net.export_binary(os.path.join(args.out_dir, f"thornet_v{args.version}_{args.preset}_bc.json"), meta={"stage": "bc_only"})

    if not league:
        league.append(copy.deepcopy(net).eval())

    env = CudaVecThorvariumEnv(num_envs=args.num_envs, verbose=False)
    env.reset_gpu(opp_mode=3, base_seed=args.seed)
    if args.version >= 10:
        get_obs, eval_pairs, eval_h2, step_sp = env.get_obs_v10_gpu, env.eval_pairs_v10_gpu, env.eval_pairs_v10_h2_gpu, env.step_v10_selfplay_gpu
    elif args.version >= 8:
        get_obs, eval_pairs, eval_h2, step_sp = env.get_obs_v8_gpu, env.eval_pairs_v8_gpu, env.eval_pairs_v8_h2_gpu, env.step_v8_selfplay_gpu
    else:
        get_obs, eval_pairs, eval_h2, step_sp = env.get_obs_v7_gpu, env.eval_pairs_v7_gpu, env.eval_pairs_v7_h2_gpu, env.step_v7_selfplay_gpu

    obs_own, obs_opp = get_obs()
    in_dim = net.in_dim
    N, K, M = args.num_envs, args.k_cands, args.m_cands
    league_envs = int(N * 0.40)
    buf = GpuReplayBuffer(cap=180000 if is_v9 else 220000, device=device, v9_mode=is_v9, in_dim=in_dim)
    MAX_EP = 38

    ep_obs = torch.zeros((N, MAX_EP, TOKENS, in_dim), device=device)
    ep_eqv = torch.zeros((N, MAX_EP), device=device)
    ep_len = torch.zeros((N,), device=device, dtype=torch.long)
    if is_v9:
        ep_act_k = torch.zeros((N, MAX_EP, TOP_NASH_K, 3, 4), device=device, dtype=torch.uint8)
        ep_pi_k = torch.zeros((N, MAX_EP, TOP_NASH_K), device=device, dtype=torch.float32)
        ep_dmg = torch.zeros((N, MAX_EP, 6), device=device, dtype=torch.float32)
        ep_kill = torch.zeros((N, MAX_EP, 6), device=device, dtype=torch.float32)
        ep_opp_act = torch.zeros((N, MAX_EP, 3, 4), device=device, dtype=torch.uint8)
        # Dual-perspective buffers for self-play envs
        ep_obs_opp = torch.zeros((N, MAX_EP, TOKENS, in_dim), device=device)
        ep_act_k_opp = torch.zeros((N, MAX_EP, TOP_NASH_K, 3, 4), device=device, dtype=torch.uint8)
        ep_pi_k_opp = torch.zeros((N, MAX_EP, TOP_NASH_K), device=device, dtype=torch.float32)
        ep_dmg_opp = torch.zeros((N, MAX_EP, 6), device=device, dtype=torch.float32)
        ep_kill_opp = torch.zeros((N, MAX_EP, 6), device=device, dtype=torch.float32)
        ep_own_act = torch.zeros((N, MAX_EP, 3, 4), device=device, dtype=torch.uint8)
    else:
        ep_act = torch.zeros((N, MAX_EP, 3, 4), device=device, dtype=torch.int64)

    env_arange = torch.arange(N, device=device)
    t0 = time.time()
    total_sec = args.minutes * 60.0
    deadline = t0 + total_sec
    snap_dir = os.path.join(args.out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "metrics.csv")
    csv_new = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_file)
    if csv_new:
        csv_w.writerow(["iter", "elapsed_min", "lr", "steps", "evals", "buf_size", "L_pi", "L_hlv", "L_aux", "v_mse", "ent_move", "ent_wep", "avg_uniq_move0", "league_wr", "eq_v_mean", "eq_v_abs", "wep_alt_frac", "c0_mse", "c1_mse", "c2_mse"])

    saved_ms = set()
    val_w = 1.5 if net.value_bins == 1 else 1.2
    it = start_iter
    wins_l = deque(maxlen=400)
    cfr_iters = 40 if is_v9 else 24

    while time.time() < deadline:
        it += 1
        prog = min(1.0, (time.time() - t0) / max(1.0, total_sec))
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        net.eval()
        use_bf16 = bool(args.bf16)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                own_k, _ = net.sample_k_unique(obs_own, k_samples=K, temp=1.05, used_penalty=0.8, stratified=is_v9)
                opp_m, _ = net.sample_k_unique(obs_opp, k_samples=M, temp=1.05, used_penalty=0.8, stratified=is_v9)
                if league_envs > 0 and league:
                    opp_m[:league_envs], _ = league[it % len(league)].sample_k_unique(obs_opp[:league_envs], k_samples=M, temp=1.0, used_penalty=0.8, stratified=is_v9)

            o_own_km, o_opp_km, rew_km, done_km = eval_pairs(own_k, opp_m, shaping_weight=args.shaping)
            total_evals += N * K * M
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, _, v_o = net.encode(o_own_km.reshape(-1, TOKENS, in_dim))
                _, _, _, v_e = net.encode(o_opp_km.reshape(-1, TOKENS, in_dim))
            q_mat = rew_km + (1.0 - done_km.float()) * args.gamma * (0.5 * (v_o.float() - v_e.float())).view(N, K, M)

            if is_v9 and args.br_polish:
                own_k, q_mat, o_own_km, o_opp_km, rew_km, done_km, br_ev = _gpu_best_response_polish(
                    net, eval_pairs, obs_own, own_k, opp_m, q_mat, o_own_km, o_opp_km, rew_km, done_km, args.shaping, args.gamma, use_bf16=use_bf16
                )
                total_evals += br_ev

            if args.h2_top > 0:
                pi_o1, pi_e1, _ = batched_cfr_plus(q_mat, iters=16)
                P = min(args.h2_top, K * M)
                top_flat = (pi_o1.unsqueeze(2) * pi_e1.unsqueeze(1)).view(N, K * M).topk(P, dim=-1).indices
                own_t1 = own_k.gather(1, (top_flat // M).unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                opp_t1 = opp_m.gather(1, (top_flat % M).unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                o1_o = o_own_km.view(N, K * M, TOKENS, in_dim).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, TOKENS, in_dim))
                o1_e = o_opp_km.view(N, K * M, TOKENS, in_dim).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, TOKENS, in_dim))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    own_t2, _ = net.sample_k_unique(o1_o.reshape(-1, TOKENS, in_dim), k_samples=1, temp=0.0)
                    opp_t2, _ = net.sample_k_unique(o1_e.reshape(-1, TOKENS, in_dim), k_samples=1, temp=0.0)
                o2_o, o2_e, r2, d2 = eval_h2(own_t1, opp_t1, own_t2[:, 0].view(N, P, 3, 4), opp_t2[:, 0].view(N, P, 3, 4), shaping_weight=args.shaping)
                total_evals += N * P
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, _, v2_o = net.encode(o2_o.reshape(-1, TOKENS, in_dim))
                    _, _, _, v2_e = net.encode(o2_e.reshape(-1, TOKENS, in_dim))
                q2_p = r2 + (1.0 - d2.float()) * args.gamma * (0.5 * (v2_o.float() - v2_e.float())).view(N, P)
                q_h2_p = rew_km.view(N, K * M).gather(1, top_flat) + (1.0 - done_km.view(N, K * M).gather(1, top_flat).float()) * args.gamma * q2_p
                qf = q_mat.view(N, K * M).clone()
                qf.scatter_(1, top_flat, 0.5 * qf.gather(1, top_flat) + 0.5 * q_h2_p)
                q_mat = qf.view(N, K, M)

            pi_own, pi_opp, eq_v = batched_cfr_plus(q_mat, iters=cfr_iters)
            chosen_own = own_k[env_arange, torch.multinomial(pi_own.clamp_min(1e-6), 1).squeeze(-1)]
            chosen_opp = opp_m[env_arange, torch.multinomial(pi_opp.clamp_min(1e-6), 1).squeeze(-1)]

            prev_obs_own, prev_obs_opp = obs_own, obs_opp
            pos = ep_len.clamp_max(MAX_EP - 1)
            ep_obs[env_arange, pos] = prev_obs_own
            ep_eqv[env_arange, pos] = eq_v.clamp(-1.0, 1.0)
            if is_v9:
                top_a_o, top_p_o = _extract_top_nash(own_k, pi_own, TOP_NASH_K)
                top_a_e, top_p_e = _extract_top_nash(opp_m, pi_opp, TOP_NASH_K)
                ep_act_k[env_arange, pos] = top_a_o
                ep_pi_k[env_arange, pos] = top_p_o
                ep_opp_act[env_arange, pos] = chosen_opp.to(torch.uint8)
                ep_obs_opp[env_arange, pos] = prev_obs_opp
                ep_act_k_opp[env_arange, pos] = top_a_e
                ep_pi_k_opp[env_arange, pos] = top_p_e
                ep_own_act[env_arange, pos] = chosen_own.to(torch.uint8)
            else:
                ep_act[env_arange, pos] = chosen_own.long()

            obs_own, obs_opp, rew, done, win = step_sp(chosen_own, chosen_opp, shaping_weight=args.shaping, next_seed=args.seed + it * 997)
            total_steps += N

            if is_v9:
                # Compute next-turn damage & kill targets directly from obs transition (valid when not done)
                not_done = (done == 0).float().unsqueeze(-1)  # [N, 1]
                hp_prev_o = prev_obs_own[:, :6, 2] * (prev_obs_own[:, :6, 0] > 0.5).float()
                hp_next_o = obs_own[:, :6, 2] * (obs_own[:, :6, 0] > 0.5).float()
                ep_dmg[env_arange, pos] = (hp_prev_o - hp_next_o).clamp(0.0, 1.0) * not_done
                ep_kill[env_arange, pos] = ((prev_obs_own[:, :6, 0] > 0.5) & (obs_own[:, :6, 0] <= 0.5)).float() * not_done

                hp_prev_e = prev_obs_opp[:, :6, 2] * (prev_obs_opp[:, :6, 0] > 0.5).float()
                hp_next_e = obs_opp[:, :6, 2] * (obs_opp[:, :6, 0] > 0.5).float()
                ep_dmg_opp[env_arange, pos] = (hp_prev_e - hp_next_e).clamp(0.0, 1.0) * not_done
                ep_kill_opp[env_arange, pos] = ((prev_obs_opp[:, :6, 0] > 0.5) & (obs_opp[:, :6, 0] <= 0.5)).float() * not_done

            ep_len += 1
            done_ids = torch.nonzero(done > 0, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                if is_v9:
                    ol, akl, pkl, vl, dmgl, killl, opal, haxl = [], [], [], [], [], [], [], []
                    for ei_t in done_ids:
                        ei, L = int(ei_t.item()), int(min(ep_len[int(ei_t.item())].item(), MAX_EP))
                        if L <= 0:
                            continue
                        if ei < league_envs:
                            wins_l.append(1.0 if int(win[ei].item()) > 0 else (0.5 if int(win[ei].item()) == 0 else 0.0))
                        disc = torch.pow(torch.tensor(args.gamma, device=device), torch.arange(L - 1, -1, -1, device=device, dtype=torch.float32))
                        z_disc = float(rew[ei].item()) * disc
                        # Decay search-eq weight 0.30 -> 0.10 in v10 so value converges to true game outcomes
                        w_eq = (0.30 - 0.20 * prog) if args.version >= 10 else 0.30
                        w_z = 1.0 - w_eq
                        v_t = (w_z * z_disc + w_eq * ep_eqv[ei, :L]).clamp(-1.0, 1.0)
                        hax = torch.ones((L,), device=device, dtype=torch.bool)
                        hax[-1] = False  # terminal step has reset obs_next
                        ol.append(ep_obs[ei, :L]); akl.append(ep_act_k[ei, :L]); pkl.append(ep_pi_k[ei, :L])
                        vl.append(v_t); dmgl.append(ep_dmg[ei, :L]); killl.append(ep_kill[ei, :L])
                        opal.append(ep_opp_act[ei, :L]); haxl.append(hax)
                        # Dual-perspective replay on pure self-play envs!
                        if ei >= league_envs:
                            v_e = (w_z * (-z_disc) + w_eq * (-ep_eqv[ei, :L])).clamp(-1.0, 1.0)
                            ol.append(ep_obs_opp[ei, :L]); akl.append(ep_act_k_opp[ei, :L]); pkl.append(ep_pi_k_opp[ei, :L])
                            vl.append(v_e); dmgl.append(ep_dmg_opp[ei, :L]); killl.append(ep_kill_opp[ei, :L])
                            opal.append(ep_own_act[ei, :L]); haxl.append(hax)
                        ep_len[ei] = 0
                    if ol:
                        buf.add(
                            obs=torch.cat(ol, 0), acts_k=torch.cat(akl, 0), pi_k=torch.cat(pkl, 0), val=torch.cat(vl, 0),
                            aux_dmg=torch.cat(dmgl, 0), aux_kill=torch.cat(killl, 0),
                            aux_opp_act=torch.cat(opal, 0), has_aux=torch.cat(haxl, 0),
                        )
                else:
                    ol, al, vl = [], [], []
                    for ei_t in done_ids:
                        ei, L = int(ei_t.item()), int(min(ep_len[int(ei_t.item())].item(), MAX_EP))
                        if L <= 0:
                            continue
                        if ei < league_envs:
                            wins_l.append(1.0 if int(win[ei].item()) > 0 else (0.5 if int(win[ei].item()) == 0 else 0.0))
                        z_disc = float(rew[ei].item()) * torch.pow(torch.tensor(args.gamma, device=device), torch.arange(L - 1, -1, -1, device=device, dtype=torch.float32))
                        ol.append(ep_obs[ei, :L]); al.append(ep_act[ei, :L]); vl.append((0.70 * z_disc + 0.30 * ep_eqv[ei, :L]).clamp(-1.0, 1.0))
                        ep_len[ei] = 0
                    if ol:
                        buf.add(obs=torch.cat(ol, 0), act=torch.cat(al, 0), val=torch.cat(vl, 0))

        l_pi_v = l_val_v = l_aux_v = v_mse = ent_mv_v = ent_wp_v = wep_alt_v = 0.0
        c0_m = c1_m = c2_m = float("nan")
        if buf.size >= args.batch_size:
            net.train()
            c0_l, c1_l, c2_l = [], [], []
            for _ in range(args.grad_steps):
                opt.zero_grad(set_to_none=True)
                if is_v9:
                    bo, bak, bpk, bv, bdmg, bkill, bopp, bhax = buf.sample(args.batch_size)
                    if args.version >= 10:
                        bo, bak, bopp = _augment_4mirror_batch(bo, bak, bopp)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        l_pi, l_v, l_aux, st_b = compute_loss_v9(net, bo, bak, bpk, bv, bdmg, bkill, bopp, bhax, ent_coef=args.ent_coef)
                    (l_pi + val_w * l_v + l_aux).backward()
                    l_aux_v += l_aux.item()
                else:
                    bo, ba, bv = buf.sample(args.batch_size)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        l_pi, l_v, st_b = compute_loss(net, bo, ba, bv, ent_coef=args.ent_coef)
                    (l_pi + val_w * l_v).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                l_pi_v += l_pi.item(); l_val_v += l_v.item(); v_mse += st_b[0]; ent_mv_v += st_b[1]; ent_wp_v += st_b[2]; wep_alt_v += st_b[3]
                if not math.isnan(st_b[4]): c0_l.append(st_b[4])
                if not math.isnan(st_b[5]): c1_l.append(st_b[5])
                if not math.isnan(st_b[6]): c2_l.append(st_b[6])
            l_pi_v /= args.grad_steps; l_val_v /= args.grad_steps; l_aux_v /= args.grad_steps
            v_mse /= args.grad_steps; ent_mv_v /= args.grad_steps; ent_wp_v /= args.grad_steps; wep_alt_v /= args.grad_steps
            c0_m = float(np.mean(c0_l)) if c0_l else float("nan")
            c1_m = float(np.mean(c1_l)) if c1_l else float("nan")
            c2_m = float(np.mean(c2_l)) if c2_l else float("nan")

        if it % 50 == 0:
            league.append(copy.deepcopy(net).eval())
        for ms in (0.25, 0.50, 0.75):
            if prog >= ms and ms not in saved_ms:
                saved_ms.add(ms)
                net.export_binary(os.path.join(snap_dir, f"snap_{int(ms*100)}pct.json"), meta={"pct": int(ms*100), "iter": it, "steps": total_steps})
        if it % 20 == 0 or it == start_iter + 1:
            dt_m = (time.time() - t0) / 60.0
            wr = (sum(wins_l) / len(wins_l) * 100.0) if wins_l else 50.0
            m0 = own_k[:min(64, N), :, 0, 0].cpu().numpy()
            uniq = float(np.mean([len(set(r.tolist())) for r in m0]))
            csv_w.writerow([it, f"{dt_m:.2f}", f"{cur_lr:.2e}", total_steps, total_evals, buf.size, f"{l_pi_v:.4f}", f"{l_val_v:.4f}", f"{l_aux_v:.4f}", f"{v_mse:.4f}", f"{ent_mv_v:.4f}", f"{ent_wp_v:.4f}", f"{uniq:.2f}", f"{wr:.1f}", f"{eq_v.mean().item():+.4f}", f"{eq_v.abs().mean().item():.4f}", f"{wep_alt_v:.4f}", f"{c0_m:.4f}" if not math.isnan(c0_m) else "", f"{c1_m:.4f}" if not math.isnan(c1_m) else "", f"{c2_m:.4f}" if not math.isnan(c2_m) else ""])
            csv_file.flush()
            print(f"[v{args.version}:{args.preset} it={it:4d} | {dt_m:4.1f}m] steps={total_steps:,} L_pi={l_pi_v:.3f} L_v={l_val_v:.3f} L_aux={l_aux_v:.3f} mse={v_mse:.4f} uniq={uniq:.2f}/{K} lgWR={wr:.0f}%", flush=True)
        if it % 100 == 0:
            save_ckpt(args, net, opt, league, it, total_steps, total_evals)

    save_ckpt(args, net, opt, league, it, total_steps, total_evals)
    net.export_binary(os.path.join(snap_dir, "snap_100pct.json"), meta={"pct": 100, "iter": it, "steps": total_steps})
    csv_file.close()
    if buf.size > 0:
        n_p = min(buf.size, 2000)
        p_idx = torch.randperm(buf.size, device=device)[:n_p]
        net.eval()
        with torch.no_grad():
            _, _, _, p_pred = net.encode(buf.obs[p_idx])
        act_arr = buf.acts_k[p_idx, 0].cpu().numpy().astype(np.int16) if is_v9 else buf.act[p_idx].cpu().numpy().astype(np.int16)
        np.savez_compressed(os.path.join(args.out_dir, "eval_probe_samples.npz"), obs=buf.obs[p_idx].cpu().numpy().astype(np.float16), act=act_arr, val_tgt=buf.val[p_idx].cpu().numpy().astype(np.float32), pred_v=p_pred.cpu().numpy().astype(np.float32))
    env.close()


def smoke_cpu():
    torch.manual_seed(42)
    for ver, preset in [(7, "fast"), (8, "fast"), (9, "medium"), (10, "fast")]:
        net = ThorNet.from_preset(preset, version=ver)
        obs = torch.zeros((16, TOKENS, net.in_dim))
        obs[:, :6, 0] = 1.0
        obs[:, :6, 3] = 0.65
        obs[:, :6, 14] = 1.0  # torpedo
        obs[:, 7:9, 0] = 1.0  # colliding asteroids
        obs[:, 7:9, 3:5] = 0.12
        acts, _ = net.sample_k_unique(obs, k_samples=8 if ver >= 9 else 4, stratified=(ver >= 9))
        if ver >= 9:
            pi_k = torch.tensor([[0.5, 0.25, 0.15, 0.10]] * 16)
            bo, bak, bopp = (obs, acts[:, :4].long(), acts[:, 0].long())
            if ver >= 10:
                bo, bak, bopp = _augment_4mirror_batch(bo, bak, bopp)
            l_pi, l_v, l_aux, _ = compute_loss_v9(
                net, bo, bak, pi_k, torch.zeros(16),
                torch.zeros(16, 6), torch.zeros(16, 6), bopp, torch.ones(16, dtype=torch.bool),
            )
            (l_pi + l_v + l_aux).backward()
            print(f"[SMOKE ThorNet v{ver}:{preset} OK] infer_params={net.count_params():,} total_params={net.count_params(True):,} l_pi={l_pi.item():.3f} l_v={l_v.item():.3f} l_aux={l_aux.item():.3f}")
        else:
            l_pi, l_v, _ = compute_loss(net, obs, acts[:, 0].long(), torch.zeros(16))
            (l_pi + l_v).backward()
            print(f"[SMOKE ThorNet v{ver}:{preset} OK] params={net.count_params():,} l_pi={l_pi.item():.3f} l_v={l_v.item():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--version", type=int, default=10, choices=[7, 8, 9, 10])
    ap.add_argument("--preset", type=str, default="fast", choices=["fast", "medium", "large"])
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--k-cands", type=int, default=8)
    ap.add_argument("--m-cands", type=int, default=8)
    ap.add_argument("--h2-top", type=int, default=8)
    ap.add_argument("--br-polish", action="store_true", default=True)
    ap.add_argument("--no-br-polish", dest="br_polish", action="store_false")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=120.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-steps", type=int, default=8)
    ap.add_argument("--ent-coef", type=float, default=0.008)
    ap.add_argument("--bc-data", type=str, default="")
    ap.add_argument("--bc-epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="out_thornet")
    ap.add_argument("--checkpoint", type=str, default="out_thornet/thornet.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke_cpu:
        smoke_cpu()
        return
    train_rl_gpu(args)


if __name__ == "__main__":
    main()
