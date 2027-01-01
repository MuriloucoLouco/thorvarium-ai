"""
ThorNet-v8 GPU Trainer & Teacher->Student Distiller (Tier 2):
  1. Warm-start BC (on E1 / v7-500ms expert games) with HL-Gauss 51-bin value loss.
  2. 100% GPU-Resident K=6x6 Unique-Candidate Nash Self-Play + Selective H=2 + Cosine LR
     + 16-snapshot Historical League (40% league envs, shaping=0.0, gamma=0.99).
  3. Built-in Large (~1.22M) -> Fast (~225k) Distillation on GPU replay states (KL policy + KL HL-Gauss).

Local CPU smoke test:
  PYTHONPATH=. .venv/bin/python gpu_pack/train_thornet_v8.py --smoke-cpu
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

from thornet_v8 import (
    ThorNetV8,
    V8_TOKENS,
    V8_FEAT_DIM,
    V8_MOVE_BINS,
    V8_TGT_BINS,
    V8_LEAD_BINS,
    V8_WEP_BINS,
    hl_gauss_targets,
)
from train_deep_continuous_gpu import batched_cfr_plus

BC_RECORD_FLOATS = V8_TOKENS * V8_FEAT_DIM + 12 + 1


def compute_v8_loss(
    net: ThorNetV8,
    obs: torch.Tensor,
    act: torch.Tensor,
    val_tgt: torch.Tensor,
    ent_coef: float = 0.0,
    hl_sigma: float = 0.04,
):
    lm, lt, ll, lw, val_logits, pred_v = net.forward_teacher_forced(obs, act)
    alive = (obs[:, :3, 0] > 0.5).float()
    denom = alive.sum().clamp_min(1.0)

    l_mv = (F.cross_entropy(lm.reshape(-1, V8_MOVE_BINS), act[:, :, 0].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_tg = (F.cross_entropy(lt.reshape(-1, V8_TGT_BINS), act[:, :, 1].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_ld = (F.cross_entropy(ll.reshape(-1, V8_LEAD_BINS), act[:, :, 2].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_wp = (F.cross_entropy(lw.reshape(-1, V8_WEP_BINS), act[:, :, 3].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom

    target_dist = hl_gauss_targets(val_tgt, n_bins=net.value_bins, sigma=hl_sigma)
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
        mv_acc = ((lm.argmax(-1) == act[:, :, 0]).float() * alive).sum() / denom
        tg_acc = ((lt.argmax(-1) == act[:, :, 1]).float() * alive).sum() / denom
        ld_acc = ((ll.argmax(-1) == act[:, :, 2]).float() * alive).sum() / denom
        wp_acc = ((lw.argmax(-1) == act[:, :, 3]).float() * alive).sum() / denom
        v_mse = F.mse_loss(pred_v, val_tgt).item()

        def _ent(logits):
            p = F.softmax(logits.float(), dim=-1)
            lp = F.log_softmax(logits.float(), dim=-1)
            return (-(p * lp).sum(dim=-1) * alive).sum() / denom

        ent_mv = _ent(lm).item()
        ent_wp = _ent(lw).item()
        wep_alt = ((act[:, :, 3] == 1).float() * alive).sum().item() / denom.item()
        # Per-scenario value MSE (obs[:, 0, 22] = is_c1, obs[:, 0, 23] = is_c2)
        is_c1 = obs[:, 0, 22] > 0.5
        is_c2 = obs[:, 0, 23] > 0.5
        is_c0 = (~is_c1) & (~is_c2)
        sq = (pred_v - val_tgt) ** 2
        c0_mse = sq[is_c0].mean().item() if is_c0.any() else float("nan")
        c1_mse = sq[is_c1].mean().item() if is_c1.any() else float("nan")
        c2_mse = sq[is_c2].mean().item() if is_c2.any() else float("nan")
    return loss_pi, l_v, (mv_acc.item(), tg_acc.item(), ld_acc.item(), wp_acc.item(), v_mse, ent_mv, ent_wp, wep_alt, c0_mse, c1_mse, c2_mse)


def distill_large_to_fast(
    teacher: ThorNetV8,
    obs_pool: torch.Tensor,
    act_pool: torch.Tensor,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 2e-3,
    temp: float = 1.2,
) -> ThorNetV8:
    """Distill ThorNet-v8-Large -> ThorNet-v8-Fast via KL on all 4 AR policy heads + 51-bin HL-Gauss."""
    teacher.eval()
    student = ThorNetV8.from_preset("fast").to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    N = obs_pool.shape[0]
    t0 = time.time()
    print(f"[DISTILL Large->Fast] states={N:,} epochs={epochs} student_params={student.count_params():,}", flush=True)

    for ep in range(1, epochs + 1):
        student.train()
        perm = torch.randperm(N, device=device)
        kl_pi_sum, kl_v_sum, nb = 0.0, 0.0, 0
        for i in range(0, N, batch_size):
            b = perm[i:i + batch_size]
            bo, ba = obs_pool[b], act_pool[b]
            with torch.no_grad():
                t_lm, t_lt, t_ll, t_lw, t_vl, _ = teacher.forward_teacher_forced(bo, ba)
            s_lm, s_lt, s_ll, s_lw, s_vl, _ = student.forward_teacher_forced(bo, ba)

            alive = (bo[:, :3, 0] > 0.5).float()
            denom = alive.sum().clamp_min(1.0)

            def kl_head(s_log, t_log):
                tp = F.softmax(t_log.float() / temp, dim=-1)
                slp = F.log_softmax(s_log.float() / temp, dim=-1)
                tlp = F.log_softmax(t_log.float() / temp, dim=-1)
                return ((tp * (tlp - slp)).sum(dim=-1) * alive).sum() / denom * (temp * temp)

            l_pi = kl_head(s_lm, t_lm) + kl_head(s_lt, t_lt) + kl_head(s_ll, t_ll) + 0.6 * kl_head(s_lw, t_lw)
            t_vp = F.softmax(t_vl.float(), dim=-1)
            l_v = (t_vp * (F.log_softmax(t_vl.float(), dim=-1) - F.log_softmax(s_vl.float(), dim=-1))).sum(dim=-1).mean()

            opt.zero_grad(set_to_none=True)
            (l_pi + 1.5 * l_v).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            kl_pi_sum += l_pi.item()
            kl_v_sum += l_v.item()
            nb += 1
        sched.step()
        if ep in (1, epochs // 2, epochs):
            print(f"  [DISTILL ep={ep:2d}/{epochs}] kl_pi={kl_pi_sum/max(1,nb):.4f} kl_hlv={kl_v_sum/max(1,nb):.4f}", flush=True)
    print(f"[DISTILL DONE] Finished in {time.time() - t0:.1f}s", flush=True)
    return student.eval()


class GpuV8ReplayBuffer:
    def __init__(self, cap: int, device: torch.device):
        self.cap = cap
        self.device = device
        self.size = 0
        self.ptr = 0
        self.obs = torch.zeros((cap, V8_TOKENS, V8_FEAT_DIM), device=device, dtype=torch.float32)
        self.act = torch.zeros((cap, 3, 4), device=device, dtype=torch.int64)
        self.val = torch.zeros((cap,), device=device, dtype=torch.float32)

    @torch.no_grad()
    def add(self, obs: torch.Tensor, act: torch.Tensor, val: torch.Tensor):
        n = obs.shape[0]
        if n == 0:
            return
        if n >= self.cap:
            self.obs.copy_(obs[-self.cap:])
            self.act.copy_(act[-self.cap:])
            self.val.copy_(val[-self.cap:])
            self.size = self.cap
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.cap:
            self.obs[self.ptr:end].copy_(obs)
            self.act[self.ptr:end].copy_(act)
            self.val[self.ptr:end].copy_(val)
        else:
            first = self.cap - self.ptr
            self.obs[self.ptr:].copy_(obs[:first])
            self.act[self.ptr:].copy_(act[:first])
            self.val[self.ptr:].copy_(val[:first])
            rem = n - first
            self.obs[:rem].copy_(obs[first:])
            self.act[:rem].copy_(act[first:])
            self.val[:rem].copy_(val[first:])
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, bs: int):
        idx = torch.randint(0, self.size, (bs,), device=self.device)
        return self.obs[idx], self.act[idx], self.val[idx]


def run_warmstart_bc(net: ThorNetV8, bc_path: str, device: torch.device, epochs: int = 25, lr: float = 1.5e-3):
    if not bc_path or not os.path.exists(bc_path):
        print("[BC v8] No warm-start dataset found, skipping BC.", flush=True)
        return
    t0 = time.time()
    raw = np.fromfile(bc_path, dtype=np.float32).reshape(-1, BC_RECORD_FLOATS)
    N = raw.shape[0]
    n_val = max(500, int(N * 0.10))
    va, tr = raw[-n_val:], raw[:-n_val]

    def to_tensors(arr):
        obs = torch.from_numpy(arr[:, :288].copy()).view(-1, V8_TOKENS, V8_FEAT_DIM).to(device)
        act = torch.from_numpy(arr[:, 288:300].copy()).long().view(-1, 3, 4).to(device)
        val = torch.from_numpy(arr[:, 300].copy()).to(device)
        return obs, act, val

    o_tr, a_tr, v_tr = to_tensors(tr)
    o_va, a_va, v_va = to_tensors(va)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    bs = 512

    print(f"[BC v8] train={o_tr.shape[0]:,} val={o_va.shape[0]:,} epochs={epochs}", flush=True)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(o_tr.shape[0], device=device)
        for i in range(0, o_tr.shape[0], bs):
            b = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            l_pi, l_v, _ = compute_v8_loss(net, o_tr[b], a_tr[b], v_tr[b])
            (l_pi + 1.2 * l_v).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in (1, max(1, epochs // 2), epochs):
            net.eval()
            with torch.no_grad():
                vl_pi, vl_v, stats_bc = compute_v8_loss(net, o_va, a_va, v_va)
                ma, ta, la, wa, vmse = stats_bc[:5]
            print(
                f"  [BC v8 ep={ep:2d}/{epochs}] val_pi={vl_pi.item():.3f} val_hlv={vl_v.item():.3f} mse={vmse:.4f} | "
                f"mv={ma*100:.1f}% tgt={ta*100:.1f}% lead={la*100:.1f}% wep={wa*100:.1f}%",
                flush=True,
            )
    print(f"[BC v8 DONE] Finished in {time.time() - t0:.1f}s", flush=True)


def train_rl_gpu(args):
    from cuda_env import CudaVecThorvariumEnv

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    net = ThorNetV8.from_preset(args.preset).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2e-4)
    start_iter = 0
    total_steps = 0
    total_evals = 0
    league: deque[ThorNetV8] = deque(maxlen=16)

    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        start_iter = int(ckpt.get("iter", 0))
        total_steps = int(ckpt.get("steps", 0))
        total_evals = int(ckpt.get("evals", 0))
        for sd in ckpt.get("league", []):
            m = ThorNetV8.from_preset(args.preset).to(device)
            m.load_state_dict(sd)
            m.eval()
            league.append(m)
        print(f"[RESUME v8:{args.preset}] iter={start_iter} steps={total_steps:,} evals={total_evals:,} league={len(league)}", flush=True)
    else:
        run_warmstart_bc(net, args.bc_data, device, epochs=args.bc_epochs, lr=1.5e-3)
        os.makedirs(args.out_dir, exist_ok=True)
        net.export_binary(os.path.join(args.out_dir, f"thornet_v8_{args.preset}_bc.json"), meta={"stage": "bc_only", "preset": args.preset})

    if len(league) == 0:
        league.append(copy.deepcopy(net).eval())

    env = CudaVecThorvariumEnv(num_envs=args.num_envs, verbose=False)
    env.reset_gpu(opp_mode=3, base_seed=args.seed)
    obs_own, obs_opp = env.get_obs_v8_gpu()

    N = args.num_envs
    K = args.k_cands
    M = args.m_cands
    league_envs = int(N * 0.40)
    gamma = args.gamma
    shaping = args.shaping

    buf = GpuV8ReplayBuffer(cap=220000, device=device)
    MAX_EP = 38
    ep_obs = torch.zeros((N, MAX_EP, V8_TOKENS, V8_FEAT_DIM), device=device)
    ep_act = torch.zeros((N, MAX_EP, 3, 4), device=device, dtype=torch.int64)
    ep_eqv = torch.zeros((N, MAX_EP), device=device)
    ep_len = torch.zeros((N,), device=device, dtype=torch.long)
    env_arange = torch.arange(N, device=device)

    t0 = time.time()
    total_sec = args.minutes * 60.0
    deadline = t0 + total_sec
    os.makedirs(args.out_dir, exist_ok=True)
    snap_dir = os.path.join(args.out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "metrics_v8.csv")
    csv_new = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if csv_new:
        csv_writer.writerow([
            "iter", "elapsed_min", "lr", "steps", "evals", "buf_size",
            "L_pi", "L_hlv", "v_mse", "ent_move", "ent_wep", "avg_uniq_move0",
            "league_wr", "eq_v_mean", "eq_v_abs", "wep_alt_frac",
            "c0_mse", "c1_mse", "c2_mse",
        ])
    milestones = [0.25, 0.50, 0.75]
    saved_milestones = set()
    print(
        f"[ThorNet-v8:{args.preset} RL GPU] params={net.count_params():,} envs={N} KxM={K}x{M} "
        f"h2_top={args.h2_top} league_envs={league_envs} minutes={args.minutes:.1f}",
        flush=True,
    )

    it = start_iter
    wins_l = deque(maxlen=400)
    while time.time() < deadline:
        it += 1
        # Wall-clock Cosine LR decay (lr -> 0.1 * lr)
        prog = min(1.0, (time.time() - t0) / max(1.0, total_sec))
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        net.eval()
        with torch.no_grad():
            own_k, _ = net.sample_k_unique(obs_own, k_samples=K, temp=1.05, used_penalty=0.8)
            opp_m, _ = net.sample_k_unique(obs_opp, k_samples=M, temp=1.05, used_penalty=0.8)

            if league_envs > 0 and len(league) > 0:
                lp = league[it % len(league)]
                opp_m[:league_envs], _ = lp.sample_k_unique(obs_opp[:league_envs], k_samples=M, temp=1.0, used_penalty=0.8)

            o_own_km, o_opp_km, rew_km, done_km = env.eval_pairs_v8_gpu(own_k, opp_m, shaping_weight=shaping)
            total_evals += N * K * M

            _, _, _, v_o = net.encode(o_own_km.reshape(-1, V8_TOKENS, V8_FEAT_DIM))
            _, _, _, v_e = net.encode(o_opp_km.reshape(-1, V8_TOKENS, V8_FEAT_DIM))
            v_leaf = (0.5 * (v_o - v_e)).view(N, K, M)
            q_mat = rew_km + (1.0 - done_km.float()) * gamma * v_leaf

            if args.h2_top > 0:
                pi_o1, pi_e1, _ = batched_cfr_plus(q_mat, iters=16)
                pair_prob = (pi_o1.unsqueeze(2) * pi_e1.unsqueeze(1)).view(N, K * M)
                P = min(args.h2_top, K * M)
                top_flat = pair_prob.topk(P, dim=-1).indices
                top_k = top_flat // M
                top_m = top_flat % M

                own_t1 = own_k.gather(1, top_k.unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                opp_t1 = opp_m.gather(1, top_m.unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                o1_own_p = o_own_km.view(N, K * M, V8_TOKENS, V8_FEAT_DIM).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, V8_TOKENS, V8_FEAT_DIM))
                o1_opp_p = o_opp_km.view(N, K * M, V8_TOKENS, V8_FEAT_DIM).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, V8_TOKENS, V8_FEAT_DIM))

                own_t2, _ = net.sample_k_unique(o1_own_p.reshape(-1, V8_TOKENS, V8_FEAT_DIM), k_samples=1, temp=0.0)
                opp_t2, _ = net.sample_k_unique(o1_opp_p.reshape(-1, V8_TOKENS, V8_FEAT_DIM), k_samples=1, temp=0.0)
                o2_own, o2_opp, r2, d2 = env.eval_pairs_v8_h2_gpu(
                    own_t1, opp_t1, own_t2[:, 0].view(N, P, 3, 4), opp_t2[:, 0].view(N, P, 3, 4), shaping_weight=shaping
                )
                total_evals += N * P
                _, _, _, v2_o = net.encode(o2_own.reshape(-1, V8_TOKENS, V8_FEAT_DIM))
                _, _, _, v2_e = net.encode(o2_opp.reshape(-1, V8_TOKENS, V8_FEAT_DIM))
                v2_leaf = (0.5 * (v2_o - v2_e)).view(N, P)
                q2_p = r2 + (1.0 - d2.float()) * gamma * v2_leaf

                d1_p = done_km.view(N, K * M).gather(1, top_flat).float()
                r1_p = rew_km.view(N, K * M).gather(1, top_flat)
                q_h2_p = r1_p + (1.0 - d1_p) * gamma * q2_p
                q_flat = q_mat.view(N, K * M).clone()
                q_old_p = q_flat.gather(1, top_flat)
                q_flat.scatter_(1, top_flat, 0.5 * q_old_p + 0.5 * q_h2_p)
                q_mat = q_flat.view(N, K, M)

            pi_own, pi_opp, eq_v = batched_cfr_plus(q_mat, iters=24)
            idx_o = torch.multinomial(pi_own.clamp_min(1e-6), 1).squeeze(-1)
            idx_e = torch.multinomial(pi_opp.clamp_min(1e-6), 1).squeeze(-1)
            chosen_own = own_k[env_arange, idx_o]
            chosen_opp = opp_m[env_arange, idx_e]

            pos = ep_len.clamp_max(MAX_EP - 1)
            ep_obs[env_arange, pos] = obs_own
            ep_act[env_arange, pos] = chosen_own.long()
            ep_eqv[env_arange, pos] = eq_v.clamp(-1.0, 1.0)
            ep_len += 1

            obs_own, obs_opp, rew, done, win = env.step_v8_selfplay_gpu(
                chosen_own, chosen_opp, shaping_weight=shaping, next_seed=args.seed + it * 997
            )
            total_steps += N

            done_ids = torch.nonzero(done > 0, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                ol, al, vl = [], [], []
                for ei_t in done_ids:
                    ei = int(ei_t.item())
                    L = int(min(ep_len[ei].item(), MAX_EP))
                    if L <= 0:
                        continue
                    z = float(rew[ei].item())
                    if ei < league_envs:
                        wins_l.append(1.0 if int(win[ei].item()) > 0 else (0.5 if int(win[ei].item()) == 0 else 0.0))
                    steps_to_end = torch.arange(L - 1, -1, -1, device=device, dtype=torch.float32)
                    z_disc = z * torch.pow(torch.tensor(gamma, device=device), steps_to_end)
                    v_tgt = (0.70 * z_disc + 0.30 * ep_eqv[ei, :L]).clamp(-1.0, 1.0)
                    ol.append(ep_obs[ei, :L])
                    al.append(ep_act[ei, :L])
                    vl.append(v_tgt)
                    ep_len[ei] = 0
                if ol:
                    buf.add(torch.cat(ol, 0), torch.cat(al, 0), torch.cat(vl, 0))

        l_pi_v, l_val_v, v_mse = 0.0, 0.0, 0.0
        ent_mv_v, ent_wp_v, wep_alt_v = 0.0, 0.0, 0.0
        c0_m, c1_m, c2_m = float("nan"), float("nan"), float("nan")
        if buf.size >= args.batch_size:
            net.train()
            c0_l, c1_l, c2_l = [], [], []
            for _ in range(args.grad_steps):
                bo, ba, bv = buf.sample(args.batch_size)
                opt.zero_grad(set_to_none=True)
                l_pi, l_v, st_b = compute_v8_loss(net, bo, ba, bv, ent_coef=args.ent_coef)
                (l_pi + 1.2 * l_v).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                l_pi_v += l_pi.item()
                l_val_v += l_v.item()
                v_mse += st_b[4]
                ent_mv_v += st_b[5]
                ent_wp_v += st_b[6]
                wep_alt_v += st_b[7]
                if not math.isnan(st_b[8]): c0_l.append(st_b[8])
                if not math.isnan(st_b[9]): c1_l.append(st_b[9])
                if not math.isnan(st_b[10]): c2_l.append(st_b[10])
            l_pi_v /= args.grad_steps
            l_val_v /= args.grad_steps
            v_mse /= args.grad_steps
            ent_mv_v /= args.grad_steps
            ent_wp_v /= args.grad_steps
            wep_alt_v /= args.grad_steps
            c0_m = float(np.mean(c0_l)) if c0_l else float("nan")
            c1_m = float(np.mean(c1_l)) if c1_l else float("nan")
            c2_m = float(np.mean(c2_l)) if c2_l else float("nan")

        if it % 50 == 0:
            league.append(copy.deepcopy(net).eval())

        # Save milestone snapshots at 25%, 50%, 75% for offline CPU Arena curve!
        for ms in milestones:
            if prog >= ms and ms not in saved_milestones:
                saved_milestones.add(ms)
                pct = int(ms * 100)
                net.export_binary(
                    os.path.join(snap_dir, f"snap_{pct}pct.json"),
                    meta={"preset": args.preset, "pct": pct, "iter": it, "steps": total_steps, "evals": total_evals},
                )
                print(f"[SNAPSHOT] Exported snap_{pct}pct at iter={it} steps={total_steps:,}", flush=True)

        if it % 20 == 0 or it == start_iter + 1:
            dt_m = (time.time() - t0) / 60.0
            wr = (sum(wins_l) / len(wins_l) * 100.0) if wins_l else 50.0
            # Measure unique Ship-0 moves across K candidates on first 64 envs
            m0_cpu = own_k[:min(64, N), :, 0, 0].cpu().numpy()
            avg_uniq = float(np.mean([len(set(row.tolist())) for row in m0_cpu]))
            eq_mean = float(eq_v.mean().item())
            eq_abs = float(eq_v.abs().mean().item())
            csv_writer.writerow([
                it, f"{dt_m:.2f}", f"{cur_lr:.2e}", total_steps, total_evals, buf.size,
                f"{l_pi_v:.4f}", f"{l_val_v:.4f}", f"{v_mse:.4f}",
                f"{ent_mv_v:.4f}", f"{ent_wp_v:.4f}", f"{avg_uniq:.2f}",
                f"{wr:.1f}", f"{eq_mean:+.4f}", f"{eq_abs:.4f}", f"{wep_alt_v:.4f}",
                f"{c0_m:.4f}" if not math.isnan(c0_m) else "",
                f"{c1_m:.4f}" if not math.isnan(c1_m) else "",
                f"{c2_m:.4f}" if not math.isnan(c2_m) else "",
            ])
            csv_file.flush()
            print(
                f"[v8:{args.preset} it={it:4d} | {dt_m:4.1f}m | lr={cur_lr:.1e}] steps={total_steps:,} "
                f"evals={total_evals:,} buf={buf.size:,} L_pi={l_pi_v:.3f} L_hlv={l_val_v:.3f} "
                f"mse={v_mse:.4f} (C0={c0_m:.3f} C1={c1_m:.3f} C2={c2_m:.3f}) uniq={avg_uniq:.2f}/{K} leagueWR={wr:.0f}%",
                flush=True,
            )

        if it % 100 == 0:
            save_v8(args, net, opt, league, it, total_steps, total_evals)

    save_v8(args, net, opt, league, it, total_steps, total_evals)
    net.export_binary(
        os.path.join(snap_dir, "snap_100pct.json"),
        meta={"preset": args.preset, "pct": 100, "iter": it, "steps": total_steps, "evals": total_evals},
    )
    csv_file.close()

    # Export offline CPU analysis probe dataset (up to 2,000 real self-play states)
    if buf.size > 0:
        n_probe = min(buf.size, 2000)
        p_idx = torch.randperm(buf.size, device=device)[:n_probe]
        p_obs = buf.obs[p_idx]
        p_act = buf.act[p_idx]
        p_val = buf.val[p_idx]
        net.eval()
        with torch.no_grad():
            _, _, _, p_pred = net.encode(p_obs)
        np.savez_compressed(
            os.path.join(args.out_dir, "eval_probe_samples.npz"),
            obs=p_obs.cpu().numpy().astype(np.float16),
            act=p_act.cpu().numpy().astype(np.int16),
            val_tgt=p_val.cpu().numpy().astype(np.float32),
            pred_v=p_pred.cpu().numpy().astype(np.float32),
        )
        print(f"[TELEMETRY] Saved eval_probe_samples.npz ({n_probe} states) + metrics_v8.csv", flush=True)

    # Automatic Teacher -> Student distillation at the end of a "large" run!
    if args.preset == "large" and args.auto_distill and buf.size >= 4096:
        n_d = min(buf.size, 140000)
        student = distill_large_to_fast(
            net, buf.obs[:n_d], buf.act[:n_d], device=device, epochs=args.distill_epochs
        )
        student.export_binary(
            os.path.join(args.out_dir, "thornet_v8_fast.json"),
            meta={"distilled_from": "large", "iter": it, "steps": total_steps, "evals": total_evals},
        )

    env.close()
    print(f"[DONE v8] Saved exports in {args.out_dir}", flush=True)


def save_v8(args, net, opt, league, it, steps, evals):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({
        "preset": args.preset,
        "iter": it,
        "steps": steps,
        "evals": evals,
        "net": net.state_dict(),
        "opt": opt.state_dict(),
        "league": [m.state_dict() for m in league],
    }, args.checkpoint)
    net.export_binary(
        os.path.join(args.out_dir, f"thornet_v8_{args.preset}.json"),
        meta={"preset": args.preset, "iter": it, "steps": steps, "evals": evals, "gamma": args.gamma, "shaping": args.shaping},
    )


def smoke_cpu():
    import tempfile
    torch.manual_seed(42)
    teacher = ThorNetV8.from_preset("large")
    obs = torch.zeros((32, V8_TOKENS, V8_FEAT_DIM))
    obs[:, :6, 0] = 1.0
    obs[:, 6:11, 0] = 1.0
    obs[:, 6:11, 3:5] = 0.08  # asteroid AABB half-extents
    obs[10:20, 0, 22] = 1.0   # C1 samples
    obs[20:, 0, 23] = 1.0     # C2 samples
    acts, v = teacher.sample_k_unique(obs, k_samples=6, temp=1.1)
    uniq_counts = [len(set(acts[b, :, 0, 0].tolist())) for b in range(32)]
    val_tgt = torch.linspace(-0.8, 0.8, 32)
    l_pi, l_v, stats = compute_v8_loss(teacher, obs, acts[:, 0].long(), val_tgt)
    (l_pi + l_v).backward()
    student = distill_large_to_fast(teacher, obs, acts[:, 0].long(), device=torch.device("cpu"), epochs=2, batch_size=16)

    with tempfile.TemporaryDirectory() as td:
        csv_p = os.path.join(td, "metrics_v8.csv")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "iter", "elapsed_min", "lr", "steps", "evals", "buf_size",
                "L_pi", "L_hlv", "v_mse", "ent_move", "ent_wep", "avg_uniq_move0",
                "league_wr", "eq_v_mean", "eq_v_abs", "wep_alt_frac",
                "c0_mse", "c1_mse", "c2_mse",
            ])
            w.writerow([
                20, "0.5", "5.0e-04", 5120, 184320, 1024,
                f"{l_pi.item():.4f}", f"{l_v.item():.4f}", f"{stats[4]:.4f}",
                f"{stats[5]:.4f}", f"{stats[6]:.4f}", f"{np.mean(uniq_counts):.2f}",
                "52.0", "+0.01", "0.12", f"{stats[7]:.4f}",
                f"{stats[8]:.4f}", f"{stats[9]:.4f}", f"{stats[10]:.4f}",
            ])
        np.savez_compressed(
            os.path.join(td, "eval_probe_samples.npz"),
            obs=obs.numpy().astype(np.float16),
            act=acts[:, 0].numpy().astype(np.int16),
            val_tgt=val_tgt.numpy().astype(np.float32),
            pred_v=v.numpy().astype(np.float32),
        )
        import subprocess
        subprocess.run([os.path.join(os.path.dirname(os.path.dirname(__file__)), ".venv/bin/python"),
                        os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts/analyze_v8_run.py"), td], check=True)
    print(
        f"[SMOKE v8 CPU OK] large={teacher.count_params():,} fast={student.count_params():,} "
        f"avg_uniq_move0={np.mean(uniq_counts):.2f}/6.0 l_pi={l_pi.item():.3f} l_hlv={l_v.item():.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--preset", type=str, default="large", choices=["fast", "large"])
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--k-cands", type=int, default=6)
    ap.add_argument("--m-cands", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=55.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-steps", type=int, default=4)
    ap.add_argument("--h2-top", type=int, default=6)
    ap.add_argument("--ent-coef", type=float, default=0.008)
    ap.add_argument("--bc-data", type=str, default="")
    ap.add_argument("--bc-epochs", type=int, default=25)
    ap.add_argument("--auto-distill", action="store_true", default=True)
    ap.add_argument("--distill-epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="out_thornet_v8")
    ap.add_argument("--checkpoint", type=str, default="out_thornet_v8/thornet_v8.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke_cpu:
        smoke_cpu()
        return
    train_rl_gpu(args)


if __name__ == "__main__":
    main()
