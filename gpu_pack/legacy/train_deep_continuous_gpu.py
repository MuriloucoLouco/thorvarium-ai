"""
Thorvarium 2 — Phase 4: Deep H=5 Continuous Search Trainer (100% GPU-Resident)

Trains two specialized compact models for deep search:
  1. FastRolloutPolicy [116 -> 64 -> 24] (9,048 params, 36.2 KB SMEM):
     Outputs per HP-sorted ship: [dx, dy, tgt0, tgt1, tgt2, lead_x, lead_y, weapon_logit].
     Zero MSE mode-averaging (discrete 3-way target + continuous lead + move + weapon).
  2. DeepValueNet [116 -> 128 -> 64 -> 1] (23,297 params, CompactMLP AVX2-ready):
     Trained with shaping=0.0, gamma=0.99 on real episode outcomes + H=5 Nash values.

Runs 100% in GPU VRAM via `thorvarium_cuda.cu` (`k_rollout_horizon_continuous`).
"""
import argparse
import copy
import json
import math
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 116
POL_HIDDEN = 64
POL_OUT = 24
POL_PARAMS = FEAT_DIM * POL_HIDDEN + POL_HIDDEN + POL_HIDDEN * POL_OUT + POL_OUT  # 9048


class FastRolloutPolicy(nn.Module):
    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = POL_HIDDEN, out_dim: int = POL_OUT):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        return self.fc2(h)

    @torch.no_grad()
    def flat_weights(self) -> torch.Tensor:
        return torch.cat([
            self.fc1.weight.detach().reshape(-1),
            self.fc1.bias.detach().reshape(-1),
            self.fc2.weight.detach().reshape(-1),
            self.fc2.bias.detach().reshape(-1),
        ]).contiguous()

    def export_json(self, path: str, meta: dict | None = None):
        flat = self.flat_weights().cpu().numpy().tolist()
        payload = {
            "version": 1,
            "type": "fast_rollout_policy_116",
            "sizes": [FEAT_DIM, POL_HIDDEN, POL_OUT],
            "param_count": len(flat),
            "params": [round(float(v), 5) for v in flat],
            "meta": meta or {},
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)


class DeepValueNet(nn.Module):
    """CompactMLP-compatible [116 -> 128 -> 64 -> 1] with tanh activations (matches C++ NnueNet AVX2)."""
    def __init__(self, in_dim: int = FEAT_DIM, h1: int = 128, h2: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)
        for m in (self.fc1, self.fc2):
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.fc3.weight, gain=0.1)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return torch.tanh(self.fc3(h)).squeeze(-1)

    @torch.no_grad()
    def flat_weights(self) -> torch.Tensor:
        return torch.cat([
            self.fc1.weight.detach().reshape(-1),
            self.fc1.bias.detach().reshape(-1),
            self.fc2.weight.detach().reshape(-1),
            self.fc2.bias.detach().reshape(-1),
            self.fc3.weight.detach().reshape(-1),
            self.fc3.bias.detach().reshape(-1),
        ]).contiguous()

    def export_json(self, path: str, meta: dict | None = None):
        flat = self.flat_weights().cpu().numpy().tolist()
        payload = {
            "version": 10,
            "source": "deep_continuous_h5_gpu",
            "feature_dim": FEAT_DIM,
            "arch": [FEAT_DIM, 128, 64, 1],
            "meta": meta or {},
            "network": {
                "sizes": [FEAT_DIM, 128, 64, 1],
                "param_count": len(flat),
                "params": [round(float(v), 5) for v in flat],
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)


@torch.no_grad()
def batched_cfr_plus(payoff: torch.Tensor, iters: int = 24):
    """
    Batched CFR+ for zero-sum matrix games.
    payoff: [N, K, M] from row player's perspective.
    Returns: row_strat [N, K], col_strat [N, M], eq_val [N].
    """
    N, K, M = payoff.shape
    dev = payoff.device
    reg_r = torch.zeros((N, K), device=dev, dtype=torch.float32)
    reg_c = torch.zeros((N, M), device=dev, dtype=torch.float32)
    sum_r = torch.zeros((N, K), device=dev, dtype=torch.float32)
    sum_c = torch.zeros((N, M), device=dev, dtype=torch.float32)
    p = payoff.float()

    for t in range(1, iters + 1):
        sr = reg_r.sum(dim=-1, keepdim=True)
        pi_r = torch.where(sr > 1e-8, reg_r / sr.clamp_min(1e-8), torch.full_like(reg_r, 1.0 / K))
        sc = reg_c.sum(dim=-1, keepdim=True)
        pi_c = torch.where(sc > 1e-8, reg_c / sc.clamp_min(1e-8), torch.full_like(reg_c, 1.0 / M))

        # Row utility under pi_c: [N, K]
        u_r = torch.bmm(p, pi_c.unsqueeze(-1)).squeeze(-1)
        v_r = (pi_r * u_r).sum(dim=-1, keepdim=True)
        reg_r = (reg_r + (u_r - v_r)).clamp_min(0.0)

        # Col utility (minimizes p, so maximizes -p) under pi_r: [N, M]
        u_c = -torch.bmm(pi_r.unsqueeze(1), p).squeeze(1)
        v_c = (pi_c * u_c).sum(dim=-1, keepdim=True)
        reg_c = (reg_c + (u_c - v_c)).clamp_min(0.0)

        w = float(t)
        sum_r.add_(pi_r, alpha=w)
        sum_c.add_(pi_c, alpha=w)

    row_strat = sum_r / sum_r.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    col_strat = sum_c / sum_c.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    eq_val = torch.bmm(row_strat.unsqueeze(1), torch.bmm(p, col_strat.unsqueeze(-1))).squeeze(-1).squeeze(-1)
    return row_strat, col_strat, eq_val


@torch.no_grad()
def sample_candidates(
    policy: FastRolloutPolicy,
    feat: torch.Tensor,
    K: int,
    noise_scale: float = 0.55,
) -> torch.Tensor:
    """
    Generate K diverse continuous action candidates [N, K, 24] from FastRolloutPolicy.
    Candidate 0 is deterministic policy mean; candidates 1..K-1 explore moves, targets, leads, and weapon flips.
    """
    N = feat.shape[0]
    mu = policy(feat)  # [N, 24]
    cands = mu.unsqueeze(1).expand(N, K, POL_OUT).clone()
    if K <= 1:
        return cands

    # Structured exploration noise on candidates 1..K-1
    noise = torch.randn((N, K - 1, 3, 8), device=feat.device, dtype=feat.dtype)
    view = cands[:, 1:].view(N, K - 1, 3, 8)
    # Move (dx, dy)
    view[..., 0:2] += noise[..., 0:2] * (noise_scale * 1.15)
    # Target logits (3-way) — larger noise encourages trying all 3 enemy ships (Finish Kill / focus fire)
    view[..., 2:5] += noise[..., 2:5] * (noise_scale * 2.2)
    # Continuous lead (lx, ly) — explores zoning/intercept/between-ships shots
    view[..., 5:7] += noise[..., 5:7] * (noise_scale * 1.15)
    # Weapon logit — explores arma1 vs arma2 (Cloak/EMP/Grenade/Shield)
    view[..., 7] += noise[..., 7] * (noise_scale * 1.8)

    # Guarantee at least one candidate explicitly flips weapon choice for exploration
    if K >= 3:
        cands[:, K - 1, 7::8] = -mu[:, 7::8] - 0.5 * torch.sign(mu[:, 7::8] + 1e-4)
    # Guarantee at least one candidate has broader move/lead exploration
    if K >= 4:
        wide = cands[:, K - 2].view(N, 3, 8)
        wide[..., 0:2] = torch.randn((N, 3, 2), device=feat.device) * 1.2
        wide[..., 5:7] = torch.randn((N, 3, 2), device=feat.device) * 0.9

    return cands


def compute_policy_loss(pred: torch.Tensor, target_act: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
    """
    Zero mode-averaging loss for FastRolloutPolicy:
      - Move (0,1): SmoothL1 on tanh
      - Target (2,3,4): CrossEntropy on discrete argmax target (masked to live enemies!)
      - Lead (5,6): SmoothL1 on tanh
      - Weapon (7): BCEWithLogits on (target_weapon >= 0)
    Masked by own ship alive indicator (feat[:, 8 + s*10] > 0.5).
    """
    B = pred.shape[0]
    p = pred.view(B, 3, 8)
    t = target_act.view(B, 3, 8)

    own_alive = torch.stack([feat[:, 8 + s * 10] > 0.5 for s in range(3)], dim=1).float()  # [B, 3]
    opp_alive = torch.stack([feat[:, 38 + j * 10] > 0.5 for j in range(3)], dim=1)  # [B, 3]
    denom = own_alive.sum().clamp_min(1.0)

    # Move loss
    l_move = F.smooth_l1_loss(torch.tanh(p[..., 0:2]), torch.tanh(t[..., 0:2]), reduction="none").mean(dim=-1)
    l_move = (l_move * own_alive).sum() / denom

    # Lead loss
    l_lead = F.smooth_l1_loss(torch.tanh(p[..., 5:7]), torch.tanh(t[..., 5:7]), reduction="none").mean(dim=-1)
    l_lead = (l_lead * own_alive).sum() / denom

    # Discrete 3-way target loss (mask dead enemies to -1e4 before argmax)
    opp_mask = opp_alive.unsqueeze(1).expand(B, 3, 3)
    t_tgt_masked = t[..., 2:5].masked_fill(~opp_mask, -1e4)
    tgt_idx = t_tgt_masked.argmax(dim=-1)  # [B, 3]
    p_tgt_masked = p[..., 2:5].masked_fill(~opp_mask, -1e4)
    has_opp = opp_alive.any(dim=-1, keepdim=True).float()
    l_tgt = F.cross_entropy(p_tgt_masked.reshape(-1, 3), tgt_idx.reshape(-1), reduction="none").view(B, 3)
    l_tgt = (l_tgt * own_alive * has_opp).sum() / denom

    # Weapon choice loss
    w_tgt = (t[..., 7] >= 0.0).float()
    l_wep = F.binary_cross_entropy_with_logits(p[..., 7], w_tgt, reduction="none")
    l_wep = (l_wep * own_alive).sum() / denom

    return 1.2 * l_move + 1.0 * l_tgt + 1.2 * l_lead + 0.6 * l_wep


class GpuReplayBuffer:
    """100% GPU-resident ring buffer for (feat116, target_val, target_act, round_norm)."""
    def __init__(self, capacity: int, device: torch.device):
        self.cap = capacity
        self.device = device
        self.size = 0
        self.ptr = 0
        self.feat = torch.zeros((capacity, FEAT_DIM), device=device, dtype=torch.float32)
        self.val = torch.zeros((capacity,), device=device, dtype=torch.float32)
        self.act = torch.zeros((capacity, POL_OUT), device=device, dtype=torch.float32)
        self.rnd = torch.zeros((capacity,), device=device, dtype=torch.float32)

    @torch.no_grad()
    def add_batch(self, feat: torch.Tensor, val: torch.Tensor, act: torch.Tensor, rnd: torch.Tensor):
        n = feat.shape[0]
        if n == 0:
            return
        if n >= self.cap:
            self.feat.copy_(feat[-self.cap:])
            self.val.copy_(val[-self.cap:])
            self.act.copy_(act[-self.cap:])
            self.rnd.copy_(rnd[-self.cap:])
            self.size = self.cap
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.cap:
            self.feat[self.ptr:end].copy_(feat)
            self.val[self.ptr:end].copy_(val)
            self.act[self.ptr:end].copy_(act)
            self.rnd[self.ptr:end].copy_(rnd)
        else:
            first = self.cap - self.ptr
            self.feat[self.ptr:].copy_(feat[:first])
            self.val[self.ptr:].copy_(val[:first])
            self.act[self.ptr:].copy_(act[:first])
            self.rnd[self.ptr:].copy_(rnd[:first])
            rem = n - first
            self.feat[:rem].copy_(feat[first:])
            self.val[:rem].copy_(val[first:])
            self.act[:rem].copy_(act[first:])
            self.rnd[:rem].copy_(rnd[first:])
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.feat[idx], self.val[idx], self.act[idx], self.rnd[idx]


def train_loop(args):
    from cuda_env import CudaVecThorvariumEnv

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = FastRolloutPolicy().to(device)
    value_net = DeepValueNet().to(device)
    opt_pol = torch.optim.AdamW(policy.parameters(), lr=args.lr_policy, weight_decay=1e-4)
    opt_val = torch.optim.AdamW(value_net.parameters(), lr=args.lr_value, weight_decay=1e-4)

    start_iter = 0
    total_env_steps = 0
    total_rollout_turns = 0
    league_policies: deque[FastRolloutPolicy] = deque(maxlen=12)

    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        value_net.load_state_dict(ckpt["value_net"])
        opt_pol.load_state_dict(ckpt["opt_pol"])
        opt_val.load_state_dict(ckpt["opt_val"])
        start_iter = int(ckpt.get("iter", 0))
        total_env_steps = int(ckpt.get("env_steps", 0))
        total_rollout_turns = int(ckpt.get("rollout_turns", 0))
        for sd in ckpt.get("league", []):
            lp = FastRolloutPolicy().to(device)
            lp.load_state_dict(sd)
            lp.eval()
            league_policies.append(lp)
        print(f"[RESUME] iter={start_iter} env_steps={total_env_steps:,} rollout_turns={total_rollout_turns:,} league={len(league_policies)}", flush=True)

    # Snapshot initial policy for league diversity
    if len(league_policies) == 0:
        lp0 = copy.deepcopy(policy).eval()
        league_policies.append(lp0)

    env = CudaVecThorvariumEnv(num_envs=args.num_envs, verbose=False)
    env.reset_gpu(opp_mode=3, base_seed=args.seed)
    feat_own, feat_opp = env.get_features_116_gpu()

    N = args.num_envs
    K = args.k_cands
    M = args.m_cands
    P = K * M
    H = args.horizon
    gamma = args.gamma
    shaping = args.shaping
    league_envs = int(N * args.league_frac)

    buf = GpuReplayBuffer(capacity=args.replay_cap, device=device)

    # Per-env episode trajectory buffers on GPU (max 36 turns per game)
    MAX_EP = 38
    ep_feat = torch.zeros((N, MAX_EP, FEAT_DIM), device=device)
    ep_act = torch.zeros((N, MAX_EP, POL_OUT), device=device)
    ep_eqv = torch.zeros((N, MAX_EP), device=device)
    ep_rnd = torch.zeros((N, MAX_EP), device=device)
    ep_len = torch.zeros((N,), device=device, dtype=torch.long)

    # Precomputed index grids for K x M pairing
    idx_k = torch.arange(K, device=device).repeat_interleave(M)  # [P]
    idx_m = torch.arange(M, device=device).repeat(K)             # [P]
    env_arange = torch.arange(N, device=device)

    t0 = time.time()
    deadline = t0 + args.minutes * 60.0
    print(
        f"[Phase4 H={H} GPU] envs={N} (league={league_envs}) KxM={K}x{M} "
        f"gamma={gamma} shaping={shaping} minutes={args.minutes:.1f} "
        f"pol={POL_PARAMS:,} val={sum(p.numel() for p in value_net.parameters()):,}",
        flush=True,
    )

    it = start_iter
    wins_league = deque(maxlen=400)
    while time.time() < deadline:
        it += 1
        elapsed_m = (time.time() - t0) / 60.0
        # Anneal exploration noise gently over time
        prog = min(1.0, elapsed_m / max(1.0, args.minutes))
        noise_scale = args.noise_start * (1.0 - prog) + args.noise_end * prog

        policy.eval()
        value_net.eval()
        with torch.no_grad():
            pol_w = policy.flat_weights()
            own_cands = sample_candidates(policy, feat_own, K, noise_scale=noise_scale)  # [N, K, 24]
            opp_cands = sample_candidates(policy, feat_opp, M, noise_scale=noise_scale)  # [N, M, 24]

            # League opponents on first `league_envs` slots
            if league_envs > 0 and len(league_policies) > 0:
                lp = league_policies[it % len(league_policies)]
                opp_cands[:league_envs] = sample_candidates(lp, feat_opp[:league_envs], M, noise_scale=noise_scale * 0.7)

            own_pairs = own_cands[:, idx_k, :]  # [N, P, 24]
            opp_pairs = opp_cands[:, idx_m, :]  # [N, P, 24]

            # Fused H=5 continuous GPU rollout (100% inside SMEM!)
            f_own_h, f_opp_h, ret_h, done_h, depth_h = env.rollout_continuous_gpu(
                own_pairs, opp_pairs, pol_w, horizon=H, gamma=gamma, shaping_weight=shaping
            )
            total_rollout_turns += int(depth_h.sum().item())

            # Evaluate leaf states with DeepValueNet (antisymmetric average for zero-sum stability!)
            v_own_leaf = value_net(f_own_h.reshape(-1, FEAT_DIM)).view(N, P)
            v_opp_leaf = value_net(f_opp_h.reshape(-1, FEAT_DIM)).view(N, P)
            v_leaf = 0.5 * (v_own_leaf - v_opp_leaf)

            disc_h = torch.pow(torch.tensor(gamma, device=device), depth_h.float())
            q_flat = ret_h + (1.0 - done_h.float()) * disc_h * v_leaf
            q_mat = q_flat.view(N, K, M)

            pi_own, pi_opp, eq_v = batched_cfr_plus(q_mat, iters=24)

            # Sample action to play from Nash distribution
            a_own_idx = torch.multinomial(pi_own.clamp_min(1e-6), 1).squeeze(-1)
            a_opp_idx = torch.multinomial(pi_opp.clamp_min(1e-6), 1).squeeze(-1)
            chosen_own = own_cands[env_arange, a_own_idx]  # [N, 24]
            chosen_opp = opp_cands[env_arange, a_opp_idx]  # [N, 24]

            # Best Nash action for policy distillation target (argmax of Nash distribution)
            best_own_idx = pi_own.argmax(dim=-1)
            target_act_own = own_cands[env_arange, best_own_idx]  # [N, 24]

            # Store current transition in per-env episode buffer BEFORE stepping
            pos = ep_len.clamp_max(MAX_EP - 1)
            ep_feat[env_arange, pos] = feat_own
            ep_act[env_arange, pos] = target_act_own
            ep_eqv[env_arange, pos] = eq_v.clamp(-1.0, 1.0)
            ep_rnd[env_arange, pos] = feat_own[:, 5]  # round / 30
            ep_len += 1

            # Step real environment 1 turn forward
            feat_own, feat_opp, rew, done, win = env.step_continuous_gpu(
                chosen_own, chosen_opp, shaping_weight=shaping, next_seed=args.seed + it * 997
            )
            total_env_steps += N

            # Flush completed episodes into GPU Replay Buffer with pure discounted outcome z * gamma^(T-t)
            done_ids = torch.nonzero(done > 0, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                f_list, v_list, a_list, r_list = [], [], [], []
                for ei_t in done_ids:
                    ei = int(ei_t.item())
                    L = int(min(ep_len[ei].item(), MAX_EP))
                    if L <= 0:
                        continue
                    z = float(rew[ei].item())
                    if ei < league_envs:
                        wins_league.append(1.0 if int(win[ei].item()) > 0 else (0.5 if int(win[ei].item()) == 0 else 0.0))
                    # Discounted terminal outcome from each turn t = 0..L-1 to end L-1
                    steps_to_end = torch.arange(L - 1, -1, -1, device=device, dtype=torch.float32)
                    z_disc = z * torch.pow(torch.tensor(gamma, device=device), steps_to_end)
                    # Blend pure discounted outcome (0.65) + H=5 Nash eq_v (0.35)
                    v_tgt = (0.65 * z_disc + 0.35 * ep_eqv[ei, :L]).clamp(-1.0, 1.0)
                    f_list.append(ep_feat[ei, :L])
                    v_list.append(v_tgt)
                    a_list.append(ep_act[ei, :L])
                    r_list.append(ep_rnd[ei, :L])
                    ep_len[ei] = 0
                if f_list:
                    buf.add_batch(
                        torch.cat(f_list, dim=0),
                        torch.cat(v_list, dim=0),
                        torch.cat(a_list, dim=0),
                        torch.cat(r_list, dim=0),
                    )

        # Train FastRolloutPolicy & DeepValueNet from Replay Buffer
        l_pol_val = 0.0
        l_val_val = 0.0
        early_mse = 0.0
        if buf.size >= args.batch_size:
            policy.train()
            value_net.train()
            for _ in range(args.grad_steps):
                bf, bv, ba, br = buf.sample(args.batch_size)
                # Value net update
                opt_val.zero_grad(set_to_none=True)
                pred_v = value_net(bf)
                loss_v = F.mse_loss(pred_v, bv)
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(value_net.parameters(), 1.0)
                opt_val.step()

                # Policy net update
                opt_pol.zero_grad(set_to_none=True)
                pred_a = policy(bf)
                loss_p = compute_policy_loss(pred_a, ba, bf)
                loss_p.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_pol.step()

                l_val_val += float(loss_v.item())
                l_pol_val += float(loss_p.item())
                with torch.no_grad():
                    early_mask = br <= (3.5 / 30.0)
                    if early_mask.any():
                        early_mse += float(F.mse_loss(pred_v[early_mask], bv[early_mask]).item())
            l_val_val /= args.grad_steps
            l_pol_val /= args.grad_steps
            early_mse /= args.grad_steps

        # Periodically add snapshot to league pool
        if it % args.league_interval == 0:
            league_policies.append(copy.deepcopy(policy).eval())

        if it % args.log_interval == 0 or it == start_iter + 1:
            dt_s = max(1e-3, time.time() - t0)
            tps = (total_rollout_turns) / dt_s
            wr_l = (sum(wins_league) / len(wins_league) * 100.0) if len(wins_league) > 0 else 50.0
            print(
                f"[H={H} it={it:4d} | {elapsed_m:4.1f}m] steps={total_env_steps:,} "
                f"roll_turns={total_rollout_turns:,} ({tps/1e6:.2f}M/s) "
                f"buf={buf.size:,} L_val={l_val_val:.4f} (T1-3={early_mse:.4f}) "
                f"L_pol={l_pol_val:.4f} eqV={eq_v.mean().item():+.3f} leagueWR={wr_l:.0f}%",
                flush=True,
            )

        if it % args.save_interval == 0:
            save_all(args, policy, value_net, opt_pol, opt_val, league_policies, it, total_env_steps, total_rollout_turns)

    save_all(args, policy, value_net, opt_pol, opt_val, league_policies, it, total_env_steps, total_rollout_turns)
    env.close()
    print(f"[DONE] Saved checkpoint & JSON exports in {args.out_dir}", flush=True)


def save_all(args, policy, value_net, opt_pol, opt_val, league_policies, it, env_steps, rollout_turns):
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = {
        "iter": it,
        "env_steps": env_steps,
        "rollout_turns": rollout_turns,
        "policy": policy.state_dict(),
        "value_net": value_net.state_dict(),
        "opt_pol": opt_pol.state_dict(),
        "opt_val": opt_val.state_dict(),
        "league": [lp.state_dict() for lp in league_policies],
    }
    torch.save(ckpt, args.checkpoint)
    meta = {"iter": it, "env_steps": env_steps, "rollout_turns": rollout_turns, "horizon": args.horizon, "gamma": args.gamma, "shaping": args.shaping}
    policy.export_json(os.path.join(args.out_dir, "fast_policy_h5.json"), meta=meta)
    value_net.export_json(os.path.join(args.out_dir, "deep_value_h5.json"), meta=meta)


def smoke_test_cpu():
    """Zero-GPU local CPU sanity check for shapes, losses, CFR+, and JSON export."""
    torch.manual_seed(42)
    pol = FastRolloutPolicy()
    val = DeepValueNet()
    assert pol.flat_weights().numel() == POL_PARAMS, f"Expected {POL_PARAMS}, got {pol.flat_weights().numel()}"
    assert val.flat_weights().numel() == 116 * 128 + 128 + 128 * 64 + 64 + 64 + 1

    feat = torch.zeros((16, FEAT_DIM))
    for s in range(3):
        feat[:, 8 + s * 10] = 1.0
        feat[:, 38 + s * 10] = 1.0
    cands = sample_candidates(pol, feat, K=6)
    assert cands.shape == (16, 6, POL_OUT)
    v = val(feat)
    assert v.shape == (16,) and v.min().item() >= -1.0 and v.max().item() <= 1.0

    # Check CFR+ on Rock-Paper-Scissors
    rps = torch.tensor([[[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]])
    r_s, c_s, eq = batched_cfr_plus(rps, iters=60)
    assert torch.allclose(r_s[0], torch.full((3,), 1.0 / 3.0), atol=0.02), f"RPS row={r_s}"
    assert abs(eq[0].item()) < 0.02

    # Check backward pass on zero mode-averaging loss
    loss = compute_policy_loss(pol(feat), cands[:, 1], feat)
    loss.backward()
    print(f"[SMOKE CPU OK] FastRolloutPolicy={POL_PARAMS} params, DeepValueNet={val.flat_weights().numel()} params, loss={loss.item():.4f}, RPS={r_s[0].tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true", help="Run CPU unit smoke test without CUDA")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--k-cands", type=int, default=6)
    ap.add_argument("--m-cands", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--lr-policy", type=float, default=1.5e-3)
    ap.add_argument("--lr-value", type=float, default=1.0e-3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--grad-steps", type=int, default=6)
    ap.add_argument("--replay-cap", type=int, default=200000)
    ap.add_argument("--league-frac", type=float, default=0.25)
    ap.add_argument("--league-interval", type=int, default=40)
    ap.add_argument("--noise-start", type=float, default=0.60)
    ap.add_argument("--noise-end", type=float, default=0.22)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="out_deep_h5")
    ap.add_argument("--checkpoint", type=str, default="out_deep_h5/deep_cont_h5.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.smoke_cpu:
        smoke_test_cpu()
        return
    train_loop(args)


if __name__ == "__main__":
    main()
