"""
ThorNet-v7 GPU Trainer (Etapa 3A / 3B):
  Phase 1: Warm-Start Behavior Cloning on real E1 champion games (12x24 tokens -> 33/3/9/2 + V)
  Phase 2: 100% GPU-Resident Nash Search Self-Play + League Pool (shaping=0.0, gamma=0.99)
"""
import argparse
import copy
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from thornet_v7 import ThorNetV7, V7_TOKENS, V7_FEAT_DIM, V7_MOVE_BINS, V7_TGT_BINS, V7_LEAD_BINS, V7_WEP_BINS
from train_deep_continuous_gpu import batched_cfr_plus

# Warm-start binary record layout: 12*24 (288) obs + 12 action ints (stored as float32) + 1 value target = 301 floats
BC_RECORD_FLOATS = V7_TOKENS * V7_FEAT_DIM + 12 + 1


def compute_v7_supervised_loss(net: ThorNetV7, obs: torch.Tensor, act: torch.Tensor, val_tgt: torch.Tensor, ent_coef: float = 0.0):
    """Cross-entropy on (move_33, tgt_3, lead_9, wep_2) masked by alive ships + MSE on value + optional entropy bonus."""
    lm, lt, ll, lw, pred_v = net.forward_teacher_forced(obs, act)
    alive = (obs[:, :3, 0] > 0.5).float()  # [B, 3]
    denom = alive.sum().clamp_min(1.0)

    l_mv = (F.cross_entropy(lm.reshape(-1, V7_MOVE_BINS), act[:, :, 0].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_tg = (F.cross_entropy(lt.reshape(-1, V7_TGT_BINS), act[:, :, 1].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_ld = (F.cross_entropy(ll.reshape(-1, V7_LEAD_BINS), act[:, :, 2].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_wp = (F.cross_entropy(lw.reshape(-1, V7_WEP_BINS), act[:, :, 3].reshape(-1), reduction="none").view(-1, 3) * alive).sum() / denom
    l_v = F.mse_loss(pred_v, val_tgt)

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
    return loss_pi, l_v, (mv_acc.item(), tg_acc.item(), ld_acc.item(), wp_acc.item())


def run_warmstart_bc(net: ThorNetV7, bc_path: str, device: torch.device, epochs: int = 25, lr: float = 2e-3):
    if not bc_path or not os.path.exists(bc_path):
        print("[BC] No warm-start dataset found, skipping BC.", flush=True)
        return
    t0 = time.time()
    raw = np.fromfile(bc_path, dtype=np.float32).reshape(-1, BC_RECORD_FLOATS)
    N = raw.shape[0]
    n_val = max(500, int(N * 0.10))
    va, tr = raw[-n_val:], raw[:-n_val]

    def to_tensors(arr):
        obs = torch.from_numpy(arr[:, :288].copy()).view(-1, V7_TOKENS, V7_FEAT_DIM).to(device)
        act = torch.from_numpy(arr[:, 288:300].copy()).long().view(-1, 3, 4).to(device)
        val = torch.from_numpy(arr[:, 300].copy()).to(device)
        return obs, act, val

    o_tr, a_tr, v_tr = to_tensors(tr)
    o_va, a_va, v_va = to_tensors(va)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    bs = 512

    print(f"[BC WARM-START] train={o_tr.shape[0]:,} val={o_va.shape[0]:,} epochs={epochs} device={device}", flush=True)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(o_tr.shape[0], device=device)
        for i in range(0, o_tr.shape[0], bs):
            b = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            l_pi, l_v, _ = compute_v7_supervised_loss(net, o_tr[b], a_tr[b], v_tr[b])
            (l_pi + 1.5 * l_v).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in (1, 10, epochs):
            net.eval()
            with torch.no_grad():
                vl_pi, vl_v, (ma, ta, la, wa) = compute_v7_supervised_loss(net, o_va, a_va, v_va)
            print(
                f"  [BC ep={ep:2d}/{epochs}] val_pi={vl_pi.item():.3f} val_v={vl_v.item():.4f} | "
                f"mv={ma*100:.1f}% tgt={ta*100:.1f}% lead={la*100:.1f}% wep={wa*100:.1f}%",
                flush=True,
            )
    print(f"[BC DONE] Finished in {time.time() - t0:.1f}s", flush=True)


class GpuV7ReplayBuffer:
    def __init__(self, cap: int, device: torch.device):
        self.cap = cap
        self.device = device
        self.size = 0
        self.ptr = 0
        self.obs = torch.zeros((cap, V7_TOKENS, V7_FEAT_DIM), device=device, dtype=torch.float32)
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


def train_rl_gpu(args):
    from cuda_env import CudaVecThorvariumEnv

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    net = ThorNetV7().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2e-4)
    start_iter = 0
    total_steps = 0
    total_evals = 0
    league: deque[ThorNetV7] = deque(maxlen=10)

    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        start_iter = int(ckpt.get("iter", 0))
        total_steps = int(ckpt.get("steps", 0))
        total_evals = int(ckpt.get("evals", 0))
        for sd in ckpt.get("league", []):
            m = ThorNetV7().to(device)
            m.load_state_dict(sd)
            m.eval()
            league.append(m)
        print(f"[RESUME v7] iter={start_iter} steps={total_steps:,} evals={total_evals:,} league={len(league)}", flush=True)
    else:
        run_warmstart_bc(net, args.bc_data, device, epochs=args.bc_epochs, lr=2e-3)
        # Save post-BC snapshot immediately so we can measure pure BC vs v5-pure!
        os.makedirs(args.out_dir, exist_ok=True)
        net.export_binary(os.path.join(args.out_dir, "thornet_v7_bc.json"), meta={"stage": "bc_only"})

    if len(league) == 0:
        league.append(copy.deepcopy(net).eval())

    env = CudaVecThorvariumEnv(num_envs=args.num_envs, verbose=False)
    env.reset_gpu(opp_mode=3, base_seed=args.seed)
    obs_own, obs_opp = env.get_obs_v7_gpu()

    N = args.num_envs
    K = args.k_cands
    M = args.m_cands
    league_envs = int(N * 0.25)
    gamma = args.gamma
    shaping = args.shaping

    buf = GpuV7ReplayBuffer(cap=180000, device=device)
    MAX_EP = 38
    ep_obs = torch.zeros((N, MAX_EP, V7_TOKENS, V7_FEAT_DIM), device=device)
    ep_act = torch.zeros((N, MAX_EP, 3, 4), device=device, dtype=torch.int64)
    ep_eqv = torch.zeros((N, MAX_EP), device=device)
    ep_len = torch.zeros((N,), device=device, dtype=torch.long)
    env_arange = torch.arange(N, device=device)

    t0 = time.time()
    deadline = t0 + args.minutes * 60.0
    print(f"[ThorNet-v7 RL GPU] params={net.count_params():,} envs={N} KxM={K}x{M} gamma={gamma} shaping={shaping} minutes={args.minutes:.1f}", flush=True)

    it = start_iter
    wins_l = deque(maxlen=400)
    while time.time() < deadline:
        it += 1
        net.eval()
        with torch.no_grad():
            # Sample K diverse candidates (cand 0 greedy, 1..K-1 stochastic T=1.15; last flips weapons to keep exploring Grenade/Shield/EMP/Cloak)
            own_k = torch.empty((N, K, 3, 4), device=device, dtype=torch.int32)
            opp_m = torch.empty((N, M, 3, 4), device=device, dtype=torch.int32)
            own_k[:, 0], _, _ = net.sample_actions(obs_own, greedy=True)
            for k in range(1, K):
                own_k[:, k], _, _ = net.sample_actions(obs_own, temp=1.15)
            if K >= 3:
                flip_mask = torch.rand((N, 3), device=device) < 0.5
                own_k[:, K - 1, :, 3] = torch.where(flip_mask, 1 - own_k[:, K - 1, :, 3], own_k[:, K - 1, :, 3])

            opp_m[:, 0], _, _ = net.sample_actions(obs_opp, greedy=True)
            for m in range(1, M):
                opp_m[:, m], _, _ = net.sample_actions(obs_opp, temp=1.15)

            if league_envs > 0 and len(league) > 0:
                lp = league[it % len(league)]
                opp_m[:league_envs, 0], _, _ = lp.sample_actions(obs_opp[:league_envs], greedy=True)
                for m in range(1, M):
                    opp_m[:league_envs, m], _, _ = lp.sample_actions(obs_opp[:league_envs], temp=1.0)

            o_own_km, o_opp_km, rew_km, done_km = env.eval_pairs_v7_gpu(own_k, opp_m, shaping_weight=shaping)
            total_evals += N * K * M

            _, _, v_o = net.encode(o_own_km.reshape(-1, V7_TOKENS, V7_FEAT_DIM))
            _, _, v_e = net.encode(o_opp_km.reshape(-1, V7_TOKENS, V7_FEAT_DIM))
            v_leaf = (0.5 * (v_o - v_e)).view(N, K, M)
            q_mat = rew_km + (1.0 - done_km.float()) * gamma * v_leaf

            # Selective H=2 refinement on top-4 most probable Nash pairs (real 2-turn physics on GPU!)
            if args.h2_top > 0:
                pi_o1, pi_e1, _ = batched_cfr_plus(q_mat, iters=16)
                pair_prob = (pi_o1.unsqueeze(2) * pi_e1.unsqueeze(1)).view(N, K * M)
                P = min(args.h2_top, K * M)
                top_flat = pair_prob.topk(P, dim=-1).indices  # [N, P]
                top_k = top_flat // M
                top_m = top_flat % M

                own_t1 = own_k.gather(1, top_k.unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                opp_t1 = opp_m.gather(1, top_m.unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                o1_own_p = o_own_km.view(N, K * M, V7_TOKENS, V7_FEAT_DIM).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, V7_TOKENS, V7_FEAT_DIM))
                o1_opp_p = o_opp_km.view(N, K * M, V7_TOKENS, V7_FEAT_DIM).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, V7_TOKENS, V7_FEAT_DIM))

                own_t2, _, _ = net.sample_actions(o1_own_p.reshape(-1, V7_TOKENS, V7_FEAT_DIM), greedy=True)
                opp_t2, _, _ = net.sample_actions(o1_opp_p.reshape(-1, V7_TOKENS, V7_FEAT_DIM), greedy=True)
                o2_own, o2_opp, r2, d2 = env.eval_pairs_v7_h2_gpu(
                    own_t1, opp_t1, own_t2.view(N, P, 3, 4), opp_t2.view(N, P, 3, 4), shaping_weight=shaping
                )
                total_evals += N * P
                _, _, v2_o = net.encode(o2_own.reshape(-1, V7_TOKENS, V7_FEAT_DIM))
                _, _, v2_e = net.encode(o2_opp.reshape(-1, V7_TOKENS, V7_FEAT_DIM))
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
            # Train on full Nash mixed distribution (sampled from pi_own instead of argmax collapse!)
            target_own = chosen_own

            pos = ep_len.clamp_max(MAX_EP - 1)
            ep_obs[env_arange, pos] = obs_own
            ep_act[env_arange, pos] = target_own.long()
            ep_eqv[env_arange, pos] = eq_v.clamp(-1.0, 1.0)
            ep_len += 1

            obs_own, obs_opp, rew, done, win = env.step_v7_selfplay_gpu(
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

        l_pi_v, l_val_v = 0.0, 0.0
        if buf.size >= args.batch_size:
            net.train()
            for _ in range(args.grad_steps):
                bo, ba, bv = buf.sample(args.batch_size)
                opt.zero_grad(set_to_none=True)
                l_pi, l_v, _ = compute_v7_supervised_loss(net, bo, ba, bv, ent_coef=args.ent_coef)
                (l_pi + 1.5 * l_v).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                l_pi_v += l_pi.item()
                l_val_v += l_v.item()
            l_pi_v /= args.grad_steps
            l_val_v /= args.grad_steps

        if it % 60 == 0:
            league.append(copy.deepcopy(net).eval())

        if it % 20 == 0 or it == start_iter + 1:
            dt_m = (time.time() - t0) / 60.0
            wr = (sum(wins_l) / len(wins_l) * 100.0) if wins_l else 50.0
            print(
                f"[v7 it={it:4d} | {dt_m:4.1f}m] steps={total_steps:,} evals={total_evals:,} "
                f"buf={buf.size:,} L_pi={l_pi_v:.3f} L_v={l_val_v:.4f} eqV={eq_v.mean().item():+.3f} leagueWR={wr:.0f}%",
                flush=True,
            )

        if it % 100 == 0:
            save_v7(args, net, opt, league, it, total_steps, total_evals)

    save_v7(args, net, opt, league, it, total_steps, total_evals)
    env.close()
    print(f"[DONE v7] Saved checkpoint and exports in {args.out_dir}", flush=True)


def save_v7(args, net, opt, league, it, steps, evals):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({
        "iter": it,
        "steps": steps,
        "evals": evals,
        "net": net.state_dict(),
        "opt": opt.state_dict(),
        "league": [m.state_dict() for m in league],
    }, args.checkpoint)
    net.export_binary(
        os.path.join(args.out_dir, "thornet_v7.json"),
        meta={"iter": it, "steps": steps, "evals": evals, "gamma": args.gamma, "shaping": args.shaping},
    )


def smoke_cpu():
    torch.manual_seed(42)
    net = ThorNetV7()
    obs = torch.zeros((16, V7_TOKENS, V7_FEAT_DIM))
    obs[:, :6, 0] = 1.0
    act, lp, v = net.sample_actions(obs, temp=1.0)
    l_pi, l_v, accs = compute_v7_supervised_loss(net, obs, act.long(), torch.zeros(16))
    (l_pi + l_v).backward()
    print(f"[SMOKE v7 CPU OK] params={net.count_params():,} l_pi={l_pi.item():.3f} l_v={l_v.item():.4f} accs={[round(a*100,1) for a in accs]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--k-cands", type=int, default=4)
    ap.add_argument("--m-cands", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=42.0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-steps", type=int, default=4)
    ap.add_argument("--h2-top", type=int, default=4)
    ap.add_argument("--ent-coef", type=float, default=0.008)
    ap.add_argument("--bc-data", type=str, default="")
    ap.add_argument("--bc-epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="out_thornet_v7")
    ap.add_argument("--checkpoint", type=str, default="out_thornet_v7/thornet_v7.pt")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke_cpu:
        smoke_cpu()
        return
    train_rl_gpu(args)


if __name__ == "__main__":
    main()
