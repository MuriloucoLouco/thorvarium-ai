"""
Unified GPU Trainer for ThorNet (v7 scalar-tanh & v8 HL-Gauss 51-bin).
  - Phase 1: Behavior Cloning warm-start from native binary dataset
  - Phase 2: 100% GPU-resident KxM Nash Self-Play + Selective H=2 + Cosine LR + Historical League
  - Telemetry: metrics.csv (per-scenario C0/C1/C2 MSE, entropy, uniq), eval_probe_samples.npz, 4 snapshots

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
from thornet import ThorNet, TOKENS, FEAT_DIM, MOVE_BINS, TGT_BINS, LEAD_BINS, WEP_BINS, hl_gauss_targets

BC_RECORD_FLOATS = TOKENS * FEAT_DIM + 12 + 1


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
        target_dist = hl_gauss_targets(val_tgt, n_bins=net.value_bins, sigma=0.04)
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


class GpuReplayBuffer:
    def __init__(self, cap: int, device: torch.device):
        self.cap, self.device, self.size, self.ptr = cap, device, 0, 0
        self.obs = torch.zeros((cap, TOKENS, FEAT_DIM), device=device, dtype=torch.float32)
        self.act = torch.zeros((cap, 3, 4), device=device, dtype=torch.int64)
        self.val = torch.zeros((cap,), device=device, dtype=torch.float32)

    @torch.no_grad()
    def add(self, obs: torch.Tensor, act: torch.Tensor, val: torch.Tensor):
        n = obs.shape[0]
        if n == 0:
            return
        if n >= self.cap:
            self.obs.copy_(obs[-self.cap:]); self.act.copy_(act[-self.cap:]); self.val.copy_(val[-self.cap:])
            self.size, self.ptr = self.cap, 0
            return
        end = self.ptr + n
        if end <= self.cap:
            self.obs[self.ptr:end].copy_(obs); self.act[self.ptr:end].copy_(act); self.val[self.ptr:end].copy_(val)
        else:
            first = self.cap - self.ptr
            self.obs[self.ptr:].copy_(obs[:first]); self.act[self.ptr:].copy_(act[:first]); self.val[self.ptr:].copy_(val[:first])
            rem = n - first
            self.obs[:rem].copy_(obs[first:]); self.act[:rem].copy_(act[first:]); self.val[:rem].copy_(val[first:])
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, bs: int):
        idx = torch.randint(0, self.size, (bs,), device=self.device)
        return self.obs[idx], self.act[idx], self.val[idx]


def run_warmstart_bc(net: ThorNet, bc_path: str, device: torch.device, epochs: int = 12, lr: float = 1.5e-3):
    if not bc_path or not os.path.exists(bc_path):
        return
    raw = np.fromfile(bc_path, dtype=np.float32).reshape(-1, BC_RECORD_FLOATS)
    n_val = max(500, int(len(raw) * 0.10))
    va, tr = raw[-n_val:], raw[:-n_val]

    def to_t(arr):
        return (
            torch.from_numpy(arr[:, :288].copy()).view(-1, TOKENS, FEAT_DIM).to(device),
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
    get_obs = env.get_obs_v8_gpu if args.version >= 8 else env.get_obs_v7_gpu
    eval_pairs = env.eval_pairs_v8_gpu if args.version >= 8 else env.eval_pairs_v7_gpu
    eval_h2 = env.eval_pairs_v8_h2_gpu if args.version >= 8 else env.eval_pairs_v7_h2_gpu
    step_sp = env.step_v8_selfplay_gpu if args.version >= 8 else env.step_v7_selfplay_gpu

    obs_own, obs_opp = get_obs()
    N, K, M = args.num_envs, args.k_cands, args.m_cands
    league_envs = int(N * 0.40)
    buf = GpuReplayBuffer(cap=220000, device=device)
    MAX_EP = 38
    ep_obs = torch.zeros((N, MAX_EP, TOKENS, FEAT_DIM), device=device)
    ep_act = torch.zeros((N, MAX_EP, 3, 4), device=device, dtype=torch.int64)
    ep_eqv = torch.zeros((N, MAX_EP), device=device)
    ep_len = torch.zeros((N,), device=device, dtype=torch.long)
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
        csv_w.writerow(["iter", "elapsed_min", "lr", "steps", "evals", "buf_size", "L_pi", "L_hlv", "v_mse", "ent_move", "ent_wep", "avg_uniq_move0", "league_wr", "eq_v_mean", "eq_v_abs", "wep_alt_frac", "c0_mse", "c1_mse", "c2_mse"])

    saved_ms = set()
    val_w = 1.5 if net.value_bins == 1 else 1.2
    it = start_iter
    wins_l = deque(maxlen=400)

    while time.time() < deadline:
        it += 1
        prog = min(1.0, (time.time() - t0) / max(1.0, total_sec))
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        net.eval()
        with torch.no_grad():
            own_k, _ = net.sample_k_unique(obs_own, k_samples=K, temp=1.05, used_penalty=0.8)
            opp_m, _ = net.sample_k_unique(obs_opp, k_samples=M, temp=1.05, used_penalty=0.8)
            if league_envs > 0 and league:
                opp_m[:league_envs], _ = league[it % len(league)].sample_k_unique(obs_opp[:league_envs], k_samples=M, temp=1.0, used_penalty=0.8)

            o_own_km, o_opp_km, rew_km, done_km = eval_pairs(own_k, opp_m, shaping_weight=args.shaping)
            total_evals += N * K * M
            _, _, _, v_o = net.encode(o_own_km.reshape(-1, TOKENS, FEAT_DIM))
            _, _, _, v_e = net.encode(o_opp_km.reshape(-1, TOKENS, FEAT_DIM))
            q_mat = rew_km + (1.0 - done_km.float()) * args.gamma * (0.5 * (v_o - v_e)).view(N, K, M)

            if args.h2_top > 0:
                pi_o1, pi_e1, _ = batched_cfr_plus(q_mat, iters=16)
                P = min(args.h2_top, K * M)
                top_flat = (pi_o1.unsqueeze(2) * pi_e1.unsqueeze(1)).view(N, K * M).topk(P, dim=-1).indices
                own_t1 = own_k.gather(1, (top_flat // M).unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                opp_t1 = opp_m.gather(1, (top_flat % M).unsqueeze(-1).unsqueeze(-1).expand(N, P, 3, 4))
                o1_o = o_own_km.view(N, K * M, TOKENS, FEAT_DIM).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, TOKENS, FEAT_DIM))
                o1_e = o_opp_km.view(N, K * M, TOKENS, FEAT_DIM).gather(1, top_flat.unsqueeze(-1).unsqueeze(-1).expand(N, P, TOKENS, FEAT_DIM))
                own_t2, _ = net.sample_k_unique(o1_o.reshape(-1, TOKENS, FEAT_DIM), k_samples=1, temp=0.0)
                opp_t2, _ = net.sample_k_unique(o1_e.reshape(-1, TOKENS, FEAT_DIM), k_samples=1, temp=0.0)
                o2_o, o2_e, r2, d2 = eval_h2(own_t1, opp_t1, own_t2[:, 0].view(N, P, 3, 4), opp_t2[:, 0].view(N, P, 3, 4), shaping_weight=args.shaping)
                total_evals += N * P
                _, _, _, v2_o = net.encode(o2_o.reshape(-1, TOKENS, FEAT_DIM))
                _, _, _, v2_e = net.encode(o2_e.reshape(-1, TOKENS, FEAT_DIM))
                q2_p = r2 + (1.0 - d2.float()) * args.gamma * (0.5 * (v2_o - v2_e)).view(N, P)
                q_h2_p = rew_km.view(N, K * M).gather(1, top_flat) + (1.0 - done_km.view(N, K * M).gather(1, top_flat).float()) * args.gamma * q2_p
                qf = q_mat.view(N, K * M).clone()
                qf.scatter_(1, top_flat, 0.5 * qf.gather(1, top_flat) + 0.5 * q_h2_p)
                q_mat = qf.view(N, K, M)

            pi_own, pi_opp, eq_v = batched_cfr_plus(q_mat, iters=24)
            chosen_own = own_k[env_arange, torch.multinomial(pi_own.clamp_min(1e-6), 1).squeeze(-1)]
            chosen_opp = opp_m[env_arange, torch.multinomial(pi_opp.clamp_min(1e-6), 1).squeeze(-1)]

            pos = ep_len.clamp_max(MAX_EP - 1)
            ep_obs[env_arange, pos] = obs_own; ep_act[env_arange, pos] = chosen_own.long(); ep_eqv[env_arange, pos] = eq_v.clamp(-1.0, 1.0)
            ep_len += 1
            obs_own, obs_opp, rew, done, win = step_sp(chosen_own, chosen_opp, shaping_weight=args.shaping, next_seed=args.seed + it * 997)
            total_steps += N

            done_ids = torch.nonzero(done > 0, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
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
                    buf.add(torch.cat(ol, 0), torch.cat(al, 0), torch.cat(vl, 0))

        l_pi_v = l_val_v = v_mse = ent_mv_v = ent_wp_v = wep_alt_v = 0.0
        c0_m = c1_m = c2_m = float("nan")
        if buf.size >= args.batch_size:
            net.train()
            c0_l, c1_l, c2_l = [], [], []
            for _ in range(args.grad_steps):
                bo, ba, bv = buf.sample(args.batch_size)
                opt.zero_grad(set_to_none=True)
                l_pi, l_v, st_b = compute_loss(net, bo, ba, bv, ent_coef=args.ent_coef)
                (l_pi + val_w * l_v).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                l_pi_v += l_pi.item(); l_val_v += l_v.item(); v_mse += st_b[0]; ent_mv_v += st_b[1]; ent_wp_v += st_b[2]; wep_alt_v += st_b[3]
                if not math.isnan(st_b[4]): c0_l.append(st_b[4])
                if not math.isnan(st_b[5]): c1_l.append(st_b[5])
                if not math.isnan(st_b[6]): c2_l.append(st_b[6])
            l_pi_v /= args.grad_steps; l_val_v /= args.grad_steps; v_mse /= args.grad_steps
            ent_mv_v /= args.grad_steps; ent_wp_v /= args.grad_steps; wep_alt_v /= args.grad_steps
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
            csv_w.writerow([it, f"{dt_m:.2f}", f"{cur_lr:.2e}", total_steps, total_evals, buf.size, f"{l_pi_v:.4f}", f"{l_val_v:.4f}", f"{v_mse:.4f}", f"{ent_mv_v:.4f}", f"{ent_wp_v:.4f}", f"{uniq:.2f}", f"{wr:.1f}", f"{eq_v.mean().item():+.4f}", f"{eq_v.abs().mean().item():.4f}", f"{wep_alt_v:.4f}", f"{c0_m:.4f}" if not math.isnan(c0_m) else "", f"{c1_m:.4f}" if not math.isnan(c1_m) else "", f"{c2_m:.4f}" if not math.isnan(c2_m) else ""])
            csv_file.flush()
            print(f"[v{args.version}:{args.preset} it={it:4d} | {dt_m:4.1f}m] steps={total_steps:,} L_pi={l_pi_v:.3f} L_v={l_val_v:.3f} mse={v_mse:.4f} uniq={uniq:.2f}/{K} lgWR={wr:.0f}%", flush=True)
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
        np.savez_compressed(os.path.join(args.out_dir, "eval_probe_samples.npz"), obs=buf.obs[p_idx].cpu().numpy().astype(np.float16), act=buf.act[p_idx].cpu().numpy().astype(np.int16), val_tgt=buf.val[p_idx].cpu().numpy().astype(np.float32), pred_v=p_pred.cpu().numpy().astype(np.float32))
    env.close()


def smoke_cpu():
    torch.manual_seed(42)
    for ver in (7, 8):
        net = ThorNet.from_preset("fast", version=ver)
        obs = torch.zeros((16, TOKENS, FEAT_DIM)); obs[:, :6, 0] = 1.0
        acts, v = net.sample_k_unique(obs, k_samples=4)
        l_pi, l_v, _ = compute_loss(net, obs, acts[:, 0].long(), torch.zeros(16))
        (l_pi + l_v).backward()
        print(f"[SMOKE ThorNet v{ver} OK] params={net.count_params():,} l_pi={l_pi.item():.3f} l_v={l_v.item():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--version", type=int, default=8, choices=[7, 8])
    ap.add_argument("--preset", type=str, default="fast", choices=["fast", "large"])
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--k-cands", type=int, default=4)
    ap.add_argument("--m-cands", type=int, default=4)
    ap.add_argument("--h2-top", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=25.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-steps", type=int, default=4)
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
