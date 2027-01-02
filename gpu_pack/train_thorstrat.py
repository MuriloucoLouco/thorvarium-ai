"""
ThorStrat — Full-Episode Recurrent PPO Trainer (100% GPU CUDA).

Key properties (empirically justified by Phase 0 study):
  - ZERO 1-turn 8x8 Nash matrix target.
  - ZERO Turn-1 HP shaping (shaping_weight = 0.0; reward is strictly terminal +1 / -1 / 0).
  - Full-episode PPO + GAE (gamma=0.99, lam=0.95) over 512 parallel CUDA environments.
  - Cross-turn recurrent strategic memory (GRUCell h_t) reset cleanly on episode done.
  - 4-turn horizon auxiliary heads (delta_HP_{t+4}, alive_{t+4}) to shape latent representations.
  - KL anchor (beta_kl) to frozen ThorNet-v10 warm-start reference to preserve micro-execution
    while freeing the policy to discover multi-turn strategies (pincers, wall-pinning, traps).
  - Exploiter League: 50% vs frozen v10-pure + historical ThorStrat snapshots, 50% dual-perspective self-play.
"""
from __future__ import annotations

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

from cuda_env import CudaVecThorvariumEnv
from thornet import TOKENS, FEAT_DIM_V10, hl_gauss_targets
from thorstrat import ThorStrat


@torch.no_grad()
def compute_batch_crossfire_deg(obs: torch.Tensor) -> float:
    """Computes mean max allied crossfire angle (deg) around enemy centroid on GPU."""
    own_a = obs[:, :3, 0] > 0.5
    opp_a = obs[:, 3:6, 0] > 0.5
    valid_env = (own_a.sum(dim=1) >= 2) & (opp_a.sum(dim=1) >= 1)
    if not valid_env.any():
        return 0.0
    o = obs[valid_env]
    oa = o[:, :3, 0]
    ea = o[:, 3:6, 0]
    ox, oy = o[:, :3, 5] * 310.0, o[:, :3, 6] * 235.0
    ex, ey = o[:, 3:6, 5] * 310.0, o[:, 3:6, 6] * 235.0
    ed = ea.sum(dim=1, keepdim=True).clamp_min(1.0)
    ecx = (ex * ea).sum(dim=1, keepdim=True) / ed
    ecy = (ey * ea).sum(dim=1, keepdim=True) / ed
    vx, vy = ox - ecx, oy - ecy
    vn = torch.sqrt(vx * vx + vy * vy + 1e-8)
    ux, uy = vx / vn, vy / vn
    cos_m = (ux.unsqueeze(2) * ux.unsqueeze(1) + uy.unsqueeze(2) * uy.unsqueeze(1)).clamp(-1.0, 1.0)
    ang = torch.acos(cos_m) * (180.0 / math.pi)
    pair_ok = (oa.unsqueeze(2) > 0.5) & (oa.unsqueeze(1) > 0.5) & (~torch.eye(3, device=obs.device, dtype=torch.bool).unsqueeze(0))
    ang = ang.masked_fill(~pair_ok, 0.0)
    max_ang = ang.amax(dim=(1, 2))
    return float(max_ang.mean().item())


def compute_gae(rews: torch.Tensor, vals: torch.Tensor, dones: torch.Tensor, last_val: torch.Tensor, gamma: float, lam: float):
    """
    rews, vals, dones: [T, B]
    last_val: [B]
    Returns: adv [T, B], ret [T, B]
    """
    T, B = rews.shape
    adv = torch.zeros_like(rews)
    last_gae = torch.zeros((B,), device=rews.device, dtype=rews.dtype)
    for t in range(T - 1, -1, -1):
        next_nonterm = 1.0 - dones[t]
        next_v = last_val if t == T - 1 else vals[t + 1]
        delta = rews[t] + gamma * next_v * next_nonterm - vals[t]
        last_gae = delta + gamma * lam * next_nonterm * last_gae
        adv[t] = last_gae
    ret = (adv + vals).clamp(-1.0, 1.0)
    return adv, ret


def compute_4t_aux_targets(obs_seq: torch.Tensor, done_seq: torch.Tensor):
    """
    obs_seq: [T, B, 12, 28], done_seq: [T, B] (1 if episode ended at step t)
    Returns: hp_4t [T, B], alive_4t [T, B, 6], has_4t [T, B]
    """
    T, B = done_seq.shape
    hp_4t = torch.zeros((T, B), device=obs_seq.device, dtype=torch.float32)
    alive_4t = torch.zeros((T, B, 6), device=obs_seq.device, dtype=torch.float32)
    has_4t = torch.zeros((T, B), device=obs_seq.device, dtype=torch.float32)
    # Exact HP per ship from obs: alive * (hp/max_hp) * (max_hp/1200) * 1200
    hp_all = obs_seq[:, :, :6, 0] * obs_seq[:, :, :6, 2] * obs_seq[:, :, :6, 3] * 1200.0
    hp_diff = hp_all[:, :, :3].sum(dim=-1) - hp_all[:, :, 3:6].sum(dim=-1)  # [T, B]
    for t in range(T - 4):
        # Valid only if no done occurred in t..t+3
        no_done = (done_seq[t : t + 4].sum(dim=0) < 0.5)
        hp_4t[t] = torch.tanh(hp_diff[t + 4] / 1500.0)
        alive_4t[t] = obs_seq[t + 4, :, :6, 0]
        has_4t[t] = no_done.float()
    return hp_4t, alive_4t, has_4t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmstart-v10", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="out_thorstrat")
    ap.add_argument("--checkpoint", type=str, default="out_thorstrat/thorstrat.pt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lam", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--beta-kl-start", type=float, default=0.025)
    ap.add_argument("--beta-kl-end", type=float, default=0.008)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--val-coef", type=float, default=0.50)
    ap.add_argument("--aux-coef", type=float, default=0.15)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    os.makedirs(args.out_dir, exist_ok=True)
    snap_dir = os.path.join(args.out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    # Load frozen reference v10 (for KL anchor AND frozen exploitee pool!)
    ref_net = ThorStrat().to(device)
    ref_net.load_warmstart_from_v10_bin(args.warmstart_v10)
    ref_net.eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)

    net = ThorStrat().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    league: deque[ThorStrat] = deque(maxlen=12)

    start_upd = 0
    total_steps = 0
    if args.resume and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        start_upd = int(ckpt.get("upd", 0))
        total_steps = int(ckpt.get("steps", 0))
        for sd in ckpt.get("league", []):
            m = ThorStrat().to(device)
            m.load_state_dict(sd)
            m.eval()
            league.append(m)
        print(f"[RESUME ThorStrat] upd={start_upd} steps={total_steps:,}", flush=True)
    else:
        net.load_warmstart_from_v10_bin(args.warmstart_v10)
        print(f"[INIT ThorStrat] Warmstarted from {args.warmstart_v10} ({sum(p.numel() for p in net.parameters()):,} params)", flush=True)

    if not league:
        league.append(copy.deepcopy(net).eval())

    N = args.num_envs
    T = args.rollout_steps
    n_v10 = N // 4         # 25% vs frozen v10-pure (primary exploitee!)
    n_lg = N // 4          # 25% vs historical ThorStrat league
    n_sp = N - n_v10 - n_lg  # 50% pure dual-perspective self-play
    sp_start = n_v10 + n_lg

    env = CudaVecThorvariumEnv(num_envs=N, verbose=False)
    env.reset_gpu(opp_mode=3, base_seed=args.seed)
    obs_own, obs_opp = env.get_obs_v10_gpu()

    h_own = net.init_hidden(N, device=device)
    h_opp = net.init_hidden(N, device=device)

    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    write_hdr = not os.path.exists(metrics_path)
    csv_f = open(metrics_path, "a", newline="")
    csv_w = csv.writer(csv_f)
    if write_hdr:
        csv_w.writerow(["upd", "elapsed_s", "steps", "wr_v10", "wr_lg", "crossfire_deg", "l_ppo", "l_v", "l_aux4t", "kl", "ent", "lr"])

    t_start = time.time()
    deadline = t_start + args.minutes * 60.0
    next_snap_idx = 0
    snap_fracs = [0.25, 0.50, 0.75, 1.00]
    upd = start_upd

    # Pre-allocate rollout tensors on GPU
    b_obs = torch.zeros((T, N, TOKENS, FEAT_DIM_V10), device=device)
    b_h = torch.zeros((T, N, net.d_model), device=device)
    b_act = torch.zeros((T, N, 3, 4), device=device, dtype=torch.long)
    b_plan = torch.zeros((T, N), device=device, dtype=torch.long)
    b_lp = torch.zeros((T, N), device=device)
    b_val = torch.zeros((T, N), device=device)
    b_rew = torch.zeros((T, N), device=device)
    b_done = torch.zeros((T, N), device=device)

    # Dual-perspective self-play buffers (for envs sp_start..N)
    b_obs_e = torch.zeros((T, n_sp, TOKENS, FEAT_DIM_V10), device=device)
    b_h_e = torch.zeros((T, n_sp, net.d_model), device=device)
    b_act_e = torch.zeros((T, n_sp, 3, 4), device=device, dtype=torch.long)
    b_plan_e = torch.zeros((T, n_sp), device=device, dtype=torch.long)
    b_lp_e = torch.zeros((T, n_sp), device=device)
    b_val_e = torch.zeros((T, n_sp), device=device)
    b_rew_e = torch.zeros((T, n_sp), device=device)

    wr_v10_hist = deque(maxlen=400)
    wr_lg_hist = deque(maxlen=400)

    while time.time() < deadline:
        upd += 1
        elapsed = time.time() - t_start
        prog = min(1.0, elapsed / max(1.0, args.minutes * 60.0))
        beta_kl = args.beta_kl_start + (args.beta_kl_end - args.beta_kl_start) * prog
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        lg_opp = league[upd % len(league)]
        net.eval()
        cf_acc = 0.0

        # 1) Collect T-step trajectories across N=512 parallel CUDA games
        with torch.no_grad():
            for t in range(T):
                b_obs[t] = obs_own
                b_h[t] = h_own
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    act_own, plan_own, lp_own, val_own, h_own_next = net.sample_actions(obs_own, h_own, temperature=args.temp)
                b_act[t] = act_own
                b_plan[t] = plan_own
                b_lp[t] = lp_own.float()
                b_val[t] = val_own.float()

                # Opponent actions: [0..n_v10) frozen v10, [n_v10..sp_start) league, [sp_start..N) self-play
                act_opp = torch.zeros((N, 3, 4), device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    a_v10, _, _, _, _ = ref_net.sample_actions(obs_opp[:n_v10], None, temperature=0.85)
                    act_opp[:n_v10] = a_v10

                    a_lg, _, _, _, h_lg_next = lg_opp.sample_actions(obs_opp[n_v10:sp_start], h_opp[n_v10:sp_start], temperature=0.90)
                    act_opp[n_v10:sp_start] = a_lg

                    b_obs_e[t] = obs_opp[sp_start:]
                    b_h_e[t] = h_opp[sp_start:]
                    a_sp, pl_sp, lp_sp, v_sp, h_sp_next = net.sample_actions(obs_opp[sp_start:], h_opp[sp_start:], temperature=args.temp)
                    act_opp[sp_start:] = a_sp
                    b_act_e[t] = a_sp
                    b_plan_e[t] = pl_sp
                    b_lp_e[t] = lp_sp.float()
                    b_val_e[t] = v_sp.float()

                # Pure terminal reward ONLY (shaping_weight = 0.0!)
                next_own, next_opp, rew, done, win = env.step_v10_selfplay_gpu(
                    act_own.to(torch.int32),
                    act_opp.to(torch.int32),
                    shaping_weight=0.0,
                    next_seed=args.seed + upd * 1009 + t * 31,
                )
                done_f = done.float()
                b_rew[t] = rew.float()
                b_done[t] = done_f
                b_rew_e[t] = -rew[sp_start:].float()

                # Track winrates vs frozen v10 and historical league
                done_v10 = done[:n_v10].nonzero(as_tuple=False).squeeze(-1)
                for ei in done_v10.tolist():
                    w_v = int(win[ei].item())
                    wr_v10_hist.append(1.0 if w_v > 0 else (0.5 if w_v == 0 else 0.0))
                done_lg = done[n_v10:sp_start].nonzero(as_tuple=False).squeeze(-1)
                for ei in done_lg.tolist():
                    w_v = int(win[n_v10 + ei].item())
                    wr_lg_hist.append(1.0 if w_v > 0 else (0.5 if w_v == 0 else 0.0))

                # Update & cleanly reset recurrent hidden states on done
                keep = (1.0 - done_f).unsqueeze(-1)
                h_own = h_own_next.float() * keep
                h_opp_new = h_opp.clone()
                h_opp_new[n_v10:sp_start] = h_lg_next.float()
                h_opp_new[sp_start:] = h_sp_next.float()
                h_opp = h_opp_new * keep

                obs_own, obs_opp = next_own, next_opp
                cf_acc += compute_batch_crossfire_deg(obs_own)
                total_steps += N

            # Bootstrap last value for GAE
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, _, _, v_last_log = net.encode(obs_own, h_own)
                last_val = net.value_from_logits(v_last_log).float()
                _, _, _, _, v_last_e_log = net.encode(obs_opp[sp_start:], h_opp[sp_start:])
                last_val_e = net.value_from_logits(v_last_e_log).float()

        # 2) Compute GAE + 4-turn future auxiliary targets for both Team 1 and dual-perspective self-play
        adv1, ret1 = compute_gae(b_rew, b_val, b_done, last_val, args.gamma, args.gae_lam)
        hp4_1, al4_1, has4_1 = compute_4t_aux_targets(b_obs, b_done)

        adv2, ret2 = compute_gae(b_rew_e, b_val_e, b_done[:, sp_start:], last_val_e, args.gamma, args.gae_lam)
        hp4_2, al4_2, has4_2 = compute_4t_aux_targets(b_obs_e, b_done[:, sp_start:])

        # Flatten [T*N + T*n_sp] transitions
        f_obs = torch.cat([b_obs.reshape(-1, TOKENS, FEAT_DIM_V10), b_obs_e.reshape(-1, TOKENS, FEAT_DIM_V10)], dim=0)
        f_h = torch.cat([b_h.reshape(-1, net.d_model), b_h_e.reshape(-1, net.d_model)], dim=0)
        f_act = torch.cat([b_act.reshape(-1, 3, 4), b_act_e.reshape(-1, 3, 4)], dim=0)
        f_plan = torch.cat([b_plan.reshape(-1), b_plan_e.reshape(-1)], dim=0)
        f_old_lp = torch.cat([b_lp.reshape(-1), b_lp_e.reshape(-1)], dim=0)
        f_adv = torch.cat([adv1.reshape(-1), adv2.reshape(-1)], dim=0)
        f_ret = torch.cat([ret1.reshape(-1), ret2.reshape(-1)], dim=0)
        f_hp4 = torch.cat([hp4_1.reshape(-1), hp4_2.reshape(-1)], dim=0)
        f_al4 = torch.cat([al4_1.reshape(-1, 6), al4_2.reshape(-1, 6)], dim=0)
        f_has4 = torch.cat([has4_1.reshape(-1), has4_2.reshape(-1)], dim=0)

        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
        M_tot = f_obs.shape[0]

        # 3) PPO epochs
        net.train()
        sum_ppo = sum_v = sum_aux = sum_kl = sum_ent = 0.0
        n_mb = 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(M_tot, device=device)
            for s in range(0, M_tot - args.minibatch + 1, args.minibatch):
                q = perm[s : s + args.minibatch]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    new_lp, ent, v_logits, p_hp4, p_al4, kl_div, _ = net.evaluate_actions(
                        f_obs[q], f_h[q], f_act[q], f_plan[q], ref_net=ref_net,
                    )
                    ratio = torch.exp((new_lp - f_old_lp[q]).clamp(-10.0, 10.0))
                    aq = f_adv[q]
                    surr1 = ratio * aq
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * aq
                    l_ppo = -torch.minimum(surr1, surr2).mean()

                    # HL-Gauss 51-bin value loss on pure full-episode returns
                    v_tgt_dist = hl_gauss_targets(f_ret[q], n_bins=net.value_bins)
                    l_v = -(v_tgt_dist * F.log_softmax(v_logits, dim=-1)).sum(dim=-1).mean()

                    # 4-turn horizon auxiliary loss (HP diff + alive mask 4 turns ahead)
                    hq = f_has4[q]
                    h_den = hq.sum().clamp_min(1.0)
                    l_hp4 = (((p_hp4 - f_hp4[q]) ** 2) * hq).sum() / h_den
                    l_al4 = (F.binary_cross_entropy_with_logits(p_al4, f_al4[q], reduction="none").mean(dim=-1) * hq).sum() / h_den
                    l_aux = l_hp4 + l_al4

                    kl_m = kl_div.mean()
                    ent_m = ent.mean()
                    loss = l_ppo + args.val_coef * l_v + args.aux_coef * l_aux + beta_kl * kl_m - args.ent_coef * ent_m

                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

                sum_ppo += float(l_ppo.item())
                sum_v += float(l_v.item())
                sum_aux += float(l_aux.item())
                sum_kl += float(kl_m.item())
                sum_ent += float(ent_m.item())
                n_mb += 1

        if upd % 25 == 0:
            league.append(copy.deepcopy(net).eval())

        if upd % 5 == 0 or upd == 1:
            wr10 = (sum(wr_v10_hist) / len(wr_v10_hist) * 100.0) if wr_v10_hist else 50.0
            wrlg = (sum(wr_lg_hist) / len(wr_lg_hist) * 100.0) if wr_lg_hist else 50.0
            cf = cf_acc / T
            sps = total_steps / max(1.0, elapsed)
            print(
                f"[ThorStrat upd={upd:4d} | {elapsed/60.0:5.1f}m] steps={total_steps:,} ({sps:,.0f}/s) "
                f"wr_v10={wr10:4.1f}% wr_lg={wrlg:4.1f}% cf={cf:4.1f}deg "
                f"L_ppo={sum_ppo/n_mb:+.4f} L_v={sum_v/n_mb:.3f} L_aux4t={sum_aux/n_mb:.3f} kl={sum_kl/n_mb:.3f} ent={sum_ent/n_mb:.2f}",
                flush=True,
            )
            csv_w.writerow([
                upd, round(elapsed, 1), total_steps, round(wr10, 2), round(wrlg, 2), round(cf, 2),
                round(sum_ppo / n_mb, 5), round(sum_v / n_mb, 4), round(sum_aux / n_mb, 4),
                round(sum_kl / n_mb, 4), round(sum_ent / n_mb, 3), f"{cur_lr:.2e}",
            ])
            csv_f.flush()

        while next_snap_idx < len(snap_fracs) and prog >= snap_fracs[next_snap_idx]:
            pct = int(snap_fracs[next_snap_idx] * 100)
            net.export_binary(os.path.join(snap_dir, f"snap_{pct}pct.json"), meta={"upd": upd, "steps": total_steps})
            next_snap_idx += 1

    # Final export & checkpoint
    net.export_binary(os.path.join(args.out_dir, "thorstrat.json"), meta={"upd": upd, "steps": total_steps})
    torch.save({
        "net": net.state_dict(),
        "opt": opt.state_dict(),
        "upd": upd,
        "steps": total_steps,
        "league": [m.state_dict() for m in league],
    }, args.checkpoint)
    csv_f.close()
    print(f"[DONE ThorStrat] upd={upd} steps={total_steps:,} elapsed={(time.time()-t_start)/60.0:.2f}m", flush=True)


if __name__ == "__main__":
    main()
