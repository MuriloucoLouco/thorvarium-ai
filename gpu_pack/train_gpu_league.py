import argparse
import copy
import csv
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn

from gpu_pack.model import ThorvariumAlphaStarNet
from gpu_pack.native_env import NativeVecThorvariumEnv


STAGE_NAMES = {0: "facil", 1: "medio", 2: "dificil", 3: "meta_m5_mix", 4: "selfplay_league"}
MAX_LEAGUE_POOL = 12


def _cpu_state_dict(model: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_gpu_league(
    minutes: float = 45.0,
    max_updates: int = 100000,
    num_envs: int = 64,
    rollout_steps: int = 64,
    threads: int = 8,
    lr: float = 3e-4,
    out_ckpt: str = "models/alphastar_v1.pt",
    metrics_csv: str = "gpu_pack/training_metrics.csv",
    resume: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = ThorvariumAlphaStarNet().to(device)
    opp_model = ThorvariumAlphaStarNet().to(device)
    opp_model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_upd = 0
    total_steps = 0
    stage = 0
    best_stage_wr = 0.0
    league_pool = []
    league_gen = 0
    rng_py = random.Random(42)

    if resume and os.path.exists(out_ckpt):
        ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "opt_state" in ckpt:
            opt.load_state_dict(ckpt["opt_state"])
        start_upd = int(ckpt.get("update", 0))
        total_steps = int(ckpt.get("total_steps", 0))
        stage = int(ckpt.get("stage", 0))
        league_pool = ckpt.get("league_pool", [])
        league_gen = int(ckpt.get("league_gen", len(league_pool)))
        if stage == 4 and league_pool:
            opp_model.load_state_dict(league_pool[-1])
            opp_model.eval()
        print(f"[RESUME] Retomando de update={start_upd}, steps={total_steps}, stage={STAGE_NAMES[stage]} (league={len(league_pool)})")

    initial_steps = total_steps
    params = sum(p.numel() for p in model.parameters())
    print(
        f"Iniciando ThorvariumAlphaStarNet v2 ({params:,} params, 9 aim modes + Self-Play League) em device={device} "
        f"(AMP={use_amp}, envs={num_envs}x{rollout_steps}={num_envs*rollout_steps}/upd, limite={minutes} min)"
    )

    env = NativeVecThorvariumEnv(num_envs=num_envs, threads=threads)
    t0 = time.time()
    deadline = t0 + max(0.1, minutes * 60.0)
    last_ckpt_t = t0

    os.makedirs(os.path.dirname(metrics_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_ckpt) or ".", exist_ok=True)
    write_header = not (resume and os.path.exists(metrics_csv))
    csv_f = open(metrics_csv, "a" if resume else "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    if write_header:
        writer.writerow(["update", "steps", "elapsed_s", "steps_per_s", "stage", "league_gen", "episodes", "winrate", "avg_rew", "loss", "kl", "entropy"])

    seed_ctr = 1000 + start_upd * 100
    obs_np = env.reset(opp_mode=min(stage, 3), base_seed=seed_ctr)
    seed_ctr += num_envs

    T = rollout_steps
    N = num_envs

    def pick_league_opponent():
        if not league_pool:
            league_pool.append(_cpu_state_dict(model))
        # 70% últimos 3 snapshots (mais fortes), 30% histórico (anti-esquecimento)
        if len(league_pool) > 3 and rng_py.random() < 0.70:
            snap = rng_py.choice(league_pool[-3:])
        else:
            snap = rng_py.choice(league_pool)
        opp_model.load_state_dict(snap)
        opp_model.eval()

    def save_checkpoint(upd_idx: int):
        torch.save(
            {
                "version": 2,
                "state_dict": model.state_dict(),
                "opt_state": opt.state_dict(),
                "update": upd_idx,
                "total_steps": total_steps,
                "stage": stage,
                "league_gen": league_gen,
                "league_pool": league_pool[-MAX_LEAGUE_POOL:],
                "params": params,
            },
            out_ckpt,
        )

    if stage == 4:
        pick_league_opponent()

    try:
        upd = start_upd
        sp_upds_since_snap = 0
        while upd < start_upd + max_updates and time.time() < deadline:
            upd += 1
            obs_buf = np.zeros((T, N, 12, 16), dtype=np.float32)
            act_buf = np.zeros((T, N, 3, 4), dtype=np.int64)
            lp_buf = np.zeros((T, N), dtype=np.float32)
            rew_buf = np.zeros((T, N), dtype=np.float32)
            done_buf = np.zeros((T, N), dtype=np.float32)
            val_buf = np.zeros((T, N), dtype=np.float32)
            upd_wins, upd_eps = 0, 0

            model.eval()
            for t in range(T):
                obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    act_t, lp_t, val_t = model.act(obs_t)
                act_np = act_t.cpu().numpy()

                if stage == 4:
                    opp_obs_np = env.get_opp_obs()
                    opp_obs_t = torch.from_numpy(opp_obs_np).to(device, non_blocking=True)
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        opp_act_t, _, _ = opp_model.act(opp_obs_t)
                    nxt_obs, rew, done, win = env.step_selfplay(act_np, opp_act_t.cpu().numpy(), next_seed=seed_ctr)
                else:
                    nxt_obs, rew, done, win = env.step(act_np, opp_mode=stage, next_seed=seed_ctr)

                seed_ctr += N
                total_steps += N

                obs_buf[t] = obs_np
                act_buf[t] = act_np
                lp_buf[t] = lp_t.float().cpu().numpy()
                rew_buf[t] = rew
                done_buf[t] = done.astype(np.float32)
                val_buf[t] = val_t.float().cpu().numpy()

                upd_eps += int(done.sum())
                upd_wins += int((win > 0).sum())
                obs_np = nxt_obs

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                last_val = model.value(torch.from_numpy(obs_np).to(device, non_blocking=True)).float().cpu().numpy()

            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                next_val = val_buf[t + 1] if t + 1 < T else last_val
                non_term = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * non_term - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * non_term * last_gae
                adv[t] = last_gae
            ret = adv + val_buf
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            B = T * N
            b_obs = torch.from_numpy(obs_buf.reshape(B, 12, 16)).to(device, non_blocking=True)
            b_act = torch.from_numpy(act_buf.reshape(B, 3, 4)).to(device, non_blocking=True)
            b_old_lp = torch.from_numpy(lp_buf.reshape(B)).to(device, non_blocking=True)
            b_adv = torch.from_numpy(adv.reshape(B)).to(device, non_blocking=True)
            b_ret = torch.from_numpy(ret.reshape(B)).to(device, non_blocking=True)

            model.train()
            mb_size = 512 if device.type == "cuda" else 256
            last_loss, last_kl, last_ent = 0.0, 0.0, 0.0
            for _ in range(4):
                perm = torch.randperm(B, device=device)
                for start in range(0, B, mb_size):
                    idx = perm[start : start + mb_size]
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        lp, ent, v = model.evaluate(b_obs[idx], b_act[idx])
                        log_ratio = lp - b_old_lp[idx]
                        ratio = torch.exp(log_ratio)
                        s1 = ratio * b_adv[idx]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                        loss = -torch.min(s1, s2).mean() + 0.5 * ((v - b_ret[idx]) ** 2).mean() - 0.01 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        opt.step()
                    last_loss = float(loss.item())
                    last_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    last_ent = float(ent.mean().item())

            elapsed = time.time() - t0
            sps = int((total_steps - initial_steps) / max(0.01, elapsed))
            wr = (upd_wins / max(1, upd_eps)) * 100.0
            writer.writerow([
                upd, total_steps, round(elapsed, 1), sps, STAGE_NAMES[stage], league_gen,
                upd_eps, round(wr, 2), round(float(rew_buf.mean()), 4),
                round(last_loss, 4), round(last_kl, 4), round(last_ent, 3),
            ])
            csv_f.flush()

            if upd == 1 or upd % 5 == 0 or upd == start_upd + max_updates:
                tag = f"selfplay_g{league_gen}" if stage == 4 else STAGE_NAMES[stage]
                print(
                    f"[AlphaStar-PPO upd {upd} | {tag}] steps={total_steps:,} ({sps:,}/s) "
                    f"eps={upd_eps} winrate={wr:.1f}% loss={last_loss:.3f} kl={last_kl:.4f} ent={last_ent:.2f} elapsed={elapsed:.1f}s"
                )

            if stage < 4 and upd_eps >= 40 and wr >= 75.0:
                stage += 1
                best_stage_wr = 0.0
                print(f">>> [CURRICULUM] Dominou estágio anterior ({wr:.1f}%)! Avançando para {STAGE_NAMES[stage]}")
                if stage == 4:
                    league_gen += 1
                    league_pool.append(_cpu_state_dict(model))
                    pick_league_opponent()
                    save_checkpoint(upd)
                obs_np = env.reset(opp_mode=min(stage, 3), base_seed=seed_ctr)
                seed_ctr += N
            elif stage == 4:
                sp_upds_since_snap += 1
                if (upd_eps >= 40 and wr >= 58.0 and sp_upds_since_snap >= 5) or sp_upds_since_snap >= 25:
                    league_gen += 1
                    league_pool.append(_cpu_state_dict(model))
                    if len(league_pool) > MAX_LEAGUE_POOL:
                        league_pool.pop(0)
                    pick_league_opponent()
                    sp_upds_since_snap = 0
                    save_checkpoint(upd)
                    print(f">>> [LEAGUE] Novo snapshot gen={league_gen} salvo (pool={len(league_pool)}, wr={wr:.1f}%)!")
                elif upd % 5 == 0:
                    pick_league_opponent()

            if time.time() - last_ckpt_t >= 180.0 or (stage < 4 and wr > best_stage_wr + 5.0):
                best_stage_wr = max(best_stage_wr, wr)
                save_checkpoint(upd)
                last_ckpt_t = time.time()

        save_checkpoint(upd)
        print(f"Treino encerrado com sucesso! Checkpoint salvo em {out_ckpt} (steps={total_steps:,}, stage={STAGE_NAMES[stage]}, league_gen={league_gen})")
    finally:
        csv_f.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=45.0)
    p.add_argument("--max-updates", type=int, default=100000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="models/alphastar_v1.pt")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    train_gpu_league(
        minutes=args.minutes,
        max_updates=args.max_updates,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        threads=args.threads,
        lr=args.lr,
        out_ckpt=args.out,
        resume=args.resume,
    )
