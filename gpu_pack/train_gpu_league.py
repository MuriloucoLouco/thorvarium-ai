import argparse
import copy
import csv
import math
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
MAX_EXPLOITER_POOL = 6
OBS_FEAT_DIM = 20
DEFAULT_EXPERT_NPZ = os.path.join(os.path.dirname(__file__), "expert_search_buffer.npz")


def _cpu_state_dict(model: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_gpu_league(
    minutes: float = 45.0,
    max_updates: int = 100000,
    num_envs: int = 64,
    rollout_steps: int = 64,
    threads: int = 8,
    lr: float = 3e-4,
    lr_min: float = 8e-5,
    target_steps: int = 60_000_000,
    out_ckpt: str = "models/alphastar_v1.pt",
    metrics_csv: str = "gpu_pack/training_metrics.csv",
    resume: bool = False,
    expert_data: str | None = None,
    expert_weight: float = 0.14,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = ThorvariumAlphaStarNet().to(device)
    opp_model = ThorvariumAlphaStarNet().to(device)
    opp_model.eval()
    exploiter_model = ThorvariumAlphaStarNet().to(device)
    ref_model = ThorvariumAlphaStarNet().to(device)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    RNAD_ETA = 0.015
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    exp_opt = torch.optim.AdamW(exploiter_model.parameters(), lr=lr * 1.2, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_upd = 0
    total_steps = 0
    stage = 0
    best_stage_wr = 0.0
    league_pool = []
    exploiter_pool = []
    league_gen = 0
    exploiter_gen = 0
    rng_py = random.Random(42)

    if resume and os.path.exists(out_ckpt):
        ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "opt_state" in ckpt:
            opt.load_state_dict(ckpt["opt_state"])
        if "exploiter_state" in ckpt:
            exploiter_model.load_state_dict(ckpt["exploiter_state"])
        if "exp_opt_state" in ckpt:
            exp_opt.load_state_dict(ckpt["exp_opt_state"])
        if "ref_state" in ckpt:
            ref_model.load_state_dict(ckpt["ref_state"])
        else:
            ref_model.load_state_dict(model.state_dict())
        ref_model.eval()
        start_upd = int(ckpt.get("update", 0))
        total_steps = int(ckpt.get("total_steps", 0))
        stage = int(ckpt.get("stage", 0))
        league_pool = ckpt.get("league_pool", [])
        exploiter_pool = ckpt.get("exploiter_pool", [])
        league_gen = int(ckpt.get("league_gen", len(league_pool)))
        exploiter_gen = int(ckpt.get("exploiter_gen", len(exploiter_pool)))
        if stage == 4 and league_pool:
            opp_model.load_state_dict(league_pool[-1])
            opp_model.eval()
        print(
            f"[RESUME] Retomando de update={start_upd}, steps={total_steps}, stage={STAGE_NAMES[stage]} "
            f"(league={len(league_pool)}, exploiters={len(exploiter_pool)})"
        )

    # Carrega buffer opcional de Expert Iteration (estados/ações coletados da busca C++ H=2 ~2250+ Elo)
    exp_obs_t = None
    exp_act_t = None
    exp_val_t = None
    exp_count = 0
    exp_path = expert_data if expert_data is not None else (DEFAULT_EXPERT_NPZ if os.path.exists(DEFAULT_EXPERT_NPZ) else "")
    if exp_path and os.path.exists(exp_path) and expert_weight > 0.0:
        npz = np.load(exp_path)
        exp_obs_t = torch.from_numpy(npz["obs"].astype(np.float32)).to(device)
        exp_act_t = torch.from_numpy(npz["act"].astype(np.int64)).to(device)
        exp_val_t = torch.from_numpy(npz["val"].astype(np.float32)).to(device)
        exp_count = int(exp_obs_t.shape[0])
        print(f"[EXPERT ITERATION] Carregado {exp_count:,} transições de busca C++ H=2 de {exp_path} (peso={expert_weight:.2f})")

    initial_steps = total_steps
    params = sum(p.numel() for p in model.parameters())
    print(
        f"Iniciando ThorvariumAlphaStarNet v4/v5 ({params:,} params, 12x20 obs + Black Hole exato + 64 move bins + Coord + KataGo Aux + R-NaD"
        + (f" + ExpertIter({exp_count:,})" if exp_count > 0 else "")
        + f") em device={device} (AMP={use_amp}, envs={num_envs}x{rollout_steps}={num_envs*rollout_steps}/upd, limite={minutes} min)"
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
        writer.writerow([
            "update", "steps", "elapsed_s", "steps_per_s", "stage", "league_gen",
            "episodes", "winrate", "avg_rew", "loss", "kl", "entropy",
            "aux_hp", "aux_opp", "aux_len", "exp_loss", "lr",
        ])

    seed_ctr = 1000 + start_upd * 100
    obs_np = env.reset(opp_mode=min(stage, 3), base_seed=seed_ctr)
    seed_ctr += num_envs

    T = rollout_steps
    N = num_envs

    def pick_league_opponent():
        if not league_pool:
            league_pool.append(_cpu_state_dict(model))
        u = rng_py.random()
        # 25% Exploiters (caçadores de fraquezas), 50% últimos 3 snapshots do Main, 25% histórico
        if exploiter_pool and u < 0.25:
            snap = rng_py.choice(exploiter_pool)
        elif len(league_pool) > 3 and u < 0.75:
            snap = rng_py.choice(league_pool[-3:])
        else:
            snap = rng_py.choice(league_pool)
        opp_model.load_state_dict(snap)
        opp_model.eval()

    def save_checkpoint(upd_idx: int):
        torch.save(
            {
                "version": 4,
                "feat_dim": model.feat_dim,
                "d_model": model.d_model,
                "n_layers": model.n_layers,
                "move_bins": model.move_bins,
                "use_coord": model.use_coord,
                "state_dict": model.state_dict(),
                "opt_state": opt.state_dict(),
                "exploiter_state": exploiter_model.state_dict(),
                "exp_opt_state": exp_opt.state_dict(),
                "ref_state": ref_model.state_dict(),
                "update": upd_idx,
                "total_steps": total_steps,
                "stage": stage,
                "league_gen": league_gen,
                "exploiter_gen": exploiter_gen,
                "league_pool": league_pool[-MAX_LEAGUE_POOL:],
                "exploiter_pool": exploiter_pool[-MAX_EXPLOITER_POOL:],
                "params": params,
            },
            out_ckpt,
        )

    if stage == 4:
        pick_league_opponent()

    try:
        upd = start_upd
        sp_upds_since_snap = 0
        sp_cycle = 0
        while upd < start_upd + max_updates and time.time() < deadline:
            upd += 1
            # In Stage 4, every 16 updates: 12 Main Agent updates + 4 Exploiter updates (hunting Main's weaknesses!)
            is_exploiter_turn = (stage == 4) and ((sp_cycle % 16) >= 12)
            active_model = exploiter_model if is_exploiter_turn else model
            active_opt = exp_opt if is_exploiter_turn else opt
            if is_exploiter_turn:
                if (sp_cycle % 16) == 12:
                    # Sync opponent to current Main Agent so Exploiter hunts Main's exact flaws
                    opp_model.load_state_dict(_cpu_state_dict(model))
                    opp_model.eval()
                    if exploiter_gen == 0:
                        exploiter_model.load_state_dict(_cpu_state_dict(model))
            elif stage == 4 and (sp_cycle % 16) == 0:
                pick_league_opponent()

            obs_buf = np.zeros((T, N, 12, OBS_FEAT_DIM), dtype=np.float32)
            act_buf = np.zeros((T, N, 3, 4), dtype=np.int64)
            lp_buf = np.zeros((T, N), dtype=np.float32)
            rew_buf = np.zeros((T, N), dtype=np.float32)
            done_buf = np.zeros((T, N), dtype=np.float32)
            val_buf = np.zeros((T, N), dtype=np.float32)
            upd_wins, upd_eps = 0, 0

            active_model.eval()
            for t in range(T):
                obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    act_t, lp_t, val_t = active_model.act(obs_t)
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
                # R-NaD (Regularized Nash Dynamics, DeepNash): regulariza recompensa na Fase 4 ancorada na ref_model
                if stage == 4 and not is_exploiter_turn:
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        ref_lp_t, _, _ = ref_model.evaluate(obs_t, act_t)
                    kl_step = np.clip((lp_t.float() - ref_lp_t.float()).cpu().numpy(), -10.0, 10.0)
                    rew = rew - RNAD_ETA * kl_step
                rew_buf[t] = rew
                done_buf[t] = done.astype(np.float32)
                val_buf[t] = val_t.float().cpu().numpy()

                upd_eps += int(done.sum())
                upd_wins += int((win > 0).sum())
                obs_np = nxt_obs

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                last_val = active_model.value(torch.from_numpy(obs_np).to(device, non_blocking=True)).float().cpu().numpy()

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

            # Alvos Auxiliares estilo KataGo (zero custo extra de simulador, zero custo em inferência C++!)
            aux_hp_tgt = np.zeros((T, N, 6), dtype=np.float32)
            aux_hp_mask = np.zeros((T, N), dtype=np.float32)
            aux_opp_dir = np.zeros((T, N, 3), dtype=np.int64)
            aux_opp_mask = np.zeros((T, N, 3), dtype=np.float32)
            aux_len_tgt = np.zeros((T, N), dtype=np.float32)
            aux_len_mask = np.zeros((T, N), dtype=np.float32)
            steps_to_end = np.full(N, -1.0, dtype=np.float32)
            for t in reversed(range(T)):
                for e in range(N):
                    if done_buf[t, e] > 0.5:
                        steps_to_end[e] = 1.0
                    elif steps_to_end[e] > 0:
                        steps_to_end[e] += 1.0
                valid_len = steps_to_end > 0
                aux_len_tgt[t, valid_len] = np.clip(steps_to_end[valid_len] / 32.0, 0.0, 1.0)
                aux_len_mask[t, valid_len] = 1.0

                if t + 3 < T:
                    no_done = (done_buf[t : t + 3].sum(axis=0) < 0.5)
                    # feature 0 = alive, feature 2 = hp / max_hp (intervalo [0, 1])
                    aux_hp_tgt[t] = obs_buf[t + 3, :, :6, 0] * obs_buf[t + 3, :, :6, 2]
                    aux_hp_mask[t] = no_done.astype(np.float32)

                if t + 1 < T:
                    no_done1 = (done_buf[t] < 0.5)
                    # features 5, 6 em obs[t+1] são (sx - prev_x)/360 e (sy - prev_y)/360 do turno t!
                    edx = obs_buf[t + 1, :, 3:6, 5]
                    edy = obs_buf[t + 1, :, 3:6, 6]
                    alive_e = (obs_buf[t + 1, :, 3:6, 0] > 0.5) & ((np.abs(edx) + np.abs(edy)) > 0.02)
                    ang = np.arctan2(edy, edx)
                    sector = np.floor(((ang + np.pi) / (2.0 * np.pi)) * 16.0).astype(np.int64) % 16
                    aux_opp_dir[t] = sector
                    aux_opp_mask[t] = (alive_e & no_done1[:, None]).astype(np.float32)

            B = T * N
            b_obs = torch.from_numpy(obs_buf.reshape(B, 12, OBS_FEAT_DIM)).to(device, non_blocking=True)
            b_act = torch.from_numpy(act_buf.reshape(B, 3, 4)).to(device, non_blocking=True)
            b_old_lp = torch.from_numpy(lp_buf.reshape(B)).to(device, non_blocking=True)
            b_adv = torch.from_numpy(adv.reshape(B)).to(device, non_blocking=True)
            b_ret = torch.from_numpy(ret.reshape(B)).to(device, non_blocking=True)
            b_aux_hp = torch.from_numpy(aux_hp_tgt.reshape(B, 6)).to(device, non_blocking=True)
            b_aux_hp_m = torch.from_numpy(aux_hp_mask.reshape(B)).to(device, non_blocking=True)
            b_aux_opp = torch.from_numpy(aux_opp_dir.reshape(B, 3)).to(device, non_blocking=True)
            b_aux_opp_m = torch.from_numpy(aux_opp_mask.reshape(B, 3)).to(device, non_blocking=True)
            b_aux_len = torch.from_numpy(aux_len_tgt.reshape(B)).to(device, non_blocking=True)
            b_aux_len_m = torch.from_numpy(aux_len_mask.reshape(B)).to(device, non_blocking=True)

            # Cosine LR schedule suave até target_steps (estabiliza liga longa 35M-60M steps!)
            prog = min(1.0, total_steps / max(1.0, float(target_steps)))
            cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))
            if not is_exploiter_turn:
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
            # Decai suavemente o peso do Expert Iteration ao longo dos steps para permitir que o Self-Play supere a busca!
            eff_exp_w = expert_weight * max(0.35, 1.0 - 0.65 * prog) if (exp_count > 0 and not is_exploiter_turn and stage >= 3) else 0.0

            active_model.train()
            mb_size = 512 if device.type == "cuda" else 256
            exp_mb = min(128, exp_count) if eff_exp_w > 0.0 else 0
            last_loss, last_kl, last_ent = 0.0, 0.0, 0.0
            last_hp, last_opp, last_len, last_exp = 0.0, 0.0, 0.0, 0.0
            for _ in range(4):
                perm = torch.randperm(B, device=device)
                for start in range(0, B, mb_size):
                    idx = perm[start : start + mb_size]
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        lp, ent, v, p_hp, p_opp, p_len = active_model.evaluate(b_obs[idx], b_act[idx], return_aux=True)
                        log_ratio = lp - b_old_lp[idx]
                        ratio = torch.exp(log_ratio)
                        s1 = ratio * b_adv[idx]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                        ppo_loss = -torch.min(s1, s2).mean() + 0.5 * ((v - b_ret[idx]) ** 2).mean() - 0.01 * ent.mean()

                        hp_loss = (((p_hp - b_aux_hp[idx]) ** 2).mean(dim=-1) * b_aux_hp_m[idx]).sum() / b_aux_hp_m[idx].sum().clamp(min=1.0)
                        opp_ce = nn.functional.cross_entropy(p_opp.reshape(-1, 16), b_aux_opp[idx].reshape(-1), reduction="none").reshape(-1, 3)
                        opp_loss = (opp_ce * b_aux_opp_m[idx]).sum() / b_aux_opp_m[idx].sum().clamp(min=1.0)
                        len_loss = (((p_len - b_aux_len[idx]) ** 2) * b_aux_len_m[idx]).sum() / b_aux_len_m[idx].sum().clamp(min=1.0)
                        loss = ppo_loss + 0.15 * hp_loss + 0.08 * opp_loss + 0.05 * len_loss

                        exp_loss_val = 0.0
                        if exp_mb > 0:
                            eidx = torch.randint(0, exp_count, (exp_mb,), device=device)
                            e_lp, _, e_v = active_model.evaluate(exp_obs_t[eidx], exp_act_t[eidx], return_aux=False)
                            # Autoregressive BC + Search-Value distillation da busca C++ H=2 (~2250+ Elo)
                            e_pol_loss = -e_lp.mean() / 3.0
                            e_val_loss = ((e_v - exp_val_t[eidx]) ** 2).mean()
                            exp_loss = 0.35 * e_pol_loss + 0.65 * e_val_loss
                            loss = loss + eff_exp_w * exp_loss
                            exp_loss_val = float(exp_loss.item())
                    active_opt.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(active_opt)
                        nn.utils.clip_grad_norm_(active_model.parameters(), 0.5)
                        scaler.step(active_opt)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(active_model.parameters(), 0.5)
                        active_opt.step()
                    last_loss = float(loss.item())
                    last_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    last_ent = float(ent.mean().item())
                    last_hp = float(hp_loss.item())
                    last_opp = float(opp_loss.item())
                    last_len = float(len_loss.item())
                    last_exp = exp_loss_val

            elapsed = time.time() - t0
            sps = int((total_steps - initial_steps) / max(0.01, elapsed))
            wr = (upd_wins / max(1, upd_eps)) * 100.0
            role_tag = f"exploiter_e{exploiter_gen}" if is_exploiter_turn else (f"selfplay_g{league_gen}" if stage == 4 else STAGE_NAMES[stage])
            writer.writerow([
                upd, total_steps, round(elapsed, 1), sps, role_tag, league_gen,
                upd_eps, round(wr, 2), round(float(rew_buf.mean()), 4),
                round(last_loss, 4), round(last_kl, 4), round(last_ent, 3),
                round(last_hp, 4), round(last_opp, 4), round(last_len, 4), round(last_exp, 4), round(cur_lr, 6),
            ])
            csv_f.flush()

            if upd == 1 or upd % 5 == 0 or upd == start_upd + max_updates:
                exp_str = f" exp={last_exp:.2f}" if exp_mb > 0 else ""
                print(
                    f"[AlphaStar-v5 upd {upd} | {role_tag}] steps={total_steps:,} ({sps:,}/s) "
                    f"eps={upd_eps} winrate={wr:.1f}% loss={last_loss:.3f} kl={last_kl:.4f} ent={last_ent:.2f} "
                    f"aux(hp={last_hp:.3f},opp={last_opp:.2f},len={last_len:.3f}){exp_str} lr={cur_lr:.1e} elapsed={elapsed:.1f}s"
                )
            if stage == 4 and not is_exploiter_turn and (upd % 20 == 0):
                ref_model.load_state_dict(_cpu_state_dict(model))
                ref_model.eval()

            if stage < 4 and upd_eps >= 40 and wr >= 75.0:
                stage += 1
                best_stage_wr = 0.0
                print(f">>> [CURRICULUM] Dominou estágio anterior ({wr:.1f}%)! Avançando para {STAGE_NAMES[stage]}")
                if stage == 4:
                    league_gen += 1
                    league_pool.append(_cpu_state_dict(model))
                    exploiter_model.load_state_dict(_cpu_state_dict(model))
                    ref_model.load_state_dict(_cpu_state_dict(model))
                    ref_model.eval()
                    pick_league_opponent()
                    save_checkpoint(upd)
                obs_np = env.reset(opp_mode=min(stage, 3), base_seed=seed_ctr)
                seed_ctr += N
            elif stage == 4:
                sp_cycle += 1
                if is_exploiter_turn:
                    if upd_eps >= 25 and wr >= 52.0:
                        exploiter_gen += 1
                        exploiter_pool.append(_cpu_state_dict(exploiter_model))
                        if len(exploiter_pool) > MAX_EXPLOITER_POOL:
                            exploiter_pool.pop(0)
                        print(f">>> [EXPLOITER] Fraqueza encontrada (wr={wr:.1f}% vs Main)! Exploiter e{exploiter_gen} adicionado à Liga (pool={len(exploiter_pool)})")
                else:
                    sp_upds_since_snap += 1
                    if (upd_eps >= 40 and wr >= 58.0 and sp_upds_since_snap >= 5) or sp_upds_since_snap >= 25:
                        league_gen += 1
                        league_pool.append(_cpu_state_dict(model))
                        if len(league_pool) > MAX_LEAGUE_POOL:
                            league_pool.pop(0)
                        pick_league_opponent()
                        sp_upds_since_snap = 0
                        save_checkpoint(upd)
                        print(f">>> [LEAGUE] Novo snapshot gen={league_gen} salvo (pool={len(league_pool)}, exploiters={len(exploiter_pool)}, wr={wr:.1f}%)!")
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
    p.add_argument("--lr-min", type=float, default=8e-5)
    p.add_argument("--target-steps", type=int, default=60_000_000)
    p.add_argument("--out", default="models/alphastar_v4.pt")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--expert-data", default=None, help="Caminho para expert_search_buffer.npz (auto-detecta se existir em gpu_pack/)")
    p.add_argument("--expert-weight", type=float, default=0.14)
    args = p.parse_args()
    train_gpu_league(
        minutes=args.minutes,
        max_updates=args.max_updates,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        threads=args.threads,
        lr=args.lr,
        lr_min=args.lr_min,
        target_steps=args.target_steps,
        out_ckpt=args.out,
        resume=args.resume,
        expert_data=args.expert_data,
        expert_weight=args.expert_weight,
    )
