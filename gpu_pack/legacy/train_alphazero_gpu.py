import argparse
import csv
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_pack.model_v6 import ThorvariumV6Net
from gpu_pack.native_env import NativeVecThorvariumEnv


def batched_cfr_plus(q_mat: torch.Tensor, iters: int = 40):
    """
    Resolve N jogos soma-zero K x M simultaneamente na GPU via CFR+ / RM+ vetorizado!
      q_mat: [N, K, M]
    Retorna:
      row_strat: [N, K] (estratégia média de equilíbrio do jogador linha)
      col_strat: [N, M] (estratégia média de equilíbrio do jogador coluna)
      eq_val:    [N]    (valor de equilíbrio row^T Q col)
    """
    N, K, M = q_mat.shape
    device = q_mat.device
    reg_r = torch.zeros((N, K), device=device, dtype=torch.float32)
    reg_c = torch.zeros((N, M), device=device, dtype=torch.float32)
    sum_r = torch.zeros((N, K), device=device, dtype=torch.float32)
    sum_c = torch.zeros((N, M), device=device, dtype=torch.float32)
    q = q_mat.float()

    for t in range(1, iters + 1):
        tr = reg_r.sum(dim=-1, keepdim=True)
        sr = torch.where(tr > 1e-9, reg_r / tr.clamp(min=1e-9), torch.full_like(reg_r, 1.0 / K))
        tc = reg_c.sum(dim=-1, keepdim=True)
        sc = torch.where(tc > 1e-9, reg_c / tc.clamp(min=1e-9), torch.full_like(reg_c, 1.0 / M))

        u_r = torch.bmm(q, sc.unsqueeze(-1)).squeeze(-1)         # [N, K]
        v = (sr * u_r).sum(dim=-1, keepdim=True)                 # [N, 1]
        u_c = torch.bmm(sr.unsqueeze(1), q).squeeze(1)           # [N, M]

        reg_r = (reg_r + (u_r - v)).clamp(min=0.0)
        reg_c = (reg_c + (v - u_c)).clamp(min=0.0)
        sum_r = sum_r + float(t) * sr
        sum_c = sum_c + float(t) * sc

    row_strat = sum_r / sum_r.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    col_strat = sum_c / sum_c.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    eq_val = torch.bmm(row_strat.unsqueeze(1), torch.bmm(q, col_strat.unsqueeze(-1))).squeeze(-1).squeeze(-1)
    return row_strat, col_strat, eq_val


class ReplayBufferV6:
    """Buffer circular em RAM para trajetórias do Volante AlphaZero (s, actions_K, opp_M, pi_search, v_target, q_mat)."""

    def __init__(self, capacity: int, k_samples: int, m_samples: int):
        self.capacity = int(capacity)
        self.k_samples = int(k_samples)
        self.m_samples = int(m_samples)
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, 12, 20), dtype=np.float32)
        self.my_acts = np.zeros((capacity, k_samples, 3, 4), dtype=np.int32)
        self.opp_acts = np.zeros((capacity, m_samples, 3, 4), dtype=np.int32)
        self.pi_search = np.zeros((capacity, k_samples), dtype=np.float32)
        self.v_target = np.zeros((capacity,), dtype=np.float32)
        self.q_target = np.zeros((capacity, k_samples, m_samples), dtype=np.float32)

    def add_batch(self, obs, my_acts, opp_acts, pi_search, v_target, q_target):
        n = obs.shape[0]
        if n == 0:
            return
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idx] = obs
        self.my_acts[idx] = my_acts
        self.opp_acts[idx] = opp_acts
        self.pi_search[idx] = pi_search
        self.v_target[idx] = v_target
        self.q_target[idx] = q_target
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.my_acts[idx]).long().to(device, non_blocking=True),
            torch.from_numpy(self.opp_acts[idx]).long().to(device, non_blocking=True),
            torch.from_numpy(self.pi_search[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.v_target[idx]).to(device, non_blocking=True),
            torch.from_numpy(self.q_target[idx]).to(device, non_blocking=True),
        )


@torch.no_grad()
def eval_vs_bot(
    model: ThorvariumV6Net,
    device: torch.device,
    use_amp: bool,
    amp_dtype,
    opp_mode: int = 2,
    num_games: int = 32,
    threads: int = 4,
    seed: int = 99991,
) -> float:
    """Avaliação rápida (greedy pure) contra bots fixos do C++ (`opp_mode=2` dificil, `3` meta_m5_mix)."""
    model.eval()
    eval_env = NativeVecThorvariumEnv(num_envs=num_games, threads=threads)
    try:
        obs = eval_env.reset(opp_mode=opp_mode, base_seed=seed)
        finished = np.zeros(num_games, dtype=bool)
        scores = np.full(num_games, 0.5, dtype=np.float32)
        for step in range(36):
            obs_t = torch.from_numpy(obs).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                acts_t, _, _, _ = model.sample_k_actions(obs_t, k_samples=1, temp=0.0)
            acts_np = acts_t[:, 0].cpu().numpy().astype(np.int32)
            obs, _, done, win = eval_env.step(acts_np, opp_mode=opp_mode, next_seed=seed + (step + 1) * 97)
            newly_done = (done > 0) & (~finished)
            if newly_done.any():
                scores[newly_done] = np.where(win[newly_done] > 0, 1.0, np.where(win[newly_done] < 0, 0.0, 0.5))
                finished |= newly_done
            if finished.all():
                break
        return float(scores.mean())
    finally:
        eval_env.close()


def _cpu_state_dict(model: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_alphazero_v6(
    preset: str = "small",
    minutes: float = 60.0,
    max_iters: int = 100000,
    num_envs: int = 64,
    threads: int = 8,
    k_samples: int = 4,
    m_samples: int = 4,
    h2_top: int = 0,
    h2_weight: float = 0.45,
    steps_per_iter: int = 16,
    train_steps_per_iter: int = 8,
    batch_size: int = 256,
    buffer_size: int = 100000,
    lr: float = 3e-4,
    lr_min: float = 5e-5,
    ent_coef: float = 0.010,
    gamma: float = 0.96,
    mc_weight: float = 0.55,
    league_every: int = 40,
    eval_every: int = 20,
    out_ckpt: str = "models/alphazero_v6.pt",
    metrics_csv: str = "gpu_pack/v6_metrics.csv",
    resume: bool = False,
    save_every_min: float = 15.0,
    seed: int = 42,
    cuda_env: bool = False,
):
    """
    Loop AlphaZero / Student-of-Games v6 (GPU-Batched Sampled Nash Search no Self-Play):
      1. Para cada um dos N ambientes em paralelo, a rede amostra K ações próprias e M ações oponentes
         (75% self-play atual + 25% oponente de snapshot histórico da Liga para evitar ciclos RPS).
      2. C++ OpenMP (`vec_eval_pairs`) simula TODOS os N * K * M pares simultâneos sem mutar os ambientes.
      3. GPU avalia todos os N * K * M estados futuros em 1 único batch (`HL-Gauss` V_next).
      4. GPU resolve os N jogos soma-zero K x M via `batched_cfr_plus` -> obtém (pi_search, v_search, Q_mat).
      5. Trajetórias por episódio aguardam o desfecho real z em {-1, 0, +1} e gravam alvo híbrido
         AlphaZero/KataGo: v_target = mc_weight * z + (1 - mc_weight) * v_search (sem drift de TD puro!).
      6. Avaliação periódica contra `dificil` e `meta_m5_mix` + checkpoints atômicos com `--resume`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_py = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = ThorvariumV6Net.from_preset(preset).to(device)
    opp_league_model = ThorvariumV6Net.from_preset(preset).to(device)
    opp_league_model.load_state_dict(model.state_dict())
    opp_league_model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_iter = 0
    total_env_steps = 0
    total_search_evals = 0
    league_pool = []
    MAX_LEAGUE_POOL = 8

    if resume and os.path.exists(out_ckpt):
        ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "opt_state" in ckpt:
            opt.load_state_dict(ckpt["opt_state"])
        start_iter = int(ckpt.get("iter", 0))
        total_env_steps = int(ckpt.get("total_env_steps", 0))
        total_search_evals = int(ckpt.get("total_search_evals", 0))
        league_pool = ckpt.get("league_pool", [])
        if league_pool:
            opp_league_model.load_state_dict(league_pool[-1])
        else:
            opp_league_model.load_state_dict(model.state_dict())
        opp_league_model.eval()
        print(
            f"[RESUME v6] iter={start_iter} env_steps={total_env_steps:,} "
            f"search_evals={total_search_evals:,} league={len(league_pool)}"
        )

    use_cuda_env = bool(cuda_env and device.type == "cuda")
    if use_cuda_env:
        from gpu_pack.cuda_env import CudaVecThorvariumEnv
        env = CudaVecThorvariumEnv(num_envs=num_envs)
        obs_t_live = env.reset_gpu(opp_mode=3, base_seed=seed + start_iter * 1009)
        obs = obs_t_live.cpu().numpy()
        print(f"[CUDA-ENV] 100% GPU-resident physics enabled (num_envs={num_envs})", flush=True)
    else:
        env = NativeVecThorvariumEnv(num_envs=num_envs, threads=threads)
        obs = env.reset(opp_mode=3, base_seed=seed + start_iter * 1009)
        obs_t_live = None
    buf = ReplayBufferV6(capacity=buffer_size, k_samples=k_samples, m_samples=m_samples)
    # Buffers por episódio para combinar resultado real z (Monte Carlo) com v_search (Nash)
    ep_trajs = [[] for _ in range(num_envs)]
    n_league_envs = max(0, num_envs // 4)

    os.makedirs(os.path.dirname(out_ckpt) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(metrics_csv) or ".", exist_ok=True)
    write_hdr = not os.path.exists(metrics_csv) or not resume
    csv_f = open(metrics_csv, "a", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    if write_hdr:
        csv_w.writerow([
            "iter", "elapsed_s", "env_steps", "search_evals",
            "loss_pi", "loss_v", "loss_q", "mean_eq_v", "wr_dificil", "wr_meta", "lr",
        ])

    print(
        f"[AlphaZero v6] device={device} amp={amp_dtype if use_amp else 'fp32'} preset={preset} "
        f"({n_params/1e6:.2f}M params) envs={num_envs} (league={n_league_envs}) "
        f"KxM={k_samples}x{m_samples} h2_top={h2_top} minutes={minutes}"
    )

    t0 = time.time()
    last_save = t0
    deadline = t0 + minutes * 60.0
    next_seed = seed * 1000 + start_iter * 997
    last_wr_dif = -1.0
    last_wr_meta = -1.0

    def save_checkpoint(cur_iter: int):
        tmp_path = out_ckpt + ".tmp"
        torch.save(
            {
                "preset": preset,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_layers": model.n_layers,
                "value_bins": model.value_bins,
                "q_dim": model.q_dim,
                "state_dict": _cpu_state_dict(model),
                "opt_state": opt.state_dict(),
                "league_pool": league_pool[-MAX_LEAGUE_POOL:],
                "iter": cur_iter,
                "total_env_steps": total_env_steps,
                "total_search_evals": total_search_evals,
            },
            tmp_path,
        )
        os.replace(tmp_path, out_ckpt)

    def flush_episode(env_idx: int, z_outcome: float):
        traj = ep_trajs[env_idx]
        if not traj:
            return
        L = len(traj)
        o_own = np.empty((L, 12, 20), dtype=np.float32)
        o_opp = np.empty((L, 12, 20), dtype=np.float32)
        a_own = np.empty((L, k_samples, 3, 4), dtype=np.int32)
        a_opp = np.empty((L, m_samples, 3, 4), dtype=np.int32)
        pi_own = np.empty((L, k_samples), dtype=np.float32)
        pi_opp = np.empty((L, m_samples), dtype=np.float32)
        v_own = np.empty((L,), dtype=np.float32)
        q_own = np.empty((L, k_samples, m_samples), dtype=np.float32)
        q_opp = np.empty((L, m_samples, k_samples), dtype=np.float32)

        for idx_t, item in enumerate(traj):
            disc_z = z_outcome * (gamma ** (L - 1 - idx_t))
            v_hyb = float(np.clip(mc_weight * disc_z + (1.0 - mc_weight) * item[6], -1.0, 1.0))
            o_own[idx_t] = item[0]
            o_opp[idx_t] = item[1]
            a_own[idx_t] = item[2]
            a_opp[idx_t] = item[3]
            pi_own[idx_t] = item[4]
            pi_opp[idx_t] = item[5]
            v_own[idx_t] = v_hyb
            q_own[idx_t] = item[7]
            q_opp[idx_t] = -item[7].T

        buf.add_batch(o_own, a_own, a_opp, pi_own, v_own, q_own)
        # Simetria 2x grátis para envs de self-play puro (e também válida sob busca Nash para todos)
        buf.add_batch(o_opp, a_opp, a_own, pi_opp, -v_own, q_opp)
        traj.clear()

    try:
        for it in range(start_iter + 1, start_iter + max_iters + 1):
            if time.time() >= deadline:
                break

            # Atualiza snapshot histórico da Liga periodicamente
            if it % league_every == 0:
                league_pool.append(_cpu_state_dict(model))
                if len(league_pool) > MAX_LEAGUE_POOL:
                    league_pool.pop(0)
            if league_pool and n_league_envs > 0:
                opp_league_model.load_state_dict(rng_py.choice(league_pool))
                opp_league_model.eval()

            # 1. Self-Play com Busca de Equilíbrio Sampled Nash em lote na GPU!
            model.eval()
            iter_eq_vals = []
            iter_uniq_k = []
            for _ in range(steps_per_iter):
                if use_cuda_env:
                    obs_t = obs_t_live
                    opp_obs_t = env.get_opp_obs_gpu()
                    opp_obs = opp_obs_t.cpu().numpy()
                else:
                    opp_obs = env.get_opp_obs()
                    obs_t = torch.from_numpy(obs).to(device)
                    opp_obs_t = torch.from_numpy(opp_obs).to(device)

                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    my_acts_t, _, _, _ = model.sample_k_actions(obs_t, k_samples=k_samples, temp=1.0)
                    if league_pool and n_league_envs > 0:
                        opp_a_l, _, _, _ = opp_league_model.sample_k_actions(opp_obs_t[:n_league_envs], k_samples=m_samples, temp=1.0)
                        opp_a_s, _, _, _ = model.sample_k_actions(opp_obs_t[n_league_envs:], k_samples=m_samples, temp=1.0)
                        opp_acts_t = torch.cat([opp_a_l, opp_a_s], dim=0)
                    else:
                        opp_acts_t, _, _, _ = model.sample_k_actions(opp_obs_t, k_samples=m_samples, temp=1.0)

                my_acts_np = my_acts_t.cpu().numpy().astype(np.int32)
                opp_acts_np = opp_acts_t.cpu().numpy().astype(np.int32)
                # Telemetria de diversidade real dos K candidatos (anti-colapso!)
                flat_my = my_acts_np.reshape(num_envs, k_samples, 12)
                uniq_cnt = sum(len({tuple(flat_my[e, k]) for k in range(k_samples)}) for e in range(min(num_envs, 16)))
                iter_uniq_k.append(uniq_cnt / max(1, min(num_envs, 16)))

                NKM = num_envs * k_samples * m_samples
                total_search_evals += NKM

                if use_cuda_env:
                    obs_own_next_t, obs_opp_next_t, rew_t, done_i_t = env.eval_pairs_gpu(my_acts_t, opp_acts_t)
                    done_t = done_i_t.float()
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        _, _, _, v1 = model.encode(obs_own_next_t.view(NKM, 12, 20))
                        _, _, _, v2 = model.encode(obs_opp_next_t.view(NKM, 12, 20))
                        v_next = (0.5 * (v1 - v2)).view(num_envs, k_samples, m_samples)
                else:
                    obs_own_next, obs_opp_next, rew_km, done_km = env.eval_pairs(my_acts_np, opp_acts_np)
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        o1 = torch.from_numpy(obs_own_next.reshape(NKM, 12, 20)).to(device)
                        o2 = torch.from_numpy(obs_opp_next.reshape(NKM, 12, 20)).to(device)
                        _, _, _, v1 = model.encode(o1)
                        _, _, _, v2 = model.encode(o2)
                        v_next = (0.5 * (v1 - v2)).view(num_envs, k_samples, m_samples)
                    rew_t = torch.from_numpy(rew_km).to(device)
                    done_t = torch.from_numpy(done_km).to(device).float()
                q_mat = (rew_t + gamma * (1.0 - done_t) * v_next).clamp(-1.0, 1.0)

                # Lookahead seletivo H=2 nos top-P pares ativos do equilíbrio de Nash (+25% compute -> busca multi-ply real!)
                has_h2 = use_cuda_env or hasattr(env.lib, "vec_eval_pairs_h2")
                if h2_top > 0 and has_h2:
                    P = min(h2_top, k_samples * m_samples)
                    r1, c1, _ = batched_cfr_plus(q_mat, iters=20)
                    joint_prob = (r1.unsqueeze(2) * c1.unsqueeze(1)).view(num_envs, k_samples * m_samples)
                    top_idx = torch.topk(joint_prob, k=P, dim=-1).indices  # [N, P]
                    top_k = top_idx // m_samples
                    top_m = top_idx % m_samples
                    NP = num_envs * P

                    if use_cuda_env:
                        env_idx_t = torch.arange(num_envs, device=device).unsqueeze(1)
                        own_t1_sel_t = my_acts_t[env_idx_t, top_k]   # [N, P, 3, 4]
                        opp_t1_sel_t = opp_acts_t[env_idx_t, top_m]  # [N, P, 3, 4]
                        obs1_own_sel_t = obs_own_next_t[env_idx_t, top_k, top_m]  # [N, P, 12, 20]
                        obs1_opp_sel_t = obs_opp_next_t[env_idx_t, top_k, top_m]  # [N, P, 12, 20]
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            a_my2, _, _, _ = model.sample_k_actions(obs1_own_sel_t.reshape(NP, 12, 20), k_samples=1, temp=0.0)
                            a_op2, _, _, _ = model.sample_k_actions(obs1_opp_sel_t.reshape(NP, 12, 20), k_samples=1, temp=0.0)
                        own_t2_t = a_my2[:, 0].view(num_envs, P, 3, 4)
                        opp_t2_t = a_op2[:, 0].view(num_envs, P, 3, 4)
                        obs_own2_t, obs_opp2_t, rew2_t, done2_i_t = env.eval_pairs_h2_gpu(
                            own_t1_sel_t, opp_t1_sel_t, own_t2_t, opp_t2_t
                        )
                        total_search_evals += NP
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            _, _, _, v1_2 = model.encode(obs_own2_t.view(NP, 12, 20))
                            _, _, _, v2_2 = model.encode(obs_opp2_t.view(NP, 12, 20))
                            v_next2 = (0.5 * (v1_2 - v2_2)).view(num_envs, P)
                        rew1_sel = rew_t[env_idx_t, top_k, top_m]
                        done1_sel = done_t[env_idx_t, top_k, top_m]
                        done2_t = done2_i_t.float()
                    else:
                        top_k_np = top_k.cpu().numpy()
                        top_m_np = top_m.cpu().numpy()
                        env_arange = np.arange(num_envs)[:, None]
                        own_t1_sel = my_acts_np[env_arange, top_k_np]
                        opp_t1_sel = opp_acts_np[env_arange, top_m_np]
                        obs1_own_sel = obs_own_next[env_arange, top_k_np, top_m_np]
                        obs1_opp_sel = obs_opp_next[env_arange, top_k_np, top_m_np]
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            a_my2, _, _, _ = model.sample_k_actions(
                                torch.from_numpy(obs1_own_sel.reshape(NP, 12, 20)).to(device), k_samples=1, temp=0.0
                            )
                            a_op2, _, _, _ = model.sample_k_actions(
                                torch.from_numpy(obs1_opp_sel.reshape(NP, 12, 20)).to(device), k_samples=1, temp=0.0
                            )
                        own_t2_np = a_my2[:, 0].cpu().numpy().reshape(num_envs, P, 3, 4).astype(np.int32)
                        opp_t2_np = a_op2[:, 0].cpu().numpy().reshape(num_envs, P, 3, 4).astype(np.int32)
                        obs_own2, obs_opp2, rew2_np, done2_np = env.eval_pairs_h2(own_t1_sel, opp_t1_sel, own_t2_np, opp_t2_np)
                        total_search_evals += NP
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            _, _, _, v1_2 = model.encode(torch.from_numpy(obs_own2.reshape(NP, 12, 20)).to(device))
                            _, _, _, v2_2 = model.encode(torch.from_numpy(obs_opp2.reshape(NP, 12, 20)).to(device))
                            v_next2 = (0.5 * (v1_2 - v2_2)).view(num_envs, P)
                        rew1_sel = torch.from_numpy(rew_km[env_arange, top_k_np, top_m_np]).to(device)
                        done1_sel = torch.from_numpy(done_km[env_arange, top_k_np, top_m_np]).to(device).float()
                        rew2_t = torch.from_numpy(rew2_np).to(device)
                        done2_t = torch.from_numpy(done2_np).to(device).float()

                    q_h2_sel = (
                        rew1_sel + gamma * (1.0 - done1_sel) * (rew2_t + gamma * (1.0 - done2_t) * v_next2)
                    ).clamp(-1.0, 1.0)

                    q_flat = q_mat.view(num_envs, k_samples * m_samples)
                    q_old_sel = q_flat.gather(1, top_idx)
                    q_blend_sel = ((1.0 - h2_weight) * q_old_sel + h2_weight * q_h2_sel).clamp(-1.0, 1.0)
                    q_flat.scatter_(1, top_idx, q_blend_sel)
                    q_mat = q_flat.view(num_envs, k_samples, m_samples)

                row_strat, col_strat, eq_val = batched_cfr_plus(q_mat, iters=35)
                iter_eq_vals.append(float(eq_val.mean().item()))

                row_np = row_strat.cpu().numpy()
                col_np = col_strat.cpu().numpy()
                eq_np = eq_val.cpu().numpy()
                q_np = q_mat.cpu().numpy()

                for e_i in range(num_envs):
                    ep_trajs[e_i].append((
                        obs[e_i].copy(),
                        opp_obs[e_i].copy(),
                        my_acts_np[e_i],
                        opp_acts_np[e_i],
                        row_np[e_i],
                        col_np[e_i],
                        float(eq_np[e_i]),
                        q_np[e_i],
                    ))

                chosen_my_idx_t = torch.multinomial(row_strat.clamp(min=1e-6), 1).squeeze(-1)
                chosen_opp_idx_t = torch.multinomial(col_strat.clamp(min=1e-6), 1).squeeze(-1)
                next_seed += num_envs
                if use_cuda_env:
                    env_idx_1d = torch.arange(num_envs, device=device)
                    step_my_t = my_acts_t[env_idx_1d, chosen_my_idx_t]
                    step_opp_t = opp_acts_t[env_idx_1d, chosen_opp_idx_t]
                    obs_t_live, step_rew_t, step_done_t, step_win_t = env.step_selfplay_gpu(
                        step_my_t, step_opp_t, next_seed=next_seed
                    )
                    obs = obs_t_live.cpu().numpy()
                    step_rew = step_rew_t.cpu().numpy()
                    step_done = step_done_t.cpu().numpy()
                    step_win = step_win_t.cpu().numpy()
                else:
                    chosen_my_idx = chosen_my_idx_t.cpu().numpy()
                    chosen_opp_idx = chosen_opp_idx_t.cpu().numpy()
                    step_my = my_acts_np[np.arange(num_envs), chosen_my_idx]
                    step_opp = opp_acts_np[np.arange(num_envs), chosen_opp_idx]
                    obs, step_rew, step_done, step_win = env.step_selfplay(step_my, step_opp, next_seed=next_seed)
                total_env_steps += num_envs

                for e_i in range(num_envs):
                    if step_done[e_i] > 0:
                        if step_win[e_i] > 0:
                            z_out = 1.0
                        elif step_win[e_i] < 0:
                            z_out = -1.0
                        else:
                            z_out = float(np.clip(step_rew[e_i], -0.45, 0.45))
                        flush_episode(e_i, z_out)

            # Se o buffer ainda estiver abaixo de batch_size (ex.: smoke test curto), descarrega trajetórias parciais com eq_val
            if buf.size < batch_size:
                for e_i in range(num_envs):
                    if ep_trajs[e_i]:
                        flush_episode(e_i, ep_trajs[e_i][-1][6])
            if buf.size < batch_size:
                continue

            # 2. Atualização da Rede (Policy Improvement + HL-Gauss Value + Bilinear Q Critic)
            model.train()
            prog = min(1.0, (time.time() - t0) / max(60.0, minutes * 60.0))
            cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            l_pi_acc = 0.0
            l_v_acc = 0.0
            l_q_acc = 0.0
            for _ in range(train_steps_per_iter):
                b_obs, b_my, b_opp, b_pi, b_v, b_q = buf.sample(batch_size, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    h, pooled, val_logits, _ = model.encode(b_obs)
                    logp_k, ent_k = model.log_prob_actions(b_obs, b_my, h=h)
                    loss_pi = -(b_pi * logp_k).sum(dim=-1).mean() - ent_coef * ent_k.mean()
                    loss_v = model.hl_gauss(val_logits, b_v)
                    q_pred = model.predict_q_matrix(pooled, b_my, b_opp)
                    loss_q = F.smooth_l1_loss(q_pred, b_q)
                    loss = loss_pi + 1.5 * loss_v + 1.0 * loss_q

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                l_pi_acc += float(loss_pi.item())
                l_v_acc += float(loss_v.item())
                l_q_acc += float(loss_q.item())

            l_pi_acc /= train_steps_per_iter
            l_v_acc /= train_steps_per_iter
            l_q_acc /= train_steps_per_iter
            elapsed = time.time() - t0
            mean_eq_v = float(np.mean(iter_eq_vals)) if iter_eq_vals else 0.0

            if eval_every > 0 and (it % eval_every == 0 or it == start_iter + 1):
                last_wr_dif = eval_vs_bot(model, device, use_amp, amp_dtype, opp_mode=2, num_games=32, threads=min(4, threads), seed=seed + it * 13)
                last_wr_meta = eval_vs_bot(model, device, use_amp, amp_dtype, opp_mode=3, num_games=32, threads=min(4, threads), seed=seed + it * 17)

            csv_w.writerow([
                it, f"{elapsed:.1f}", total_env_steps, total_search_evals,
                f"{l_pi_acc:.4f}", f"{l_v_acc:.4f}", f"{l_q_acc:.4f}", f"{mean_eq_v:.4f}",
                f"{last_wr_dif:.3f}", f"{last_wr_meta:.3f}", f"{cur_lr:.6f}",
            ])
            csv_f.flush()

            if it % 5 == 0 or it == start_iter + 1:
                wr_str = f" wr(dif={last_wr_dif*100:.0f}%,meta={last_wr_meta*100:.0f}%)" if last_wr_dif >= 0 else ""
                uniq_str = f" uniq={np.mean(iter_uniq_k):.2f}/{k_samples}" if iter_uniq_k else ""
                print(
                    f"[v6 it={it:4d} | {elapsed/60:5.1f}m] steps={total_env_steps:,} search={total_search_evals:,} "
                    f"L_pi={l_pi_acc:.3f} L_hlv={l_v_acc:.3f} L_q={l_q_acc:.4f} eqV={mean_eq_v:+.3f}{uniq_str}{wr_str}"
                )

            if (time.time() - last_save) >= save_every_min * 60.0:
                save_checkpoint(it)
                last_save = time.time()
                print(f"[CHECKPOINT] Salvo atomicamente em {out_ckpt} (iter={it}, league={len(league_pool)})")

        save_checkpoint(it if "it" in locals() else start_iter)
        print(f"[DONE] Checkpoint final salvo em {out_ckpt}")
    finally:
        csv_f.close()
        env.close()


def main():
    p = argparse.ArgumentParser(description="AlphaZero v6 GPU Trainer (Sampled Nash Search + HL-Gauss + Bilinear Q + League)")
    p.add_argument("--preset", choices=["small", "medium", "large"], default="small")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--max-iters", type=int, default=100000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--m-samples", type=int, default=4)
    p.add_argument("--h2-top", type=int, default=0)
    p.add_argument("--h2-weight", type=float, default=0.45)
    p.add_argument("--steps-per-iter", type=int, default=16)
    p.add_argument("--train-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--mc-weight", type=float, default=0.55)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--out", type=str, default="models/alphazero_v6.pt")
    p.add_argument("--metrics", type=str, default="gpu_pack/v6_metrics.csv")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every-min", type=float, default=15.0)
    p.add_argument("--cuda-env", action="store_true", help="Use 100%% GPU-resident CUDA physics simulator")
    args = p.parse_args()

    train_alphazero_v6(
        preset=args.preset,
        minutes=args.minutes,
        max_iters=args.max_iters,
        num_envs=args.num_envs,
        threads=args.threads,
        k_samples=args.k_samples,
        m_samples=args.m_samples,
        h2_top=args.h2_top,
        h2_weight=args.h2_weight,
        steps_per_iter=args.steps_per_iter,
        train_steps_per_iter=args.train_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        mc_weight=args.mc_weight,
        eval_every=args.eval_every,
        out_ckpt=args.out,
        metrics_csv=args.metrics,
        resume=args.resume,
        save_every_min=args.save_every_min,
        cuda_env=args.cuda_env,
    )


if __name__ == "__main__":
    main()
