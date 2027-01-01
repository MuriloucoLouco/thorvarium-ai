"""
Destilação GPU ultrarrápida: comprime o professor AlphaZero v6 (`small`, 3.73M params, ~1.04 ms/eval em CPU)
em um aluno compacto (`fast`, ~1.05M params, ~0.20 ms/eval em CPU) preservando:
  - Política autoregressiva completa (KL divergence nas 4 cabeças: move, tgt, wep, aim)
  - Distribuição de valor HL-Gauss (KL divergence nos 51 bins)

Uso:
  PYTHONPATH=. .venv/bin/python gpu_pack/distill_v6_fast.py --teacher models/alphazero_v6.pt --out models/alphazero_v6_fast.pt
"""

import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_pack.export_v6 import export_v6_checkpoint
from gpu_pack.model_v6 import ThorvariumV6Net
from gpu_pack.native_env import NativeVecThorvariumEnv


def _teacher_targets(teacher: ThorvariumV6Net, obs: torch.Tensor):
    """Extrai logits autoregressivos (greedy) e logits HL-Gauss do professor."""
    h, _, val_logits, _ = teacher.encode(obs)
    safe_enemy = teacher._safe_enemy_mask(obs)
    own_alive = (obs[:, :3, 0] > 0.5).float()
    ctx = torch.zeros_like(h[:, 0, :])
    mls, tls, wls, als, acts = [], [], [], [], []
    for ship in range(3):
        hk = h[:, ship, :] + ctx
        ml, tl, wl, al = teacher._ship_logits(hk, safe_enemy)
        mls.append(ml)
        tls.append(tl)
        wls.append(wl)
        als.append(al)
        am, at, aw, aa = ml.argmax(-1), tl.argmax(-1), wl.argmax(-1), al.argmax(-1)
        acts.append(torch.stack([am, at, aw, aa], dim=-1))
        if ship < 2:
            ctx = ctx + teacher.coord_proj(teacher._embed_ship_action(am, at, aw, aa)) * own_alive[:, ship].unsqueeze(-1)
    return (
        val_logits.detach(),
        torch.stack(mls, dim=1).detach(),
        torch.stack(tls, dim=1).detach(),
        torch.stack(wls, dim=1).detach(),
        torch.stack(als, dim=1).detach(),
        torch.stack(acts, dim=1).detach(),
    )


def _student_forward_teacher_forcing(student: ThorvariumV6Net, obs: torch.Tensor, teacher_acts: torch.Tensor):
    h, _, val_logits, _ = student.encode(obs)
    safe_enemy = student._safe_enemy_mask(obs)
    own_alive = (obs[:, :3, 0] > 0.5).float()
    ctx = torch.zeros_like(h[:, 0, :])
    mls, tls, wls, als = [], [], [], []
    for ship in range(3):
        hk = h[:, ship, :] + ctx
        ml, tl, wl, al = student._ship_logits(hk, safe_enemy)
        mls.append(ml)
        tls.append(tl)
        wls.append(wl)
        als.append(al)
        if ship < 2:
            a = teacher_acts[:, ship]
            ctx = ctx + student.coord_proj(student._embed_ship_action(a[:, 0], a[:, 1], a[:, 2], a[:, 3])) * own_alive[:, ship].unsqueeze(-1)
    return (
        val_logits,
        torch.stack(mls, dim=1),
        torch.stack(tls, dim=1),
        torch.stack(wls, dim=1),
        torch.stack(als, dim=1),
    )


def distill_v6_to_fast(
    teacher_pt: str,
    out_pt: str = "models/alphazero_v6_fast.pt",
    student_preset: str = "fast",
    num_states: int = 160000,
    num_envs: int = 128,
    threads: int = 16,
    epochs: int = 14,
    batch_size: int = 512,
    lr: float = 6e-4,
    temp: float = 1.5,
    seed: int = 1337,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    ck = torch.load(teacher_pt, map_location=device, weights_only=False)
    teacher = ThorvariumV6Net(
        d_model=int(ck.get("d_model", 224)),
        n_heads=int(ck.get("n_heads", 7)),
        n_layers=int(ck.get("n_layers", 6)),
        value_bins=int(ck.get("value_bins", 51)),
        q_dim=int(ck.get("q_dim", 96)),
    ).to(device)
    teacher.load_state_dict(ck["state_dict"], strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = ThorvariumV6Net.from_preset(student_preset).to(device)
    n_t = sum(p.numel() for p in teacher.parameters())
    n_s = sum(p.numel() for p in student.parameters())
    print(f"[distill_v6] teacher={n_t/1e6:.2f}M -> student({student_preset})={n_s/1e6:.2f}M | states={num_states:,} | device={device}")

    # 1. Coleta rápida de estados diversos em self-play (temperatura variada para cobrir estados fora da trajetória greedy)
    t0 = time.time()
    env = NativeVecThorvariumEnv(num_envs=num_envs, threads=threads)
    obs_buf = np.empty((num_states, 12, 20), dtype=np.float32)
    collected = 0
    try:
        obs = env.reset(opp_mode=3, base_seed=seed)
        step_i = 0
        while collected < num_states:
            opp_obs = env.get_opp_obs()
            take = min(num_envs, num_states - collected)
            obs_buf[collected : collected + take] = obs[:take]
            collected += take
            if collected < num_states:
                take2 = min(num_envs, num_states - collected)
                obs_buf[collected : collected + take2] = opp_obs[:take2]
                collected += take2

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                t_play = 0.0 if (step_i % 3 == 0) else 0.85
                a_my, _, _, _ = teacher.sample_k_actions(torch.from_numpy(obs).to(device), k_samples=2, temp=t_play)
                a_op, _, _, _ = teacher.sample_k_actions(torch.from_numpy(opp_obs).to(device), k_samples=2, temp=0.95)
            idx_pick = 0 if t_play == 0.0 else 1
            obs, _, _, _ = env.step_selfplay(
                a_my[:, idx_pick].cpu().numpy().astype(np.int32),
                a_op[:, 1].cpu().numpy().astype(np.int32),
                next_seed=seed + step_i * 997,
            )
            step_i += 1
    finally:
        env.close()
    print(f"[distill_v6] Coletados {num_states:,} estados em {time.time() - t0:.1f}s")

    # 2. Destilação com KL nas cabeças de política + KL na distribuição HL-Gauss de valor
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def kl_logits(s_log, t_log, T=1.0, mask=None):
        p_t = F.softmax(t_log.float() / T, dim=-1)
        log_p_s = F.log_softmax(s_log.float() / T, dim=-1)
        log_p_t = F.log_softmax(t_log.float() / T, dim=-1)
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (T * T)
        if mask is not None:
            return (kl * mask).sum() / mask.sum().clamp(min=1.0)
        return kl.mean()

    t1 = time.time()
    for ep in range(1, epochs + 1):
        student.train()
        perm = np.random.permutation(num_states)
        tot_pi, tot_v, n_b = 0.0, 0.0, 0
        for i in range(0, num_states, batch_size):
            b_idx = perm[i : i + batch_size]
            if len(b_idx) < 8:
                continue
            b_obs = torch.from_numpy(obs_buf[b_idx]).to(device, non_blocking=True)
            own_alive = (b_obs[:, :3, 0] > 0.5).float()

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                t_v, t_m, t_t, t_w, t_a, t_acts = _teacher_targets(teacher, b_obs)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                s_v, s_m, s_t, s_w, s_a = _student_forward_teacher_forcing(student, b_obs, t_acts)
                l_pi = (
                    kl_logits(s_m, t_m, temp, own_alive)
                    + kl_logits(s_t, t_t, temp, own_alive)
                    + kl_logits(s_w, t_w, temp, own_alive)
                    + kl_logits(s_a, t_a, temp, own_alive)
                )
                l_v = kl_logits(s_v, t_v, 1.0)
                loss = l_pi + 2.0 * l_v

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            tot_pi += float(l_pi.item())
            tot_v += float(l_v.item())
            n_b += 1

        sched.step()
        print(f"[distill_v6 ep={ep:2d}/{epochs}] kl_pi={tot_pi/max(1,n_b):.4f} kl_hlv={tot_v/max(1,n_b):.4f} ({time.time()-t1:.1f}s)")

    os.makedirs(os.path.dirname(out_pt) or ".", exist_ok=True)
    torch.save(
        {
            "preset": student_preset,
            "d_model": student.d_model,
            "n_heads": student.n_heads,
            "n_layers": student.n_layers,
            "value_bins": student.value_bins,
            "q_dim": student.q_dim,
            "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "iter": int(ck.get("iter", 0)),
            "total_env_steps": int(ck.get("total_env_steps", 0)),
            "total_search_evals": int(ck.get("total_search_evals", 0)),
            "distilled_from": os.path.basename(teacher_pt),
        },
        out_pt,
    )
    out_bin = os.path.splitext(out_pt)[0] + ".bin"
    out_json = os.path.splitext(out_pt)[0] + ".json"
    export_v6_checkpoint(out_pt, out_bin, out_json)
    print(f"[distill_v6] Concluído -> {out_pt}, {out_bin}, {out_json}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", type=str, default="models/alphazero_v6.pt")
    p.add_argument("--out", type=str, default="models/alphazero_v6_fast.pt")
    p.add_argument("--preset", type=str, default="fast")
    p.add_argument("--states", type=int, default=160000)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    args = p.parse_args()
    distill_v6_to_fast(
        teacher_pt=args.teacher,
        out_pt=args.out,
        student_preset=args.preset,
        num_states=args.states,
        num_envs=args.num_envs,
        threads=args.threads,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
