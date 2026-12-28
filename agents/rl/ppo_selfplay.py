import argparse
import json
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ThorvariumEntityPPO(nn.Module):
    """
    Arquitetura GPU-ready de Deep RL para Thorvarium (Entity Self-Attention):
      - Entrada: 6 tokens de entidade [B, 6, 14] (3 naves próprias + 3 inimigas)
      - Encoder: 2 camadas Multi-Head Self-Attention (coordenação conjunta das 3 naves)
      - Actor Head (por nave própria 0..2): 32 bins polares + 3 alvos + 3 armas
      - Critic Head: valor de estado V(s)
    """

    def __init__(self, feat_dim: int = 14, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.move_head = nn.Linear(d_model, 32)
        self.tgt_head = nn.Linear(d_model, 3)
        self.wep_head = nn.Linear(d_model, 3)
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, obs):
        h = self.encoder(self.in_proj(obs))
        own_h = h[:, :3, :]
        return (
            self.move_head(own_h),
            self.tgt_head(own_h),
            self.wep_head(own_h),
            self.value_head(h.mean(dim=1)).squeeze(-1),
        )

    def act(self, obs):
        ml, tl, wl, v = self.forward(obs)
        dm, dt, dw = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl)
        am, at, aw = dm.sample(), dt.sample(), dw.sample()
        logp = dm.log_prob(am).sum(dim=-1) + dt.log_prob(at).sum(dim=-1) + dw.log_prob(aw).sum(dim=-1)
        return torch.stack([am, at, aw], dim=-1), logp, v

    def evaluate(self, obs, actions):
        ml, tl, wl, v = self.forward(obs)
        dm, dt, dw = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl)
        am, at, aw = actions[:, :, 0], actions[:, :, 1], actions[:, :, 2]
        logp = dm.log_prob(am).sum(dim=-1) + dt.log_prob(at).sum(dim=-1) + dw.log_prob(aw).sum(dim=-1)
        ent = dm.entropy().sum(dim=-1) + dt.entropy().sum(dim=-1) + dw.entropy().sum(dim=-1)
        return logp, ent, v


class VecSimEnv:
    def __init__(self, script_path: str, num_envs: int = 8):
        self.num_envs = num_envs
        self.proc = subprocess.Popen(
            ["node", script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _call(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def init_vec(self, base_seed: int, opponent: str):
        return self._call({"cmd": "init_vec", "num_envs": self.num_envs, "base_seed": base_seed, "opponent": opponent})

    def step_vec(self, actions_batch, opponent: str, next_seed: int):
        return self._call({"cmd": "step_vec", "actions_batch": actions_batch, "opponent": opponent, "next_seed": next_seed})

    def close(self):
        self.proc.terminate()
        self.proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--curriculum", action="store_true", default=True)
    parser.add_argument("--out", default="models/ppo_entity_v1.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    stages = ["legacy-facil", "legacy-medio", "legacy-dificil"]
    stage_idx = 0

    N = args.num_envs
    T = args.rollout_steps
    print(f"Iniciando PPO Vetorizado ({N} envs x {T} steps = {N*T}/update, {args.updates} updates) em device={device}")

    model = ThorvariumEntityPPO().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    env = VecSimEnv(os.path.join(os.path.dirname(__file__), "sim_bridge.js"), num_envs=N)

    t0 = time.time()
    seed_ctr = 100
    obs_batch = env.init_vec(seed_ctr, stages[stage_idx])["obs_batch"]
    seed_ctr += N
    total_steps = 0

    try:
        for upd in range(1, args.updates + 1):
            cur_opp = stages[stage_idx]
            obs_buf = np.zeros((T, N, 6, 14), dtype=np.float32)
            act_buf = np.zeros((T, N, 3, 3), dtype=np.int64)
            lp_buf = np.zeros((T, N), dtype=np.float32)
            rew_buf = np.zeros((T, N), dtype=np.float32)
            done_buf = np.zeros((T, N), dtype=np.float32)
            val_buf = np.zeros((T, N), dtype=np.float32)
            upd_wins, upd_eps = 0, 0

            for t in range(T):
                obs_np = np.asarray(obs_batch, dtype=np.float32)
                obs_t = torch.from_numpy(obs_np).to(device)
                with torch.no_grad():
                    act_t, lp_t, val_t = model.act(obs_t)
                res = env.step_vec(act_t.cpu().tolist(), cur_opp, seed_ctr)
                seed_ctr += N
                total_steps += N

                obs_buf[t] = obs_np
                act_buf[t] = act_t.cpu().numpy()
                lp_buf[t] = lp_t.cpu().numpy()
                rew_buf[t] = np.asarray(res["rewards"], dtype=np.float32)
                done_buf[t] = np.asarray(res["dones"], dtype=np.float32)
                val_buf[t] = val_t.cpu().numpy()

                for d, w in zip(res["dones"], res["wins"]):
                    if d:
                        upd_eps += 1
                        if w > 0:
                            upd_wins += 1
                obs_batch = res["obs_batch"]

            # GAE vetorizado
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                next_val = val_buf[t + 1] if t + 1 < T else np.zeros(N, dtype=np.float32)
                non_term = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * non_term - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * non_term * last_gae
                adv[t] = last_gae
            ret = adv + val_buf
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            B = T * N
            b_obs = torch.from_numpy(obs_buf.reshape(B, 6, 14)).to(device)
            b_act = torch.from_numpy(act_buf.reshape(B, 3, 3)).to(device)
            b_old_lp = torch.from_numpy(lp_buf.reshape(B)).to(device)
            b_adv = torch.from_numpy(adv.reshape(B)).to(device)
            b_ret = torch.from_numpy(ret.reshape(B)).to(device)

            mb_size = 256
            for _ in range(4):
                perm = torch.randperm(B, device=device)
                for start in range(0, B, mb_size):
                    idx = perm[start : start + mb_size]
                    lp, ent, v = model.evaluate(b_obs[idx], b_act[idx])
                    ratio = torch.exp(lp - b_old_lp[idx])
                    s1 = ratio * b_adv[idx]
                    s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                    loss = -torch.min(s1, s2).mean() + 0.5 * ((v - b_ret[idx]) ** 2).mean() - 0.015 * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

            wr = (upd_wins / max(1, upd_eps)) * 100.0
            if upd == 1 or upd % 10 == 0 or upd == args.updates:
                print(
                    f"[PPO upd {upd}/{args.updates} | {cur_opp}] steps={total_steps} eps={upd_eps} "
                    f"winrate={wr:.1f}% avg_rew={rew_buf.mean():.3f} elapsed={time.time()-t0:.1f}s"
                )

            # Avança no currículo automaticamente quando domina o estágio atual
            if args.curriculum and stage_idx < len(stages) - 1 and upd_eps >= 25 and wr >= 72.0:
                stage_idx += 1
                print(f">>> [CURRICULUM] Dominou {cur_opp} ({wr:.1f}%)! Avançando para {stages[stage_idx]}")
                obs_batch = env.init_vec(seed_ctr, stages[stage_idx])["obs_batch"]
                seed_ctr += N
    finally:
        env.close()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "params": sum(p.numel() for p in model.parameters()),
            "final_stage": stages[stage_idx],
            "total_steps": total_steps,
        },
        args.out,
    )
    print(f"Checkpoint PPO salvo em {args.out} (steps={total_steps}, stage={stages[stage_idx]}, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
