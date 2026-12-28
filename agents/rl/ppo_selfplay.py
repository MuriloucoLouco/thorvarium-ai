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
    Arquitetura GPU-ready de Deep RL para Thorvarium:
      - Entrada: 6 tokens de entidade [B, 6, 14] (3 naves próprias + 3 inimigas)
      - Encoder: 2 camadas de Multi-Head Self-Attention (coordenação conjunta das 3 naves!)
      - Actor Head (por nave própria 0..2): 32 bins polares + 3 alvos + 3 armas
      - Critic Head: valor de estado V(s) sobre o pooling das entidades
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
        # obs: [B, 6, 14]
        h = self.encoder(self.in_proj(obs))
        own_h = h[:, :3, :]  # 3 naves próprias
        move_logits = self.move_head(own_h)  # [B, 3, 32]
        tgt_logits = self.tgt_head(own_h)    # [B, 3, 3]
        wep_logits = self.wep_head(own_h)    # [B, 3, 3]
        val = self.value_head(h.mean(dim=1)).squeeze(-1)  # [B]
        return move_logits, tgt_logits, wep_logits, val

    def act(self, obs):
        ml, tl, wl, v = self.forward(obs)
        dm, dt, dw = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl)
        am, at, aw = dm.sample(), dt.sample(), dw.sample()
        logp = dm.log_prob(am).sum(dim=-1) + dt.log_prob(at).sum(dim=-1) + dw.log_prob(aw).sum(dim=-1)
        actions = torch.stack([am, at, aw], dim=-1)  # [B, 3, 3]
        return actions, logp, v

    def evaluate(self, obs, actions):
        ml, tl, wl, v = self.forward(obs)
        dm, dt, dw = Categorical(logits=ml), Categorical(logits=tl), Categorical(logits=wl)
        am, at, aw = actions[:, :, 0], actions[:, :, 1], actions[:, :, 2]
        logp = dm.log_prob(am).sum(dim=-1) + dt.log_prob(at).sum(dim=-1) + dw.log_prob(aw).sum(dim=-1)
        ent = dm.entropy().sum(dim=-1) + dt.entropy().sum(dim=-1) + dw.entropy().sum(dim=-1)
        return logp, ent, v


class SimEnv:
    def __init__(self, script_path: str):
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
        line = self.proc.stdout.readline()
        return json.loads(line)

    def reset(self, seed: int, opponent: str = "legacy-facil", team: int = 1):
        return self._call({"cmd": "reset", "seed": seed, "opponent": opponent, "team": team})

    def step(self, actions):
        return self._call({"cmd": "step", "actions": actions})

    def close(self):
        self.proc.terminate()
        self.proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--steps-per-update", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--opponent", default="legacy-facil")
    parser.add_argument("--out", default="models/ppo_entity_v1.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    print(f"Iniciando PPO Entity Self-Attention em device={device} (updates={args.updates}, steps={args.steps_per_update})")

    model = ThorvariumEntityPPO().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    env = SimEnv(os.path.join(os.path.dirname(__file__), "sim_bridge.js"))

    t0 = time.time()
    ep_seed = 1
    ep_wins, ep_cnt = 0, 0
    obs = env.reset(seed=ep_seed, opponent=args.opponent, team=1)["obs"]

    try:
        for upd in range(1, args.updates + 1):
            obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
            upd_wins, upd_eps = 0, 0

            for _ in range(args.steps_per_update):
                obs_t = torch.tensor([obs], dtype=torch.float32, device=device)
                with torch.no_grad():
                    act_t, logp_t, val_t = model.act(obs_t)
                res = env.step(act_t[0].cpu().tolist())

                obs_buf.append(obs)
                act_buf.append(act_t[0].cpu().numpy())
                logp_buf.append(float(logp_t.item()))
                rew_buf.append(float(res["reward"]))
                done_buf.append(1.0 if res["done"] else 0.0)
                val_buf.append(float(val_t.item()))

                if res["done"]:
                    upd_eps += 1
                    ep_cnt += 1
                    if res.get("win", 0) > 0:
                        upd_wins += 1
                        ep_wins += 1
                    ep_seed += 1
                    obs = env.reset(seed=ep_seed, opponent=args.opponent, team=1 if ep_seed % 2 else 2)["obs"]
                else:
                    obs = res["obs"]

            # GAE(lambda=0.95, gamma=0.99)
            T = len(rew_buf)
            adv = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(T)):
                next_val = 0.0 if done_buf[t] > 0.5 else (val_buf[t + 1] if t + 1 < T else 0.0)
                delta = rew_buf[t] + 0.99 * next_val - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * (1.0 - done_buf[t]) * last_gae
                adv[t] = last_gae
            ret = adv + np.asarray(val_buf, dtype=np.float32)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            b_obs = torch.tensor(np.asarray(obs_buf), dtype=torch.float32, device=device)
            b_act = torch.tensor(np.asarray(act_buf), dtype=torch.int64, device=device)
            b_old_lp = torch.tensor(np.asarray(logp_buf), dtype=torch.float32, device=device)
            b_adv = torch.tensor(adv, dtype=torch.float32, device=device)
            b_ret = torch.tensor(ret, dtype=torch.float32, device=device)

            for _ in range(4):
                lp, ent, v = model.evaluate(b_obs, b_act)
                ratio = torch.exp(lp - b_old_lp)
                s1 = ratio * b_adv
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv
                loss = -torch.min(s1, s2).mean() + 0.5 * ((v - b_ret) ** 2).mean() - 0.015 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

            if upd == 1 or upd % 3 == 0 or upd == args.updates:
                wr = (upd_wins / max(1, upd_eps)) * 100.0
                print(
                    f"[PPO upd {upd}/{args.updates}] eps={upd_eps} winrate={wr:.1f}% "
                    f"avg_rew={np.mean(rew_buf):.3f} elapsed={time.time()-t0:.1f}s"
                )
    finally:
        env.close()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "params": sum(p.numel() for p in model.parameters())}, args.out)
    print(f"Checkpoint PPO salvo em {args.out} ({sum(p.numel() for p in model.parameters())} params, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
