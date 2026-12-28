import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def encode_polar_bin(mdx: float, mdy: float) -> int:
    r = math.hypot(mdx, mdy)
    ring = 0 if r < 0.62 else 1
    ang = math.atan2(mdy, mdx)
    if ang < 0:
        ang += 2.0 * math.pi
    sector = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
    return ring * 16 + sector


class TargetRelativePolicyMLP(nn.Module):
    """
    Policy Network v3 Target-Relative (56 -> 160 -> 96 -> 40):
      - [0..31]: 32 logits polares de movimento (multimodal)
      - [32..34]: 3 logits de seleção de alvo inimigo (ordenados por distância)
      - [35..36]: 2 offsets finos de mira relativos ao alvo escolhido (escala ±80 px)
      - [37..39]: 3 logits de arma (NONE, arma1, arma2)
    """

    def __init__(self, in_dim: int = 56, h1: int = 160, h2: int = 96):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, 40)
        self.drop = nn.Dropout(0.10)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = self.drop(x)
        x = torch.tanh(self.fc2(x))
        return self.head(x)


def load_jsonl_target_relative(path: str):
    xs, m_bins, t_idx, rel_aims, ws = [], [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            x = row["x"]
            c = row["c"]  # [mdx, mdy, adx, ady]
            adx, ady = c[2], c[3]

            # Inimigos em x[26..49]: cada inimigo tem 8 floats [alive, hp, dx_rel, dy_rel, vx, vy, dis, cloak]
            best_i = 0
            best_d = 1e9
            best_ex, best_ey = 0.0, 0.0
            for i in range(3):
                off = 26 + i * 8
                if x[off] < 0.5:
                    continue
                ex, ey = x[off + 2], x[off + 3]
                d = math.hypot((adx - ex) * 620.0, (ady - ey) * 470.0)
                if d < best_d:
                    best_d = d
                    best_i = i
                    best_ex, best_ey = ex, ey

            # Offset fino em pixels relativos ao inimigo escolhido, normalizado por ±80 px
            rx = max(-1.0, min(1.0, ((adx - best_ex) * 620.0) / 80.0))
            ry = max(-1.0, min(1.0, ((ady - best_ey) * 470.0) / 80.0))

            xs.append(x)
            m_bins.append(encode_polar_bin(c[0], c[1]))
            t_idx.append(best_i)
            rel_aims.append([rx, ry])
            ws.append(row["w"])

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(m_bins, dtype=np.int64),
        np.asarray(t_idx, dtype=np.int64),
        np.asarray(rel_aims, dtype=np.float32),
        np.asarray(ws, dtype=np.int64),
    )


def export_model_json(model: TargetRelativePolicyMLP, out_path: str, meta: dict):
    layers = []
    for layer in [model.fc1, model.fc2, model.head]:
        w = np.round(layer.weight.detach().cpu().numpy(), 4).tolist()
        b = np.round(layer.bias.detach().cpu().numpy(), 4).tolist()
        layers.append({"w": w, "b": b})
    payload = {
        "version": 3,
        "algorithm": "pytorch-policy-v3-target-relative-polar32",
        "arch": [model.fc1.in_features, model.fc1.out_features, model.fc2.out_features, 40],
        "param_count": sum(p.numel() for p in model.parameters()),
        "meta": meta,
        "layers": layers,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="results/policy_dataset.jsonl")
    parser.add_argument("--out", default="models/policy_v3.json")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    X, MB, TI, RA, W = load_jsonl_target_relative(args.data)
    n = len(X)
    perm = np.random.permutation(n)
    X, MB, TI, RA, W = X[perm], MB[perm], TI[perm], RA[perm], W[perm]

    val_n = max(200, int(n * 0.1))
    X_val = torch.from_numpy(X[:val_n])
    MB_val = torch.from_numpy(MB[:val_n])
    TI_val = torch.from_numpy(TI[:val_n])
    RA_val = torch.from_numpy(RA[:val_n])
    W_val = torch.from_numpy(W[:val_n])

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X[val_n:]),
            torch.from_numpy(MB[val_n:]),
            torch.from_numpy(TI[val_n:]),
            torch.from_numpy(RA[val_n:]),
            torch.from_numpy(W[val_n:]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = TargetRelativePolicyMLP(in_dim=X.shape[1], h1=160, h2=96)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-4)
    loss_ce = nn.CrossEntropyLoss()
    loss_l1 = nn.SmoothL1Loss()

    best_val_loss = float("inf")
    best_state = None
    best_metrics = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        batches = 0
        for bx, bmb, bti, bra, bw in loader:
            opt.zero_grad()
            out = model(bx)
            l_move = loss_ce(out[:, :32], bmb)
            l_tgt = loss_ce(out[:, 32:35], bti)
            l_aim = loss_l1(torch.tanh(out[:, 35:37]), bra)
            l_w = loss_ce(out[:, 37:40], bw)
            loss = l_move + 1.0 * l_tgt + 2.0 * l_aim + 0.6 * l_w
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())
            batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(X_val)
            vl_m = float(loss_ce(vo[:, :32], MB_val).item())
            vl_t = float(loss_ce(vo[:, 32:35], TI_val).item())
            vl_a = float(loss_l1(torch.tanh(vo[:, 35:37]), RA_val).item())
            vl_w = float(loss_ce(vo[:, 37:40], W_val).item())
            v_tot = vl_m + vl_t + 2.0 * vl_a + 0.6 * vl_w
            t_acc = float((vo[:, 32:35].argmax(dim=1) == TI_val).float().mean().item())
            w_acc = float((vo[:, 37:40].argmax(dim=1) == W_val).float().mean().item())
            aim_px_mae = float((torch.tanh(vo[:, 35:37]) - RA_val).abs().mean().item() * 80.0)
            top3_m = float((vo[:, :32].topk(3, dim=1).indices == MB_val.unsqueeze(1)).any(dim=1).float().mean().item())

        if v_tot < best_val_loss:
            best_val_loss = v_tot
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_loss": round(v_tot, 4),
                "move_top3": round(top3_m, 4),
                "target_acc": round(t_acc, 4),
                "aim_px_mae": round(aim_px_mae, 1),
                "weapon_acc": round(w_acc, 4),
                "samples": int(n),
            }

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(
                f"[Policy-v3 PyTorch ep {ep}/{args.epochs}] val_loss={v_tot:.4f} "
                f"move_top3={top3_m*100:.1f}% tgt_acc={t_acc*100:.1f}% aim_err={aim_px_mae:.1f}px w_acc={w_acc*100:.1f}%"
            )

    model.load_state_dict(best_state)
    best_metrics["elapsed_sec"] = round(time.time() - t0, 2)
    export_model_json(model, args.out, best_metrics)
    print(f"Exportado {args.out} ({best_metrics})")


if __name__ == "__main__":
    main()
