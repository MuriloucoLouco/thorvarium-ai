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
    """Discretiza vetor de movimento (mdx, mdy) em 32 bins polares (16 ângulos x 2 raios)."""
    r = math.hypot(mdx, mdy)
    ring = 0 if r < 0.62 else 1
    ang = math.atan2(mdy, mdx)  # [-pi, pi]
    if ang < 0:
        ang += 2.0 * math.pi
    sector = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
    return ring * 16 + sector


class MultimodalPolicyMLP(nn.Module):
    """
    Policy Network v2 Multimodal (56 -> 160 -> 96 -> 37):
      - [0..31]: 32 logits polares de movimento (evita mode-averaging em equilíbrios de Nash!)
      - [32..33]: 2 offsets contínuos de mira (adx, ady)
      - [34..36]: 3 logits de arma (NONE, arma1, arma2)
    """

    def __init__(self, in_dim: int = 56, h1: int = 160, h2: int = 96):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, 37)
        self.drop = nn.Dropout(0.10)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = self.drop(x)
        x = torch.tanh(self.fc2(x))
        return self.head(x)


def load_jsonl(path: str):
    xs, m_bins, aims, ws = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            c = row["c"]
            xs.append(row["x"])
            m_bins.append(encode_polar_bin(c[0], c[1]))
            aims.append([c[2], c[3]])
            ws.append(row["w"])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(m_bins, dtype=np.int64),
        np.asarray(aims, dtype=np.float32),
        np.asarray(ws, dtype=np.int64),
    )


def export_model_json(model: MultimodalPolicyMLP, out_path: str, meta: dict):
    layers = []
    for layer in [model.fc1, model.fc2, model.head]:
        w = np.round(layer.weight.detach().cpu().numpy(), 4).tolist()
        b = np.round(layer.bias.detach().cpu().numpy(), 4).tolist()
        layers.append({"w": w, "b": b})
    payload = {
        "version": 2,
        "algorithm": "pytorch-policy-v2-multimodal-polar32",
        "arch": [model.fc1.in_features, model.fc1.out_features, model.fc2.out_features, 37],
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
    parser.add_argument("--out", default="models/policy_v2.json")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    X, MB, AIM, W = load_jsonl(args.data)
    n = len(X)
    perm = np.random.permutation(n)
    X, MB, AIM, W = X[perm], MB[perm], AIM[perm], W[perm]

    val_n = max(200, int(n * 0.1))
    X_val = torch.from_numpy(X[:val_n])
    MB_val = torch.from_numpy(MB[:val_n])
    AIM_val = torch.from_numpy(AIM[:val_n])
    W_val = torch.from_numpy(W[:val_n])

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X[val_n:]),
            torch.from_numpy(MB[val_n:]),
            torch.from_numpy(AIM[val_n:]),
            torch.from_numpy(W[val_n:]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = MultimodalPolicyMLP(in_dim=X.shape[1], h1=160, h2=96)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-4)
    loss_ce = nn.CrossEntropyLoss()
    loss_aim = nn.SmoothL1Loss()

    best_val_loss = float("inf")
    best_state = None
    best_metrics = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        batches = 0
        for bx, bmb, baim, bw in loader:
            opt.zero_grad()
            out = model(bx)
            l_move = loss_ce(out[:, :32], bmb)
            l_aim = loss_aim(torch.tanh(out[:, 32:34]), baim)
            l_w = loss_ce(out[:, 34:37], bw)
            loss = l_move + 4.0 * l_aim + 0.6 * l_w
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())
            batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(X_val)
            vl_move = float(loss_ce(vo[:, :32], MB_val).item())
            vl_aim = float(loss_aim(torch.tanh(vo[:, 32:34]), AIM_val).item())
            vl_w = float(loss_ce(vo[:, 34:37], W_val).item())
            v_tot = vl_move + 4.0 * vl_aim + 0.6 * vl_w
            top1_m = float((vo[:, :32].argmax(dim=1) == MB_val).float().mean().item())
            top3_m = float((vo[:, :32].topk(3, dim=1).indices == MB_val.unsqueeze(1)).any(dim=1).float().mean().item())
            w_acc = float((vo[:, 34:37].argmax(dim=1) == W_val).float().mean().item())
            aim_mae = float((torch.tanh(vo[:, 32:34]) - AIM_val).abs().mean().item())

        if v_tot < best_val_loss:
            best_val_loss = v_tot
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_loss": round(v_tot, 4),
                "move_top1": round(top1_m, 4),
                "move_top3": round(top3_m, 4),
                "aim_mae": round(aim_mae, 4),
                "weapon_acc": round(w_acc, 4),
                "samples": int(n),
            }

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(
                f"[Policy-v2 PyTorch ep {ep}/{args.epochs}] tr_loss={tr_loss/max(1,batches):.4f} "
                f"val_loss={v_tot:.4f} move_top1={top1_m*100:.1f}% move_top3={top3_m*100:.1f}% "
                f"aim_mae={aim_mae:.3f} w_acc={w_acc*100:.1f}%"
            )

    model.load_state_dict(best_state)
    best_metrics["elapsed_sec"] = round(time.time() - t0, 2)
    export_model_json(model, args.out, best_metrics)
    print(f"Exportado {args.out} ({best_metrics})")


if __name__ == "__main__":
    main()
