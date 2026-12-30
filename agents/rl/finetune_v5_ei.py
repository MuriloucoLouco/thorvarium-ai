import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from gpu_pack.model import ThorvariumAlphaStarNet


def load_model_from_bin(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    bin_path = os.path.join(os.path.dirname(json_path), meta["bin_file"])
    flat = np.fromfile(bin_path, dtype="<f4")

    model = ThorvariumAlphaStarNet(
        feat_dim=20,
        d_model=160,
        n_heads=4,
        n_layers=4,
        move_bins=64,
        use_coord=bool(meta.get("use_coord", True)),
    )
    sd = model.state_dict()
    loaded = []
    for k, info in meta["tensors"].items():
        if k not in sd:
            continue
        off = int(info["offset"])
        length = int(info["len"])
        shape = tuple(info["shape"])
        arr = flat[off : off + length].reshape(shape).copy()
        sd[k] = torch.from_numpy(arr)
        loaded.append(k)

    missing_non_aux = [k for k in sd.keys() if not k.startswith("aux_") and k not in loaded]
    assert not missing_non_aux, f"Missing non-aux keys in bin load: {missing_non_aux}"
    model.load_state_dict(sd, strict=True)
    print(f"[LOAD] {json_path} -> {len(loaded)} tensors ({flat.size:,} floats)")
    return model, meta


def export_model_to_bin(model: ThorvariumAlphaStarNet, out_bin: str, out_json: str, meta_base: dict):
    sd = model.state_dict()
    tensors = {}
    chunks = []
    offset = 0
    for k, v in sd.items():
        if k.startswith("aux_"):
            continue
        arr = v.detach().cpu().float().contiguous().numpy().reshape(-1)
        tensors[k] = {"offset": offset, "shape": list(v.shape), "len": int(arr.size)}
        chunks.append(arr)
        offset += int(arr.size)

    flat = np.concatenate(chunks).astype("<f4")
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    flat.tofile(out_bin)
    meta = {
        "version": int(meta_base.get("version", 4)),
        "use_coord": True,
        "update": int(meta_base.get("update", 0)),
        "total_steps": int(meta_base.get("total_steps", 0)),
        "stage": int(meta_base.get("stage", 0)),
        "league_gen": int(meta_base.get("league_gen", 0)),
        "params": int(offset),
        "bin_file": os.path.basename(out_bin),
        "tensors": tensors,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[EXPORT] {offset:,} floats ({flat.nbytes / 1024 / 1024:.2f} MB) -> {out_bin} + {out_json}")


def main():
    p = argparse.ArgumentParser(description="CPU KL-regularized Expert Iteration fine-tune of AlphaStar v5")
    p.add_argument("--in-json", default="models/alphastar_v5.json")
    p.add_argument("--out-bin", default="models/alphastar_v5_ei.bin")
    p.add_argument("--out-json", default="models/alphastar_v5_ei.json")
    p.add_argument("--data", nargs="+", default=["gpu_pack/expert_search_buffer.npz"])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--kl-weight", type=float, default=0.08)
    p.add_argument("--val-weight", type=float, default=1.5)
    p.add_argument("--value-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, meta = load_model_from_bin(args.in_json)
    ref_model, _ = load_model_from_bin(args.in_json)
    ref_model.eval()
    for pr in ref_model.parameters():
        pr.requires_grad_(False)

    if args.value_only:
        for name, pr in model.named_parameters():
            pr.requires_grad_("value_head" in name)
        print("[MODE] Fine-tuning value_head ONLY")

    obs_list, act_list, val_list = [], [], []
    for path in args.data:
        d = np.load(path)
        obs_list.append(d["obs"].astype(np.float32))
        act_list.append(d["act"].astype(np.int64))
        val_list.append(d["val"].astype(np.float32))
    obs_all = torch.from_numpy(np.concatenate(obs_list, axis=0))
    act_all = torch.from_numpy(np.concatenate(act_list, axis=0))
    val_all = torch.from_numpy(np.concatenate(val_list, axis=0)).clamp(-1.0, 1.0)
    N = obs_all.shape[0]
    print(f"[DATA] Loaded {N:,} search transitions from {args.data}")

    perm = torch.randperm(N)
    split = int(0.9 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    trainable = [pr for pr in model.parameters() if pr.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    def eval_val():
        model.eval()
        pi_s, v_s, tot = 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va_idx), args.batch_size):
                idx = va_idx[i : i + args.batch_size]
                bo, ba, bv = obs_all[idx], act_all[idx], val_all[idx]
                logp, _, vp = model.evaluate(bo, ba)
                pi_s += float((-logp.mean()).item()) * len(idx)
                v_s += float(F.smooth_l1_loss(vp, bv).item()) * len(idx)
                tot += len(idx)
        return pi_s / max(1, tot), v_s / max(1, tot)

    t0 = time.time()
    v_pi0, v_v0 = eval_val()
    best_score = v_pi0 + args.val_weight * v_v0
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    print(f"  ep 0/{args.epochs} (base v5) | val_pi={v_pi0:.4f} | val_v={v_v0:.4f} | score={best_score:.4f}")

    for ep in range(1, args.epochs + 1):
        cos = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, args.epochs - 1)))
        cur_lr = args.lr * (0.1 + 0.9 * cos)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        model.train()
        order = tr_idx[torch.randperm(len(tr_idx))]
        for i in range(0, len(order), args.batch_size):
            idx = order[i : i + args.batch_size]
            bo, ba, bv = obs_all[idx], act_all[idx], val_all[idx]
            with torch.no_grad():
                logp_ref, _, v_ref = ref_model.evaluate(bo, ba)

            logp, _, vp = model.evaluate(bo, ba)
            loss_v = F.smooth_l1_loss(vp, bv)
            if args.value_only:
                loss = loss_v + 0.15 * F.mse_loss(vp, v_ref)
            else:
                loss_pi = -logp.mean()
                loss_kl = args.kl_weight * (logp - logp_ref).pow(2).mean()
                loss = loss_pi + args.val_weight * loss_v + loss_kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        v_pi, v_v = eval_val()
        sc = v_pi + args.val_weight * v_v
        mark = ""
        if sc < best_score - 1e-5:
            best_score = sc
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        print(f"  ep {ep}/{args.epochs} | lr={cur_lr:.2e} | val_pi={v_pi:.4f} | val_v={v_v:.4f} | score={sc:.4f}{mark}")

    model.load_state_dict(best_sd)
    export_model_to_bin(model, args.out_bin, args.out_json, meta)
    print(f"[DONE] Finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
