import json
import os
import sys
import numpy as np
import torch


def export_checkpoint(
    in_pt: str = "models/alphastar_v1.pt",
    out_bin: str = "models/alphastar_v1.bin",
    out_json: str = "models/alphastar_v1.json",
):
    ck = torch.load(in_pt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    tensors = {}
    chunks = []
    offset = 0
    for k, v in sd.items():
        # Cabeças auxiliares estilo KataGo (aux_*) servem apenas no treino; 0 FLOPs em runtime!
        if k.startswith("aux_"):
            continue
        arr = v.detach().cpu().float().contiguous().numpy().reshape(-1)
        tensors[k] = {"offset": offset, "shape": list(v.shape), "len": int(arr.size)}
        chunks.append(arr)
        offset += int(arr.size)

    flat = np.concatenate(chunks).astype("<f4")
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    flat.tofile(out_bin)
    in_w = sd.get("in_proj.0.weight")
    has_coord = "coord_proj.weight" in sd
    if has_coord:
        inferred_ver = 4
    elif in_w is not None and int(in_w.shape[1]) >= 20:
        inferred_ver = 3
    else:
        inferred_ver = 2
    meta = {
        "version": int(ck.get("version", inferred_ver)),
        "use_coord": bool(has_coord),
        "update": int(ck.get("update", 0)),
        "total_steps": int(ck.get("total_steps", 0)),
        "stage": int(ck.get("stage", 0)),
        "league_gen": int(ck.get("league_gen", 0)),
        "params": int(offset),
        "bin_file": os.path.basename(out_bin),
        "tensors": tensors,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Exportado v{meta['version']} ({offset:,} floats, {flat.nbytes / 1024 / 1024:.2f} MB) -> {out_bin} + {out_json}")


if __name__ == "__main__":
    in_p = sys.argv[1] if len(sys.argv) > 1 else "models/alphastar_v1.pt"
    out_b = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(in_p)[0] + ".bin"
    out_j = sys.argv[3] if len(sys.argv) > 3 else os.path.splitext(in_p)[0] + ".json"
    export_checkpoint(in_p, out_b, out_j)
