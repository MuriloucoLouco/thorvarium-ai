"""
Exportador de checkpoint `alphazero_v6.pt` (ThorvariumV6Net) para formato compacto (.bin FP32 + .json manifest),
pronto para ser carregado por runtime C++/ONNX ou destilado para CPU assim que o treino na GPU terminar.

Uso:
  PYTHONPATH=. .venv/bin/python gpu_pack/export_v6.py models/alphazero_v6.pt
"""

import json
import os
import sys
import numpy as np
import torch


def export_v6_checkpoint(
    in_pt: str = "models/alphazero_v6.pt",
    out_bin: str | None = None,
    out_json: str | None = None,
):
    if out_bin is None:
        out_bin = os.path.splitext(in_pt)[0] + ".bin"
    if out_json is None:
        out_json = os.path.splitext(in_pt)[0] + ".json"

    ck = torch.load(in_pt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    tensors = {}
    chunks = []
    offset = 0
    for k, v in sd.items():
        if k.startswith("aux_") or k.startswith("hl_gauss."):
            continue
        arr = v.detach().cpu().float().contiguous().numpy().reshape(-1)
        tensors[k] = {"offset": offset, "shape": list(v.shape), "len": int(arr.size)}
        chunks.append(arr)
        offset += int(arr.size)

    flat = np.concatenate(chunks).astype("<f4")
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    flat.tofile(out_bin)
    meta = {
        "version": 6,
        "preset": ck.get("preset", "small"),
        "d_model": int(ck.get("d_model", 224)),
        "n_heads": int(ck.get("n_heads", 7)),
        "n_layers": int(ck.get("n_layers", 6)),
        "value_bins": int(ck.get("value_bins", 51)),
        "q_dim": int(ck.get("q_dim", 96)),
        "iter": int(ck.get("iter", 0)),
        "total_env_steps": int(ck.get("total_env_steps", 0)),
        "total_search_evals": int(ck.get("total_search_evals", 0)),
        "params": int(offset),
        "bin_file": os.path.basename(out_bin),
        "tensors": tensors,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[export_v6] Exportado v6 ({meta['preset']}, {offset:,} floats, "
        f"{flat.nbytes / 1024 / 1024:.2f} MB) -> {out_bin} + {out_json}"
    )


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "models/alphazero_v6.pt"
    out_b = sys.argv[2] if len(sys.argv) > 2 else None
    out_j = sys.argv[3] if len(sys.argv) > 3 else None
    export_v6_checkpoint(in_path, out_b, out_j)
