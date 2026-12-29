import json
import os
import sys
import numpy as np


def pack_expert_buffer(gpu_dir: str = "gpu_pack", remove_raw: bool = True):
    meta_p = os.path.join(gpu_dir, "expert_meta.json")
    obs_p = os.path.join(gpu_dir, "expert_obs.f32")
    act_p = os.path.join(gpu_dir, "expert_act.i32")
    val_p = os.path.join(gpu_dir, "expert_val.f32")
    out_p = os.path.join(gpu_dir, "expert_search_buffer.npz")

    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    n = int(meta["samples"])

    obs = np.fromfile(obs_p, dtype="<f4").reshape(n, 12, 20)
    act = np.fromfile(act_p, dtype="<i4").reshape(n, 3, 4).astype(np.int16)
    val = np.fromfile(val_p, dtype="<f4").reshape(n)

    assert np.isfinite(obs).all(), "obs contém NaN/Inf!"
    assert np.isfinite(val).all(), "val contém NaN/Inf!"
    assert int(act[:, :, 0].max()) < 64 and int(act[:, :, 0].min()) >= 0, "move_bin fora de [0,63]"
    assert int(act[:, :, 1].max()) < 3 and int(act[:, :, 1].min()) >= 0, "tgt fora de [0,2]"
    assert int(act[:, :, 2].max()) < 2 and int(act[:, :, 2].min()) >= 0, "wep fora de [0,1]"
    assert int(act[:, :, 3].max()) < 9 and int(act[:, :, 3].min()) >= 0, "aim fora de [0,8]"

    np.savez_compressed(out_p, obs=obs.astype(np.float16), act=act, val=val)
    sz_mb = os.path.getsize(out_p) / (1024 * 1024)
    print(
        f"[Pack Expert NPZ] Salvo {out_p} ({n:,} transições, {sz_mb:.2f} MB | "
        f"val mean={val.mean():.4f} std={val.std():.4f} min={val.min():.2f} max={val.max():.2f})"
    )

    if remove_raw:
        for p in (obs_p, act_p, val_p, meta_p):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    gdir = sys.argv[1] if len(sys.argv) > 1 else "gpu_pack"
    pack_expert_buffer(gdir)
