"""
Modal L40S Wrapper for Tier 2 — ThorNet-v8 (Large ~1.22M Teacher + Auto-Distilled Fast ~225k Student).

Hard safety timeout prevents runaway billing:
  - Default: 55 min RL + ~2 min distillation + 70 min hard container timeout (~$1.95-$2.25 max on L40S).
  - Run ONLY after explicit user confirmation:
      .venv/bin/modal run gpu_pack/modal_train_v8.py --minutes 55 --preset large
"""
import os
import subprocess
import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WARMSTART_LOCAL = os.path.join(ROOT, "gpu_pack", "v8_expert_dataset.bin")

app = modal.App("thorvarium-thornet-v8")
vol = modal.Volume.from_name("thorvarium-v8-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ninja-build", "g++")
    .pip_install("torch==2.5.1", "numpy==1.26.4")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorvarium_cuda.cu"), "/root/gpu_pack/thorvarium_cuda.cu")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cuda_env.py"), "/root/gpu_pack/cuda_env.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thornet_v8.py"), "/root/gpu_pack/thornet_v8.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "train_deep_continuous_gpu.py"), "/root/gpu_pack/train_deep_continuous_gpu.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "train_thornet_v8.py"), "/root/gpu_pack/train_thornet_v8.py")
)


@app.function(
    gpu="L40S",
    image=image,
    volumes={"/vol": vol},
    timeout=4500,  # Hard 75-minute cap (~$2.40 max even in worst case)
)
def run_v8_train(
    bc_bytes: bytes | None = None,
    preset: str = "fast",
    minutes: float = 25.0,
    num_envs: int = 256,
    k_cands: int = 4,
    m_cands: int = 4,
    h2_top: int = 4,
    bc_epochs: int = 12,
    resume: bool = True,
    seed: int = 42,
):
    os.makedirs("/vol/v8_1", exist_ok=True)
    bc_remote = "/vol/v8_1/warmstart_v8.bin"
    if bc_bytes:
        with open(bc_remote, "wb") as f:
            f.write(bc_bytes)
        vol.commit()

    ckpt = f"/vol/v8_1/thornet_v8_{preset}.pt"
    cmd = [
        "python3",
        "/root/gpu_pack/train_thornet_v8.py",
        "--preset", preset,
        "--num-envs", str(num_envs),
        "--k-cands", str(k_cands),
        "--m-cands", str(m_cands),
        "--gamma", "0.99",
        "--shaping", "0.0",
        "--h2-top", str(h2_top),
        "--ent-coef", "0.008",
        "--minutes", str(minutes),
        "--bc-epochs", str(bc_epochs),
        "--seed", str(seed),
        "--out-dir", "/vol/v8_1",
        "--checkpoint", ckpt,
    ]
    if os.path.exists(bc_remote):
        cmd += ["--bc-data", bc_remote]
    if resume and os.path.exists(ckpt):
        cmd.append("--resume")

    print(f"[MODAL L40S v8.1:{preset}] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    out = {}
    for fname in (
        "thornet_v8_large.json", "thornet_v8_large.bin",
        "thornet_v8_fast.json", "thornet_v8_fast.bin",
        f"thornet_v8_{preset}_bc.json", f"thornet_v8_{preset}_bc.bin",
        "metrics_v8.csv", "eval_probe_samples.npz",
    ):
        fpath = os.path.join("/vol/v8_1", fname)
        if os.path.exists(fpath):
            with open(fpath, "rb") as f:
                out[fname] = f.read()
    snap_dir = "/vol/v8_1/snapshots"
    if os.path.isdir(snap_dir):
        for sf in sorted(os.listdir(snap_dir)):
            if sf.endswith((".json", ".bin")):
                with open(os.path.join(snap_dir, sf), "rb") as f:
                    out[f"snapshots/{sf}"] = f.read()
    return out


@app.local_entrypoint()
def main(preset: str = "fast", minutes: float = 25.0, num_envs: int = 256, k_cands: int = 4, m_cands: int = 4, h2_top: int = 4, bc_epochs: int = 12, resume: bool = True, seed: int = 42):
    if minutes > 75.0:
        raise ValueError(f"minutes={minutes} exceeds 75 min safety cap")
    bc_bytes = None
    if os.path.exists(WARMSTART_LOCAL):
        with open(WARMSTART_LOCAL, "rb") as f:
            bc_bytes = f.read()
        print(f"[LOCAL] Uploading native v8 expert dataset ({len(bc_bytes)/1e6:.2f} MB)...", flush=True)
    artifacts = run_v8_train.remote(
        bc_bytes=bc_bytes, preset=preset, minutes=minutes, num_envs=num_envs,
        k_cands=k_cands, m_cands=m_cands, h2_top=h2_top, bc_epochs=bc_epochs, resume=resume, seed=seed
    )
    models_dir = os.path.join(ROOT, "models")
    tel_dir = os.path.join(ROOT, "results", "v8_telemetry")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(tel_dir, "snapshots"), exist_ok=True)
    for fname, raw in artifacts.items():
        if fname.startswith("snapshots/") or fname in ("metrics_v8.csv", "eval_probe_samples.npz"):
            dst = os.path.join(tel_dir, fname)
        else:
            dst = os.path.join(models_dir, fname)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"[LOCAL] Saved {dst} ({len(raw):,} bytes)")
