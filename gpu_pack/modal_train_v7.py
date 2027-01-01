"""
Modal L40S Pilot Wrapper for Etapa 3A — ThorNet-v7 (Multimodal Autoregressive Entity Transformer).

Hard safety timeout prevents runaway billing:
  - Pilot 3A: 42 min training + 50 min hard Modal container timeout (~$1.50 on L40S).
  - Uploads warm-start BC dataset (`v7_warmstart_e1.bin`), runs BC + RL, and downloads
    `thornet_v7.json`, `thornet_v7.bin`, `thornet_v7_bc.json`, `thornet_v7_bc.bin` into `models/`.

Run ONLY after explicit user confirmation:
  .venv/bin/modal run gpu_pack/modal_train_v7.py --minutes 42
"""
import os
import subprocess
import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WARMSTART_LOCAL = os.path.join(ROOT, "gpu_pack", "v7_warmstart_e1.bin")

app = modal.App("thorvarium-thornet-v7")
vol = modal.Volume.from_name("thorvarium-v7-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ninja-build", "g++")
    .pip_install("torch==2.5.1", "numpy==1.26.4")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorvarium_cuda.cu"), "/root/gpu_pack/thorvarium_cuda.cu")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cuda_env.py"), "/root/gpu_pack/cuda_env.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thornet_v7.py"), "/root/gpu_pack/thornet_v7.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "train_deep_continuous_gpu.py"), "/root/gpu_pack/train_deep_continuous_gpu.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "train_thornet_v7.py"), "/root/gpu_pack/train_thornet_v7.py")
)


@app.function(
    gpu="L40S",
    image=image,
    volumes={"/vol": vol},
    timeout=4200,  # Hard 70-minute cap (~$2.25 max even in worst case)
)
def run_v7_pilot(
    bc_bytes: bytes | None = None,
    minutes: float = 42.0,
    num_envs: int = 256,
    bc_epochs: int = 25,
    resume: bool = True,
    seed: int = 42,
):
    os.makedirs("/vol/v7", exist_ok=True)
    bc_remote = "/vol/v7/v7_warmstart_e1.bin"
    if bc_bytes:
        with open(bc_remote, "wb") as f:
            f.write(bc_bytes)
        vol.commit()

    cmd = [
        "python3",
        "/root/gpu_pack/train_thornet_v7.py",
        "--num-envs", str(num_envs),
        "--k-cands", "4",
        "--m-cands", "4",
        "--gamma", "0.99",
        "--shaping", "0.0",
        "--h2-top", "4",
        "--ent-coef", "0.008",
        "--minutes", str(minutes),
        "--bc-epochs", str(bc_epochs),
        "--seed", str(seed),
        "--out-dir", "/vol/v7",
        "--checkpoint", "/vol/v7/thornet_v7.pt",
    ]
    if os.path.exists(bc_remote):
        cmd += ["--bc-data", bc_remote]
    if resume and os.path.exists("/vol/v7/thornet_v7.pt"):
        cmd.append("--resume")

    print("[MODAL L40S v7] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    out = {}
    for fname in ("thornet_v7.json", "thornet_v7.bin", "thornet_v7_bc.json", "thornet_v7_bc.bin"):
        fpath = os.path.join("/vol/v7", fname)
        if os.path.exists(fpath):
            with open(fpath, "rb") as f:
                out[fname] = f.read()
    return out


@app.local_entrypoint()
def main(minutes: float = 60.0, num_envs: int = 256, bc_epochs: int = 25, resume: bool = True, seed: int = 42):
    if minutes > 65.0:
        raise ValueError(f"minutes={minutes} exceeds 65 min safety cap (timeout=70 min)")
    bc_bytes = None
    if os.path.exists(WARMSTART_LOCAL):
        with open(WARMSTART_LOCAL, "rb") as f:
            bc_bytes = f.read()
        print(f"[LOCAL] Uploading warm-start dataset ({len(bc_bytes)/1e6:.2f} MB)...", flush=True)
    artifacts = run_v7_pilot.remote(
        bc_bytes=bc_bytes, minutes=minutes, num_envs=num_envs, bc_epochs=bc_epochs, resume=resume, seed=seed
    )
    models_dir = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    for fname, raw in artifacts.items():
        dst = os.path.join(models_dir, fname)
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"[LOCAL] Saved {dst} ({len(raw):,} bytes)")
