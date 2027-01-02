"""
Unified Modal L40S Training Wrapper for ThorNet (v7, v8, v9 & v10).

Usage (run only after explicit confirmation):
  .venv/bin/modal run gpu_pack/modal_train.py --version 10 --preset fast --minutes 120 --no-resume
"""
import os
import subprocess
import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WARMSTART_LOCAL = os.path.join(ROOT, "gpu_pack", "v8_expert_dataset.bin")

app = modal.App("thorvarium-thornet")
vol = modal.Volume.from_name("thorvarium-v8-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ninja-build", "g++")
    .pip_install("torch==2.5.1", "numpy==1.26.4")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorvarium_cuda.cu"), "/root/gpu_pack/thorvarium_cuda.cu")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cuda_env.py"), "/root/gpu_pack/cuda_env.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cfr.py"), "/root/gpu_pack/cfr.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thornet.py"), "/root/gpu_pack/thornet.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "train_thornet.py"), "/root/gpu_pack/train_thornet.py")
)


@app.function(gpu="L40S", image=image, volumes={"/vol": vol}, timeout=9000)
def run_train(
    bc_bytes: bytes | None = None,
    version: int = 10,
    preset: str = "fast",
    minutes: float = 120.0,
    num_envs: int = 512,
    k_cands: int = 8,
    m_cands: int = 8,
    h2_top: int = 8,
    grad_steps: int = 8,
    bc_epochs: int = 12,
    resume: bool = True,
    seed: int = 42,
):
    out_dir = f"/vol/v{version}_{preset}"
    if not resume and os.path.isdir(out_dir):
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    bc_remote = os.path.join(out_dir, "warmstart.bin")
    if bc_bytes:
        with open(bc_remote, "wb") as f:
            f.write(bc_bytes)
        vol.commit()

    ckpt = os.path.join(out_dir, f"thornet_v{version}_{preset}.pt")
    cmd = [
        "python3", "/root/gpu_pack/train_thornet.py",
        "--version", str(version), "--preset", preset,
        "--num-envs", str(num_envs), "--k-cands", str(k_cands), "--m-cands", str(m_cands),
        "--h2-top", str(h2_top), "--grad-steps", str(grad_steps),
        "--minutes", str(minutes), "--bc-epochs", str(bc_epochs),
        "--seed", str(seed), "--out-dir", out_dir, "--checkpoint", ckpt,
    ]
    if os.path.exists(bc_remote):
        cmd += ["--bc-data", bc_remote]
    if resume and os.path.exists(ckpt):
        cmd.append("--resume")

    subprocess.run(cmd, check=True)
    vol.commit()

    out = {}
    for fname in (
        f"thornet_v{version}_{preset}.json", f"thornet_v{version}_{preset}.bin",
        f"thornet_v{version}_{preset}_bc.json", f"thornet_v{version}_{preset}_bc.bin",
        "metrics.csv", "eval_probe_samples.npz",
    ):
        fp = os.path.join(out_dir, fname)
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                out[fname] = f.read()
    snap_dir = os.path.join(out_dir, "snapshots")
    if os.path.isdir(snap_dir):
        for sf in sorted(os.listdir(snap_dir)):
            if sf.endswith((".json", ".bin")):
                with open(os.path.join(snap_dir, sf), "rb") as f:
                    out[f"snapshots/{sf}"] = f.read()
    return out


@app.local_entrypoint()
def main(version: int = 10, preset: str = "fast", minutes: float = 120.0, num_envs: int = 512, k_cands: int = 8, m_cands: int = 8, h2_top: int = 8, grad_steps: int = 8, bc_epochs: int = 12, resume: bool = True, seed: int = 42):
    if minutes > 130.0:
        raise ValueError(f"minutes={minutes} exceeds 130 min safety cap")
    bc_bytes = open(WARMSTART_LOCAL, "rb").read() if os.path.exists(WARMSTART_LOCAL) else None
    artifacts = run_train.remote(
        bc_bytes=bc_bytes, version=version, preset=preset, minutes=minutes,
        num_envs=num_envs, k_cands=k_cands, m_cands=m_cands, h2_top=h2_top,
        grad_steps=grad_steps, bc_epochs=bc_epochs, resume=resume, seed=seed,
    )
    models_dir = os.path.join(ROOT, "models")
    tel_dir = os.path.join(ROOT, "results", f"v{version}_telemetry")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(tel_dir, "snapshots"), exist_ok=True)
    for fname, raw in artifacts.items():
        dst = os.path.join(tel_dir if (fname.startswith("snapshots/") or fname in ("metrics.csv", "eval_probe_samples.npz")) else models_dir, fname)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"[LOCAL] Saved {dst} ({len(raw):,} bytes)")
