"""
Modal L40S Training Wrapper for ThorStrat (Recurrent Full-Episode PPO).

Usage:
  .venv/bin/modal run gpu_pack/modal_train_thorstrat.py --minutes 5 --no-resume
  .venv/bin/modal run gpu_pack/modal_train_thorstrat.py --minutes 120 --resume
"""
import os
import subprocess
import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
V10_JSON_LOCAL = os.path.join(ROOT, "models", "thornet_v10_fast.json")
V10_BIN_LOCAL = os.path.join(ROOT, "models", "thornet_v10_fast.bin")

app = modal.App("thorvarium-thorstrat")
vol = modal.Volume.from_name("thorvarium-v8-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ninja-build", "g++")
    .pip_install("torch==2.5.1", "numpy==1.26.4")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorvarium_cuda.cu"), "/root/gpu_pack/thorvarium_cuda.cu")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cuda_env.py"), "/root/gpu_pack/cuda_env.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thornet.py"), "/root/gpu_pack/thornet.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorstrat.py"), "/root/gpu_pack/thorstrat.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "train_thorstrat.py"), "/root/gpu_pack/train_thorstrat.py")
    .add_local_file(V10_JSON_LOCAL, "/root/models/thornet_v10_fast.json")
    .add_local_file(V10_BIN_LOCAL, "/root/models/thornet_v10_fast.bin")
)


@app.function(gpu="L40S", image=image, volumes={"/vol": vol}, timeout=9000)
def run_thorstrat(
    minutes: float = 5.0,
    num_envs: int = 512,
    rollout_steps: int = 32,
    lr: float = 1.5e-4,
    beta_kl_start: float = 0.025,
    beta_kl_end: float = 0.008,
    resume: bool = True,
    seed: int = 2027,
):
    out_dir = "/vol/thorstrat_v1"
    if not resume and os.path.isdir(out_dir):
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "thorstrat.pt")

    cmd = [
        "python3", "/root/gpu_pack/train_thorstrat.py",
        "--warmstart-v10", "/root/models/thornet_v10_fast.json",
        "--out-dir", out_dir,
        "--checkpoint", ckpt,
        "--minutes", str(minutes),
        "--num-envs", str(num_envs),
        "--rollout-steps", str(rollout_steps),
        "--lr", str(lr),
        "--beta-kl-start", str(beta_kl_start),
        "--beta-kl-end", str(beta_kl_end),
        "--seed", str(seed),
    ]
    if resume and os.path.exists(ckpt):
        cmd.append("--resume")

    subprocess.run(cmd, check=True)
    vol.commit()

    out = {}
    for fname in ("thorstrat.json", "thorstrat.bin", "metrics.csv"):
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
def main(
    minutes: float = 5.0,
    num_envs: int = 512,
    rollout_steps: int = 32,
    lr: float = 1.5e-4,
    beta_kl_start: float = 0.025,
    beta_kl_end: float = 0.008,
    resume: bool = True,
    seed: int = 2027,
):
    if minutes > 130.0:
        raise ValueError(f"minutes={minutes} exceeds 130 min safety cap")
    artifacts = run_thorstrat.remote(
        minutes=minutes, num_envs=num_envs, rollout_steps=rollout_steps,
        lr=lr, beta_kl_start=beta_kl_start, beta_kl_end=beta_kl_end,
        resume=resume, seed=seed,
    )
    models_dir = os.path.join(ROOT, "models")
    tel_dir = os.path.join(ROOT, "results", "thorstrat_telemetry")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(tel_dir, "snapshots"), exist_ok=True)
    for fname, raw in artifacts.items():
        dst = os.path.join(tel_dir if (fname.startswith("snapshots/") or fname == "metrics.csv") else models_dir, fname)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"[LOCAL] Saved {dst} ({len(raw):,} bytes)")
