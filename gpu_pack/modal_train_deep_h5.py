"""
Modal L40S Pilot / Scale Wrapper for Phase 4 (H=5 Continuous GPU Training).

Hard safety timeout prevents runaway billing:
  - Pilot mode (default): 30 min training + 35 min hard Modal container timeout (~$1.00 on L40S).
  - Resumes automatically from persistent Modal Volume (`thorvarium-deep-h5-vol`).
  - Downloads `fast_policy_h5.json` and `deep_value_h5.json` directly into `models/` when finished.

Run (ONLY after explicit user confirmation):
  modal run gpu_pack/modal_train_deep_h5.py --minutes 30 --num-envs 512
"""
import os
import subprocess
import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

app = modal.App("thorvarium-deep-h5")
vol = modal.Volume.from_name("thorvarium-deep-h5-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ninja-build", "g++")
    .pip_install("torch==2.5.1", "numpy==1.26.4")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorvarium_cuda.cu"), "/root/gpu_pack/thorvarium_cuda.cu")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cuda_env.py"), "/root/gpu_pack/cuda_env.py")
    .add_local_file(
        os.path.join(ROOT, "gpu_pack", "train_deep_continuous_gpu.py"),
        "/root/gpu_pack/train_deep_continuous_gpu.py",
    )
)


@app.function(
    gpu="L40S",
    image=image,
    volumes={"/vol": vol},
    timeout=2100,  # Hard 35-minute cap (~$1.14 max even in worst case)
)
def run_pilot(
    minutes: float = 30.0,
    num_envs: int = 512,
    k_cands: int = 6,
    m_cands: int = 6,
    horizon: int = 5,
    gamma: float = 0.99,
    shaping: float = 0.0,
    resume: bool = True,
    seed: int = 42,
):
    os.makedirs("/vol/deep_h5", exist_ok=True)
    cmd = [
        "python3",
        "/root/gpu_pack/train_deep_continuous_gpu.py",
        "--num-envs", str(num_envs),
        "--k-cands", str(k_cands),
        "--m-cands", str(m_cands),
        "--horizon", str(horizon),
        "--gamma", str(gamma),
        "--shaping", str(shaping),
        "--minutes", str(minutes),
        "--seed", str(seed),
        "--out-dir", "/vol/deep_h5",
        "--checkpoint", "/vol/deep_h5/deep_cont_h5.pt",
    ]
    if resume and os.path.exists("/vol/deep_h5/deep_cont_h5.pt"):
        cmd.append("--resume")

    print("[MODAL L40S] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    vol.commit()

    out = {}
    for fname in ("fast_policy_h5.json", "deep_value_h5.json"):
        fpath = os.path.join("/vol/deep_h5", fname)
        if os.path.exists(fpath):
            with open(fpath, "rb") as f:
                out[fname] = f.read()
    return out


@app.local_entrypoint()
def main(
    minutes: float = 30.0,
    num_envs: int = 512,
    k_cands: int = 6,
    m_cands: int = 6,
    horizon: int = 5,
    resume: bool = True,
    seed: int = 42,
):
    # Safety guard: pilot timeout is 35 min; refuse >32 min without editing timeout explicitly
    if minutes > 32.0:
        raise ValueError(f"minutes={minutes} exceeds 32 min pilot safety cap (container timeout=35 min)")
    artifacts = run_pilot.remote(
        minutes=minutes,
        num_envs=num_envs,
        k_cands=k_cands,
        m_cands=m_cands,
        horizon=horizon,
        resume=resume,
        seed=seed,
    )
    models_dir = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    for fname, raw in artifacts.items():
        dst = os.path.join(models_dir, fname)
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"[LOCAL] Saved {dst} ({len(raw):,} bytes)")
