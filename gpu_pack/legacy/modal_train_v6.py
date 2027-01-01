"""
Launcher Modal faseado dentro do plano fechado de $30:
  - Fase 0 (`--mode bench`, ~$0.35): mede `search_evals/$` reais em L4 vs L40S (3 min cada).
  - Fase 1 (`--mode phase1`, ~$2.15): 90 min em L4 (12 vCPUs) rodando `v6.5` com busca seletiva H=2
    (`--resume` da iteração 3840 do Kaggle) + 10 min de destilação GPU para `alphazero_v6_fast`.

Uso (NÃO rodar sem aprovação explícita):
  .venv/bin/modal run gpu_pack/modal_train_v6.py --mode bench
  .venv/bin/modal run --detach gpu_pack/modal_train_v6.py --mode phase1
"""

import os
import time

try:
    import modal
except ImportError as exc:
    raise SystemExit("Pacote `modal` não instalado.") from exc

app = modal.App("thorvarium-alphazero-v6")
vol = modal.Volume.from_name("thorvarium-v6-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("g++", "libgomp1")
    .pip_install("torch", "numpy")
    .add_local_dir("gpu_pack", remote_path="/root/thorvarium/gpu_pack")
    .add_local_file(
        "engine/native/thorvarium_py.cpp",
        remote_path="/root/thorvarium/engine/native/thorvarium_py.cpp",
    )
)


def _compile_native():
    import subprocess

    os.chdir("/root/thorvarium")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-shared",
            "-fPIC",
            "-std=c++17",
            "engine/native/thorvarium_py.cpp",
            "-o",
            "engine/native/libthorvarium_py.so",
        ],
        check=True,
    )


def _run_bench_core(gpu_label: str, hourly_cost: float, num_envs: int, threads: int, minutes: float = 2.5):
    import sys

    _compile_native()
    sys.path.insert(0, "/root/thorvarium")
    from gpu_pack.train_alphazero_gpu import train_alphazero_v6

    t0 = time.time()
    train_alphazero_v6(
        preset="small",
        minutes=minutes,
        num_envs=num_envs,
        threads=threads,
        k_samples=4,
        m_samples=4,
        h2_top=4,
        h2_weight=0.45,
        train_steps_per_iter=10,
        batch_size=512,
        eval_every=0,
        out_ckpt=f"/tmp/bench_{gpu_label}.pt",
        metrics_csv=f"/tmp/bench_{gpu_label}.csv",
        resume=False,
        save_every_min=99.0,
    )
    dt = max(1.0, time.time() - t0)
    with open(f"/tmp/bench_{gpu_label}.csv", "r", encoding="utf-8") as f:
        last = f.read().strip().splitlines()[-1].split(",")
    env_steps = int(last[2])
    search_evals = int(last[3])
    cost = hourly_cost * (dt / 3600.0)
    res = {
        "gpu": gpu_label,
        "elapsed_s": round(dt, 1),
        "env_steps": env_steps,
        "search_evals": search_evals,
        "steps_per_sec": round(env_steps / dt, 1),
        "search_per_sec": round(search_evals / dt, 1),
        "evals_per_dollar": round(search_evals / max(1e-6, cost), 0),
        "steps_per_dollar": round(env_steps / max(1e-6, cost), 0),
    }
    print(f"[PHASE0 {gpu_label}] {res}")
    return res


@app.function(image=image, gpu="L4", cpu=12, memory=24576, timeout=360)
def bench_l4():
    return _run_bench_core("L4_12cpu", hourly_cost=1.36, num_envs=96, threads=12, minutes=2.5)


@app.function(image=image, gpu="L40S", cpu=16, memory=32768, timeout=360)
def bench_l40s():
    return _run_bench_core("L40S_16cpu", hourly_cost=2.70, num_envs=128, threads=16, minutes=2.5)


@app.function(
    image=image,
    gpu="L40S",
    cpu=16,
    memory=32768,
    timeout=4500,  # teto rígido 75 min (~$3.37 max absoluto; alvo ~53 min ≈ $2.40)
    volumes={"/vol": vol},
)
def run_phase1_l40s(
    minutes: float = 45.0,
    num_envs: int = 128,
    k_samples: int = 4,
    m_samples: int = 4,
    h2_top: int = 4,
    h2_weight: float = 0.45,
    lr: float = 1.5e-4,
    lr_min: float = 2.0e-5,
    resume: bool = True,
    distill_states: int = 140000,
    distill_epochs: int = 14,
):
    import sys

    _compile_native()
    sys.path.insert(0, "/root/thorvarium")
    from gpu_pack.train_alphazero_gpu import train_alphazero_v6
    from gpu_pack.export_v6 import export_v6_checkpoint
    from gpu_pack.distill_v6_fast import distill_v6_to_fast

    train_alphazero_v6(
        preset="small",
        minutes=minutes,
        num_envs=num_envs,
        threads=16,
        k_samples=k_samples,
        m_samples=m_samples,
        h2_top=h2_top,
        h2_weight=h2_weight,
        train_steps_per_iter=6,
        batch_size=512,
        lr=lr,
        lr_min=lr_min,
        ent_coef=0.010,
        out_ckpt="/vol/alphazero_v6.pt",
        metrics_csv="/vol/v6_metrics.csv",
        resume=resume,
        save_every_min=15.0,
    )
    export_v6_checkpoint("/vol/alphazero_v6.pt", "/vol/alphazero_v6.bin", "/vol/alphazero_v6.json")
    vol.commit()

    distill_v6_to_fast(
        teacher_pt="/vol/alphazero_v6.pt",
        out_pt="/vol/alphazero_v6_fast.pt",
        student_preset="fast",
        num_states=distill_states,
        num_envs=num_envs,
        threads=16,
        epochs=distill_epochs,
        batch_size=512,
        lr=6e-4,
    )
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "bench", minutes: float = 45.0):
    if mode == "bench":
        r_l4 = bench_l4.spawn()
        r_l40s = bench_l40s.spawn()
        print("L4  :", r_l4.get())
        print("L40S:", r_l40s.get())
    elif mode == "phase1":
        run_phase1_l40s.remote(minutes=minutes)
    else:
        raise ValueError(f"Modo desconhecido: {mode} (use 'bench' ou 'phase1')")
