"""
Launcher pronto para rodar o treino AlphaZero v6 na nuvem via Modal (tier Starter dá $30/mês grátis!).

Como usar (na sua máquina ou qualquer terminal com Python + `pip install modal`):
  1. `modal setup` (login gratuito)
  2. `modal run gpu_pack/modal_train_v6.py --preset medium --minutes 180 --gpu A100`
  3. Para retomar do checkpoint salvo no Volume persistente do Modal:
     `modal run gpu_pack/modal_train_v6.py --preset medium --minutes 180 --gpu A100 --resume`
  4. Para baixar o checkpoint treinado:
     `modal volume get thorvarium-v6-vol /alphazero_v6.pt models/alphazero_v6.pt`
"""

import os

try:
    import modal
except ImportError as exc:
    raise SystemExit(
        "Pacote `modal` não instalado. Instale com `pip install modal` e rode `modal setup`."
    ) from exc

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


@app.function(
    image=image,
    gpu="A100",
    cpu=8,
    memory=24576,
    timeout=43200,  # até 12h por execução
    volumes={"/vol": vol},
)
def run_training(
    preset: str = "medium",
    minutes: float = 180.0,
    num_envs: int = 128,
    k_samples: int = 4,
    m_samples: int = 4,
    resume: bool = False,
):
    import subprocess
    import sys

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
    sys.path.insert(0, "/root/thorvarium")
    from gpu_pack.train_alphazero_gpu import train_alphazero_v6

    train_alphazero_v6(
        preset=preset,
        minutes=minutes,
        num_envs=num_envs,
        threads=8,
        k_samples=k_samples,
        m_samples=m_samples,
        out_ckpt="/vol/alphazero_v6.pt",
        metrics_csv="/vol/v6_metrics.csv",
        resume=resume,
        save_every_min=15.0,
    )
    vol.commit()


@app.local_entrypoint()
def main(
    preset: str = "medium",
    minutes: float = 180.0,
    num_envs: int = 128,
    k_samples: int = 4,
    m_samples: int = 4,
    resume: bool = False,
):
    run_training.remote(
        preset=preset,
        minutes=minutes,
        num_envs=num_envs,
        k_samples=k_samples,
        m_samples=m_samples,
        resume=resume,
    )
