# Pacote de Treino em GPU (`gpu_pack/`) — Thorvarium AlphaStar-PPO

Treinador **Entity Self-Attention PPO** acelerado pelo simulador nativo **C++17 + OpenMP** (`~98.000 steps/s` direto via `ctypes`), com suporte automático a **CUDA (`bfloat16`/`float16`)**, limite rígido de tempo (`--minutes`) e `--resume`.

## Passo a passo na máquina com GPU NVIDIA (ex.: RTX 4060 / 5060)

```bash
# 1. Compilar biblioteca nativa C++ para Python (Linux)
npm run build:py-native

# 2. Instalar PyTorch com CUDA no .venv (fora do sandbox, com acesso a nvidia-smi)
.venv/bin/pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch numpy

# 3. Rodar teste de pré-voo (~5s) para confirmar CUDA + C++ + Checkpoint/Resume
PYTHONPATH=. .venv/bin/python gpu_pack/preflight_check.py

# 4. Rodar treino de 45 minutos (para sozinho e salva checkpoint em models/alphastar_v1.pt)
PYTHONPATH=. .venv/bin/python gpu_pack/train_gpu_league.py --minutes 45 --num-envs 64 --rollout-steps 64 --threads 8

# (Opcional) Retomar treino de onde parou:
PYTHONPATH=. .venv/bin/python gpu_pack/train_gpu_league.py --minutes 45 --resume
```

## Saídas geradas
- `models/alphastar_v1.pt`: checkpoint completo da rede v2 (~424k params, 9 modos de mira preditiva + currículo em 5 estágios: `facil -> medio -> dificil -> meta_m5_mix -> selfplay_league` com liga de snapshots).
- `gpu_pack/training_metrics.csv`: curvas de `steps/s`, `stage`, `league_gen`, `winrate`, `avg_rew`, `loss`, `kl` e `entropy` prontas para gráficos.
