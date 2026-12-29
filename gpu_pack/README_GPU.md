# Pacote de Treino em GPU (`gpu_pack/` v5) — Thorvarium AlphaStar-PPO + Expert Iteration

Treinador **Entity Self-Attention PPO v4/v5** acelerado pelo simulador nativo **C++17 + OpenMP** (`libthorvarium_py.so/.dll`), com suporte automático a **CUDA (`bfloat16`/`float16`)**, **Coordenação Autoregressiva (`ship 0→1→2`)**, **Cabeças Auxiliares KataGo** (`HP T+3`, `Opp Move`, `Game Length`), **R-NaD** (*Regularized Nash Dynamics*), **Cosine LR Schedule**, **10 loadouts diversificados** (incluindo `M1`, `Torpedo Triplo` e `Autodestruição`), **hitbox exata do Buraco Negro** e **Expert Iteration** (destilação online de transições de busca C++ `H=2` `~2280+ Elo` via `gpu_pack/expert_search_buffer.npz`).

## Passo a passo na máquina com GPU NVIDIA (ex.: RTX 4060 / 5060 / Colab / RunPod)

```bash
# 1. Compilar biblioteca nativa C++ para Python (Linux)
npm run build:py-native

# 2. Instalar PyTorch com CUDA no .venv
.venv/bin/pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch numpy

# 3. Rodar teste de pré-voo (~5s) para confirmar CUDA + C++ + Expert Iteration + Resume
PYTHONPATH=. .venv/bin/python gpu_pack/preflight_check.py

# 4A. RETOMAR checkpoint v4 existente (ex.: 18,96M -> 45M-60M steps, ~2h-3h em RTX 4060/5060):
# (Detecta automaticamente gpu_pack/expert_search_buffer.npz se presente!)
PYTHONPATH=. .venv/bin/python gpu_pack/train_gpu_league.py \
  --resume --out models/alphastar_v4.pt \
  --minutes 180 --num-envs 64 --rollout-steps 64 --threads 8 \
  --lr 2.5e-4 --lr-min 6e-5 --target-steps 60000000 --expert-weight 0.14

# 4B. OU iniciar treino do zero (v5):
PYTHONPATH=. .venv/bin/python gpu_pack/train_gpu_league.py \
  --out models/alphastar_v5.pt \
  --minutes 240 --num-envs 64 --rollout-steps 64 --threads 8 \
  --lr 3e-4 --lr-min 8e-5 --target-steps 60000000 --expert-weight 0.14

# 5. (Opcional) Regenerar o buffer de Expert Iteration em CPU antes do treino:
npm run collect:expert
```

## Exportar pesos treinados para C++17 / JS (0 FLOPs das cabeças auxiliares!)

```bash
PYTHONPATH=. .venv/bin/python agents/rl/export_alphastar.py models/alphastar_v4.pt
npm run bench:v4 -- --v4 models/alphastar_v4.json --v3 models/alphastar_v3.json
```

## Saídas geradas
- `models/alphastar_v4.pt` (ou `v5.pt`): checkpoint completo com `state_dict`, otimizador, `exploiter_state`, `ref_state` (R-NaD) e pools da Liga (`league_pool` + `exploiter_pool`).
- `gpu_pack/training_metrics.csv`: curvas completas (`steps/s`, `stage`, `league_gen`, `winrate`, `avg_rew`, `loss`, `kl`, `entropy`, `aux_hp`, `aux_opp`, `aux_len`, `exp_loss`, `lr`).
- `gpu_pack/expert_search_buffer.npz`: dataset comprimido de transições de busca C++ `H=2` (`obs_12x20`, `act_3x4`, `val_ret`) para *Expert Iteration*.
