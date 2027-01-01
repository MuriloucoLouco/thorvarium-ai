# `gpu_pack/` — Simulador CUDA e Treinadores em GPU (PyTorch / Modal)

Esta pasta contém o simulador de física **100% residente em GPU (CUDA C++)** e os pipelines de treinamento por *Self-Play* e *Expert Iteration* (rodáveis localmente em GPU NVIDIA ou em nuvem via **Modal**).

## Arquivos Ativos (Geração Atual: `ThorNet-v7` / `ThorNet-v8`)
| Arquivo | Função |
| :--- | :--- |
| `thorvarium_cuda.cu` | Física completa e bit-exata do Thorvarium 2 em CUDA C++ (`~2,37M turnos/s` em T4, com encoders `v7` e `v8`). |
| `cuda_env.py` | Wrapper PyTorch que compila e expõe os kernels de `thorvarium_cuda.cu` como ambiente vetorizado em GPU. |
| `thornet_v7.py` / `thornet_v8.py` | Definição das arquiteturas `ThorNet-v7` (MSE) e `ThorNet-v8` (HL-Gauss 51 bins + `sample_k_unique`) e exportador `.json`+`.bin`. |
| `train_thornet_v7.py` / `train_thornet_v8.py` | Loop de treino em GPU: warm-start BC → Self-Play com busca Nash `K×M` + `H=2` seletivo + liga histórica + telemetria CSV/NPZ e 4 snapshots. |
| `modal_train_v7.py` / `modal_train_v8.py` | Wrappers prontos para rodar na nuvem **Modal (`L40S`)** com volume persistente (`--resume`) e timeout rígido de segurança. |
| `train_deep_continuous_gpu.py` | Fornece o solver vetorizado `batched_cfr_plus` (usado por `v7`/`v8`) e o experimento histórico `H=5` contínuo em Shared Memory. |

## Arquivos Históricos (Gerações `v3`–`v6`)
- `model.py`, `train_gpu_league.py`, `native_env.py`, `pack_expert_npz.py`, `preflight_check.py`: pipeline `AlphaStar v3/v4/v5` (PPO + Exploiters + Expert Iteration).
- `model_v6.py`, `train_alphazero_gpu.py`, `distill_v6_fast.py`, `export_v6.py`, `hl_gauss.py`, `modal_train_v6.py`, `preflight_v6.py`: pipeline `AlphaZero v6` (SwiGLU + Crítico Bilinear Q).

## Datasets de Treino
Os datasets binários (`v8_expert_dataset.bin`, `v7_warmstart_e1.bin`, `expert_search_buffer.npz`) ficam hospedados na [Release `v8.1-datasets`](https://github.com/MuriloucoLouco/thorvarium-ai/releases/tag/v8.1-datasets) para manter o `git clone` leve.
