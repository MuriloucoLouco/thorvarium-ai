# `models/` — Guia dos Modelos Salvos e do Formato `.json` + `.bin`

Esta pasta guarda os pesos treinados das redes neurais e tabelas evoluídas usadas pelos agentes do `thorvarium-ai`.

## Por que existem arquivos `.json` e `.bin` juntos?

As redes grandes (`ThorNet-v7`, `ThorNet-v8`, `AlphaStar`, `AlphaZero v6`) são treinadas em **Python/PyTorch** na GPU (arquivos `.pt`), mas na hora de jogar precisam rodar dentro do **motor C++17 (Node.js)** em menos de **1 milissegundo**, sem depender do PyTorch instalado.

Para isso, cada modelo neural é exportado em um par de arquivos:
- **`.bin`**: um bloco binário contínuo de números `float32` (todos os pesos da rede enfileirados em memória). O C++ carrega esse arquivo direto para a RAM e multiplica usando instruções vetoriais **AVX2** em `~0,31 ms`.
- **`.json`**: o **manifesto** do `.bin`. Ele descreve a arquitetura (`d_model`, número de camadas, cabeças de atenção, bins), metadados do treino (`steps`, `evals`) e o mapa exato de *offset* e tamanho de cada tensor dentro do `.bin`.

Já os modelos menores (`nnue_*.json`, `evolved_weights.json`, `evolved_loadouts.json`) têm poucos milhares de números e cabem inteiros dentro de um único `.json`.

---

## O que é cada arquivo nesta pasta?

### Modelos Ativos (usados pelo campeão atual `thornet-v7-h2`, `~2760 Elo @ 500 ms`)
| Arquivos | Papel | Tamanho | Como funciona |
| :--- | :--- | :---: | :--- |
| `thornet_v7.{json,bin}` | **Cérebro principal (Campeão #1)** | `859 KB` (`220k` params) | Transformer de entidades (`12×24` tokens) que gera ações multimodais coordenadas das 3 naves + avaliação da posição (`0,31 ms/eval` em C++). |
| `nnue_v7.json` | **Avaliador ultra-rápido do Stage 1** | `128 KB` (`18,7k` params) | Rede MLP leve (`80→128→64→1`) que roda em `~5 µs` para filtrar milhares de jogadas por segundo antes da rede grande. |
| `evolved_weights.json` | Pesos da heurística base | `<1 KB` | Coeficientes evoluídos (HP, distância, escudo, etc.) combinados com a NNUE no Stage 1. |
| `evolved_loadouts.json` | Composições de naves | `2 KB` | Pool de frotas (modelos + armas) obtido por co-evolução. |

### Nova Geração Experimental (`ThorNet-v8.1`)
| Arquivos | Papel | Observação |
| :--- | :--- | :--- |
| `thornet_v8_fast.{json,bin}` | **Transformer `v8.1` (`225k` params)** | Adiciona cabeça de valor distribucional **HL-Gauss (51 bins)** + geometria real de asteroides `(half_w, half_h)`. Supera a `v7` no Buraco Negro (`C2: 60%`) e empata na busca geral (`~2730 Elo`). |
| `thornet_v7_bc.{json,bin}` / `thornet_v8_fast_bc.{json,bin}` | Snapshots pós-*Behavior Cloning* (antes do RL) | Guardados para medir exatamente quanto Elo o self-play em GPU adicionou sobre o aprendizado supervisionado inicial. |

### Linhagem Histórica (preservada para benchmarks comparativos na escada Elo)
- **`alphastar_v1..v5.{json,bin}`**: geração anterior de Transformers (`880k` params, grade espacial 64-bin). A **`v5`** (`3,35 MB`, `2675 Elo @ 500 ms`) foi o antigo campeão antes da `ThorNet-v7`.
- **`alphazero_v6*.{json,bin}`**: experimento com Transformer Pre-RMSNorm + SwiGLU + crítico bilinear `Q(s, a1, a2)`.
- **`nnue_v1..v6.json` e `nnue_v8.json`**: gerações anteriores da NNUE (destiladas de `v2`, `v3`, `v4`, e experimento com raycast de geometria).
- **`deep_value_*.json` e `fast_policy_*.json`**: experimento de busca contínua `H=5` em GPU (provou que políticas contínuas unimodais sofrem de *mode-averaging* em jogos simultâneos).
- **`policy_v1..v3.json`, `ppo_entity_v1.pt`, `neuro_es.json`**: protótipos iniciais de aprendizado supervisionado, PPO em CPU e neuroevolução.

Para uma explicação completa das arquiteturas e dos termos técnicos, veja [docs/MODELS.md](../docs/MODELS.md) e [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).
