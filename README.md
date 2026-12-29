# thorvarium-ai

Laboratório aberto e poliglota de Inteligência Artificial para **Thorvarium 2** — focado em maximizar Elo (sem dataset humano prévio) com engine nativa **C++17 (N-API + OpenMP)**, busca contínua **Double Oracle RHEA-Nash**, avaliadores neurais **NNUE v2/v3**, co-evolução de loadouts, **Liga PSRO** e pacote **GPU-ready AlphaStar-PPO** (`gpu_pack/`).

## Agentes ativos

| Agente | Papel | Paradigma / Observação |
| :--- | :--- | :--- |
| `random` | Piso de referência | Movimentos e armas aleatórios |
| `legacy-facil` / `medio` / `dificil` | Régua fixa | Bots oficiais do servidor (`legacy-dificil` ancorado em **1000 Elo**) |
| `hardcore` | Bot leve de produção (`~3 ms`, JS puro) | Frotas ágeis + mini-lookahead `4×2` legível em JS puro (sem dependências pesadas; 100% vs `legacy-dificil`) |
| `evolved-nash` | Referência rápida (~5–40 ms) | Matriz `12×10` avaliada em C++17 com pesos e loadouts evoluídos + Equilíbrio de Nash |
| `rhea-do-native` | S-Tier C++17 (OpenMP) | Double Oracle RHEA-Nash em C++17 (co-evolução contínua + Equilíbrio de Nash) |
| `nnue-v2-native` | Neural Híbrido v2 | Rede neural `44→64→32→1` (`models/nnue_v2.json`, 37 KB) inline em C++17 `-O3` + Double Oracle |
| `nnue-v3-native` / `nnue-v3-h2` | Neural Híbrido v3 (80 features) | Rede neural `80→96→48→1` (`models/nnue_v3.json`, ~90 KB) treinada contra frotas evoluídas e counter `3× Model 5` |
| `nnue-v4-native` | Neural Híbrido v4 (Destilado v2) | Rede `80→128→64→1` (`models/nnue_v4.json`, 18,7k params) destilada da AlphaStar v2 (`58,3%` vs `nnue-v3`) |
| `nnue-v5-native` | Neural Híbrido v5 (Destilado v3) | Rede `80→128→64→1` (`models/nnue_v5.json`, 63,9k estados nos 3 cenários) destilada da AlphaStar v3 (`61,7%`, ~`+83 Elo` vs `nnue-v4`) |
| `nnue-v6-native` | **Neural Híbrido v6 (Expert Iteration H=2)** | Rede `80→128→64→1` (`models/nnue_v6.json`, 43,8k amostras ponderadas de busca `H=2` + ensemble `v3/v4`) — **`63,7%` (`+98 Elo`)** sobre `nnue-v5` (~**`1847 Elo`** standalone) |
| `alphazero-native` / `policy-pure` | Deep Learning Supervisionado (CPU) | Policy Network v3 (32 bins polares + mira target-relative) como *prior* no Double Oracle |
| `alphastar-pure` | **Transformer GPU Puro (`~1,3 ms` C++ / `~8 ms` JS)** | `ThorvariumAlphaStarNet v2` (424k params, `1,62 MB`, 1,18M jogos em Self-Play `g151`), zero GPU/Python em runtime |
| `alphastar-search` | **Híbrido H=1 (`1633 Elo` / `1788 Glicko-2`)** | `ThorvariumAlphaStarNet v2` (9 modos de mira preditiva) + busca exata C++17 Double Oracle + NNUE v3 |
| `alphastar-h2` | **Campeão Rápido (`2122 Elo @ 100 ms` / `2398 Elo @ 500 ms`)** | Transformer C++17 `v3` **Batch Duplo AVX2 2×4 FMA** (`+45%` Stage 2) + **CFR+/RM+** + **Calibração `H=1→H=2`** + **Classificador de Regime** + **`NNUE v6`** |
| `alphastar-deep` | **Campeão Deep Think (`2542 Elo @ 2s` / `2638 Elo @ 5s H=3`)** | `alphastar-h2` com escalonamento *anytime* (`93,8%` vs `100 ms`, `68,8%` vs `500 ms`), **`H=3` seletivo no suporte Mini-Nash (`62,5%` vs `2s`)**, **Endgame `H=4`** e Time Management adaptativo |

*(Abordagens que atingiram teto claro de Elo ou foram estritamente dominadas — `sm-mcts`, `neuro-es`, `nash-matrix`, `rhea`/`rhea-nash` JS e `nnue` v1 — ficam preservadas em [agents/archive/README.md](agents/archive/README.md). O diário cronológico está em [docs/AI_DEVLOG.md](docs/AI_DEVLOG.md) e o caderno completo de pesquisa, ablações positivas/negativas e lições aprendidas está em [docs/RESEARCH_AND_ABLATIONS.md](docs/RESEARCH_AND_ABLATIONS.md).)*

## Como usar

```bash
npm install

# Compilar engine nativa C++17 + OpenMP para Node.js (acelera 14×–30×; fallback em JS)
npm run build:native

# Compilar biblioteca compartilhada C++17 + OpenMP para Python (~98.000 steps/s via ctypes)
npm run build:py-native

# Rodar suíte de testes (inclui teste diferencial bit-a-bit C++ vs JS)
npm test

# Benchmarks de engine e escalonamento por tempo de pensamento
npm run bench
npm run bench:scaling
node scripts/bench_alphastar_scaling.js
node scripts/bench_grand_elo.js 3
node scripts/bench_deep_ladder.js
npm run bench:v3 -- --v3 models/alphastar_v3.json
npm run bench:v4 -- --v4 models/alphastar_v4.json --v3 models/alphastar_v3.json

# Treinamentos paralelos em CPU multi-core (exportam modelos leves em models/)
npm run train:es -- --gens 6 --pop 16 --pairs 2
npm run train:loadouts -- --gens 6 --pop 18 --workers 16
node agents/evolution/solve_nash_loadouts.js
npm run train:nnue:v2 -- --iters 2 --games 400 --epochs 30
npm run train:nnue:v3 -- --iters 2 --games 400 --epochs 32
node agents/hybrid/nnue_v4_distill.js
node agents/hybrid/nnue_v5_distill.js
node agents/hybrid/nnue_v6_distill.js
npm run distill:hardcore

# Deep Learning / RL (Python + PyTorch em .venv; GPU-ready via CUDA/CPU + Expert Iteration)
npm run collect:policy -- 400 35
npm run collect:expert
npm run train:policy -- --epochs 45
npm run preflight:gpu
npm run train:gpu -- --minutes 180 --num-envs 64 --rollout-steps 64 --threads 8 --resume --out models/alphastar_v4.pt
PYTHONPATH=. .venv/bin/python agents/rl/export_alphastar.py models/alphastar_v4.pt

# Torneio round-robin paralelo com partidas espelhadas (Elo + Glicko-2 + Nash Matrix)
npm run tournament -- --pairs 6 --budget 50

# Avaliação de Liga PSRO (Meta-Nash, winrate esperada vs equilíbrio e ciclos intransitivos)
npm run psro -- --pairs 4 --budget 50
```

*(Instruções detalhadas para treino em GPU NVIDIA CUDA em [gpu_pack/README_GPU.md](gpu_pack/README_GPU.md).)*

## Protocolo TPI & Ponte FFDK (TCP e WebSocket `wss://`)

- **TPI (JSON-Lines):** agentes externos em Python, Rust, C++, Go ou Node.js competem via `stdin`/`stdout` (`protocol/tpi_schema.json`, `protocol/tpi_runner.js`).
- **Ponte FFDK:** conecta qualquer agente do laboratório diretamente a um servidor Thorvarium real via TCP ou WebSocket (`wss://.../ws`) com controle de threads OpenMP (`protocol/ffdk_bridge.js --agent nnue-v3-native --budget 150 --threads 4`).
