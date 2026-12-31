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
| `nnue-v6-native` | Neural Híbrido v6 (Expert Iteration `v3/v4`) | Rede `80→128→64→1` (`models/nnue_v6.json`, 43,8k amostras) — `63,7%` (`+98 Elo`) sobre `nnue-v5` |
| `nnue-v7-native` | **Neural Híbrido v7 (Destilado `v5`, padrão no Stage 1)** | Rede rápida `80→128→64→1` (`models/nnue_v7.json`, 52,9k amostras do `v5`, `val_mse=0,0910`, `sign_acc=80,9%`) — **`+44 Elo @ 100 ms` / `+55 Elo @ 500 ms`** dentro do `alphastar-h2 (v5)` |
| `alphazero-native` / `policy-pure` | Deep Learning Supervisionado (CPU) | Policy Network v3 (32 bins polares + mira target-relative) como *prior* no Double Oracle |
| `alphastar-pure` | **Transformer GPU Puro `v5` (`~0,9 ms` C++)** | `ThorvariumAlphaStarNet v5` (880k params, `3,35 MB`, `42,11M` steps + Expert Iteration + Coord + KataGo Aux + R-NaD) — **`93,3%` (`+458 Elo`)** vs `v3-pure` e **`81,3%` (`+255 Elo`)** vs `nnue-v6-100ms`! |
| `alphastar-search` | **Híbrido H=1 (`1633 Elo` / `1788 Glicko-2`)** | `ThorvariumAlphaStarNet` (9 modos de mira preditiva) + busca exata C++17 Double Oracle + NNUE |
| `alphastar-h2` | **Campeão Rápido `v5 + NNUE v7`** | Transformer C++17 **`v5` autoregressivo** + **`NNUE v7`** (`+48 Elo`) + **Batch Duplo AVX2 2×4 FMA** + **CFR+/RM+** + **Calibração `H=1→H=2`** (`+55` a `+61 Elo @ 100 ms` / `+89 Elo @ 500 ms` sobre `v3`) |
| `alphastar-deep` | **Campeão Deep Think `v5 + NNUE v7` (`2s` / `5s H=3`)** | Escalonamento *anytime* (`79,7%` `2s vs 500ms`, `62,5%` `5s H=3 vs 2s`, `81,3%` `5s H=3 vs 500ms`), **`H=3` seletivo no suporte Mini-Nash** e **Endgame `H=4`** |
| `sm-mcts-v6` | **Árvore Crescente GT-CFR / SM-MCTS (C++17)** | Árvore simultânea de profundidade variável (`H=2..8`), Equilíbrio Exato CFR+ por nó, calibração de horizonte e paralelização na raiz (`engine/native/sm_mcts.hpp`) |
| `super-hybrid-v6` | **Super-Híbrido CPU (`+47 Elo @ 500 ms` vs `alphastar-h2`)** | `decode_plan_ar` no Turno 2 + seleção de linhas CFR+ Nash-support + sementes táticas cirúrgicas fora da grade `64×9` (focus-fire, cover de asteroide, anti-EMP, órbita de Buraco Negro) + polimento local por nave + Mini-Nash `3×3` calibrado (`163W-37D-120L`, `56,7% WR`, **`+80 Elo` no Cen 1** em 320 jogos inéditos) |
| `alphazero-v6-pure` / `qsearch` / `super` / `dual` | **Runtime C++17 AVX2 `AlphaZero v6` (`ThorvariumV6Net`)** | Motor nativo `V6NetCPP` (`engine/native/v6_net_cpp.hpp`) com Pre-RMSNorm + SwiGLU + HL-Gauss 51 bins + Coordenação AR + Crítico Bilinear `Q(s,a1,a2)` (paridade `< 1e-4` vs PyTorch). Suporta professor `small` (`3,73M`, `~1,04 ms/eval`), aluno destilado `fast` (`845k`, `~0,28 ms/eval`) e modo `dual` (raiz + árvore rápida). Caminho customizável via `THORVARIUM_V6_MODEL`. |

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

# AlphaZero v6 (Sampled Nash Search H=2 seletivo no Self-Play + HL-Gauss + Destilação GPU -> CPU)
npm run preflight:v6
npm run train:v6 -- --preset small --minutes 180 --num-envs 64 --threads 8 --h2-top 4 --resume --out models/alphazero_v6.pt
PYTHONPATH=. .venv/bin/python gpu_pack/distill_v6_fast.py --teacher models/alphazero_v6.pt --out models/alphazero_v6_fast.pt
PYTHONPATH=. .venv/bin/python scripts/verify_v6_parity.py models/alphazero_v6.pt
node scripts/bench_v6_eval.js --v6 models/alphazero_v6.json --suite pure --pairs 60 --workers 8 --threads 1
# Cloud GPU via Modal ($30/mês grátis no plano Starter):
# modal run gpu_pack/modal_train_v6.py --mode bench
# modal run --detach gpu_pack/modal_train_v6.py --mode phase1

# Torneio round-robin paralelo com partidas espelhadas (Elo + Glicko-2 + Nash Matrix)
npm run tournament -- --pairs 6 --budget 50

# Avaliação de Liga PSRO (Meta-Nash, winrate esperada vs equilíbrio e ciclos intransitivos)
npm run psro -- --pairs 4 --budget 50
```

*(Instruções detalhadas para treino em GPU NVIDIA CUDA em [gpu_pack/README_GPU.md](gpu_pack/README_GPU.md).)*

## Protocolo TPI & Ponte FFDK (TCP e WebSocket `wss://`)

- **TPI (JSON-Lines):** agentes externos em Python, Rust, C++, Go ou Node.js competem via `stdin`/`stdout` (`protocol/tpi_schema.json`, `protocol/tpi_runner.js`).
- **Ponte FFDK:** conecta qualquer agente do laboratório diretamente a um servidor Thorvarium real via TCP ou WebSocket (`wss://.../ws`) com controle de threads OpenMP (`protocol/ffdk_bridge.js --agent nnue-v3-native --budget 150 --threads 4`).
