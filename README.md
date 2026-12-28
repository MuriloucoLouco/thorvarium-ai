# thorvarium-ai

Laboratório aberto e poliglota de Inteligência Artificial para **Thorvarium 2** — focado em maximizar Elo (sem dataset humano prévio) com engine nativa **C++17 (N-API)**, busca contínua **Double Oracle RHEA-Nash**, avaliador neural **NNUE v2**, co-evolução de loadouts e **Liga PSRO**.

## Agentes ativos

| Agente | Papel | Paradigma / Observação |
| :--- | :--- | :--- |
| `random` | Piso de referência | Movimentos e armas aleatórios |
| `legacy-facil` / `medio` / `dificil` | Régua fixa | Bots originais do servidor (`legacy-dificil` ancorado em **1000 Elo**) |
| `evolved-nash` | Referência ultrarrápida (~1400 Elo em ~5 ms) | Matriz `12×10` avaliada em C++17 com pesos e loadouts evoluídos + Nash |
| `rhea-do-native` | Campeão S-Tier (**~1570 Elo**) | Double Oracle RHEA-Nash em C++17 (co-evolução contínua + Equilíbrio de Nash) |
| `nnue-v2-native` | Vice-campeão Neural (**~1540 Elo**) | Rede neural `44→64→32→1` (`models/nnue_v2.json`, 37 KB) rodando inline em C++17 `-O3` + Double Oracle |

*(Abordagens que atingiram teto claro de Elo ou foram estritamente dominadas — `sm-mcts`, `neuro-es`, `nash-matrix`, `rhea`/`rhea-nash` JS e `nnue` v1 — ficam preservadas em [agents/archive/README.md](agents/archive/README.md). O diário completo de decisões técnicas e experimentos está em [docs/AI_DEVLOG.md](docs/AI_DEVLOG.md).)*

## Como usar

```bash
npm install

# Compilar engine nativa C++17 (acelera 14×–30×; fallback automático em JS)
npm run build:native

# Rodar suíte de testes (inclui teste diferencial bit-a-bit C++ vs JS)
npm test

# Benchmark de throughput da engine headless (1 thread)
npm run bench

# Treinamentos paralelos em CPU multi-core (exportam modelos leves em models/)
npm run train:es -- --gens 6 --pop 16 --pairs 2
npm run train:loadouts -- --gens 4 --pop 12 --pairs 2
npm run train:nnue:v2 -- --iters 2 --games 400 --epochs 30
npm run train:nnue:v3 -- --iters 2 --games 600 --epochs 32
npm run distill:hardcore

# Deep Learning / RL (Python + PyTorch em .venv; GPU-ready via CUDA/CPU)
npm run collect:policy -- 400 35
npm run train:policy -- --epochs 45
npm run train:ppo -- --updates 100 --steps-per-update 512 --opponent legacy-dificil

# Torneio round-robin paralelo com partidas espelhadas (Elo + Glicko-2 + Nash Matrix)
npm run tournament -- --pairs 4 --budget 50

# Avaliação de Liga PSRO (Meta-Nash, winrate esperada vs equilíbrio e ciclos intransitivos)
npm run psro -- --pairs 4 --budget 50
```

## Protocolo TPI & Ponte FFDK

- **TPI (JSON-Lines):** agentes externos em Python, Rust, C++, Go ou Node.js competem via `stdin`/`stdout` (`protocol/tpi_schema.json`, `protocol/tpi_runner.js`).
- **Ponte FFDK:** conecta qualquer agente do laboratório diretamente a um servidor Thorvarium real via TCP (`protocol/ffdk_bridge.js`).
