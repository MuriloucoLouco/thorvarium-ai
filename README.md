# thorvarium-ai

Laboratório aberto de Inteligência Artificial para **Thorvarium 2** — um jogo tático 3v3 de **movimentos simultâneos**, **espaço contínuo** `(x, y, mira, arma)` e **física determinística em 24 sub-frames** (projéteis, asteroides, buraco negro, EMP, escudo e invisibilidade).

O projeto vai do simulador bit-exato em **JavaScript / C++17 (AVX2 + OpenMP) / CUDA GPU (`2,37M turnos/s`)** até busca de **Equilíbrio de Nash (Super-Hybrid + CFR+)** e **Entity Transformers autoregressivos (`ThorNet-v7` / `v8`)**, alcançando **`~2760 Elo`** em `500 ms` na CPU (âncora `legacy-dificil = 1000`).

---

## Principais Resultados (Escada Unificada — 924 Partidas Espelhadas)

Todos os ratings abaixo usam **Bradley-Terry MLE + Glicko-2 (±2RD)** nos 3 cenários (Aberto, Asteroides, Buraco Negro), ancorados no bot oficial `legacy-dificil = 1000` ([ver tabela completa](results/bench_v7_ladder.md)):

| Agente | Arquitetura / Método | Latência Rede | Elo | Glicko-2 (±2RD) |
| :--- | :--- | :---: | ---: | ---: |
| **`thornet-v7-h2` (`500 ms`, `flags=25`)** | **Campeão atual:** `ThorNet-v7 (220k)` + Super-Hybrid Nash + `NashCounter/CoordPolish` | `0,31 ms` | **~2760** | — |
| `v7-500ms` *(base `flags=1`)* | `ThorNet-v7 (220k)` + busca C++17 H=2 (`+338 Elo` de `100 → 500 ms`) | `0,31 ms` | **2723** | 2786 ± 118 |
| `v5-500ms` | Ex-campeão: `AlphaStar v5 (880k)` + `NNUE v7` | `0,96 ms` | **2675** | 2705 ± 118 |
| `v7-100ms` | `ThorNet-v7 (220k)` com orçamento rápido de `100 ms/turno` | `0,31 ms` | **2432** | 2447 ± 96 |
| **`v7-pure`** *(sem busca!)* | `ThorNet-v7 (220k)` puro em C++17 AVX2 (`+81 Elo` vs `v5-pure` com 4× menos params) | `0,31 ms` | **2062** | 2062 ± 66 |
| `v5-pure` *(sem busca)* | `AlphaStar v5 (880k)` (`42,1M` steps + Expert Iteration) | `0,96 ms` | **2014** | 2034 ± 62 |
| `nnue-v6-100ms` | Busca Double Oracle + NNUE `80→128→64→1` (`~5 µs`) | `0,005 ms` | **1807** | 1809 ± 106 |
| `hardcore` | Bot leve em JS puro (`~8 ms/turno`) | — | **1550** | 1477 ± 102 |
| `legacy-dificil` | Bot oficial do servidor (âncora fixa) | — | **1000** | 814 ± 260 |

---

## Como o Sistema Funciona (Resumo)

```mermaid
flowchart LR
    A["Física Bit-Exata\nC++17 (~50k turnos/s)\nCUDA (~2,37M turnos/s)"] --> B["Stage 1: Evolução Contínua\nNNUE v7 (~5 µs)\n+ NashCounter + CoordPolish"]
    B --> C["Stage 2: Matriz K×M\nThorNet-v7 AVX2 (0,31 ms)\n+ Refinamento H=2"]
    C --> D["Equilíbrio de Nash (CFR+)\nEstratégia mista final"]
```

- **Por que não usar Alpha-Beta ou MCTS padrão?** Porque as jogadas são **simultâneas** e **contínuas** para 3 naves. A solução ótima é uma estratégia mista (**Equilíbrio de Nash**) e uma política **multimodal autoregressiva** que evita *mode-averaging* e coordena as 3 naves juntas.
- **Quer entender cada termo técnico (`NNUE`, `CFR+`, `Double Oracle`, `HL-Gauss`, `AR`, `.json`+`.bin`)?** Leia a documentação estruturada:
  - **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Como o motor, a busca e as redes se conectam + **Glossário em português claro**.
  - **[docs/MODELS.md](docs/MODELS.md)** — Explicação do formato `.json`+`.bin` e de cada família de modelo (`ThorNet-v7`, `v8.1`, `AlphaStar v5`, `NNUE`).
  - **[docs/RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md)** — Resumo científico do que funcionou, do que falhou em ablação A/B e por quê.

---

## Quickstart

```bash
# 1. Instalar dependências Node.js
npm install

# 2. Compilar o motor nativo C++17 + OpenMP + AVX2 (obrigatório para velocidade máxima)
npm run build:native

# 3. Rodar a suíte de testes (paridade bit-a-bit JS x C++, Nash, V6NetCPP e V7NetCPP)
node --test --test-concurrency=1 tests/*.test.js

# 4. Rodar a bateria rápida de 8 cenários táticos pré-fabricados (puzzles)
node scripts/tactical_scenarios_lab.js

# 5. Rodar a escada completa de Elo + Glicko-2 (ou um torneio rápido)
node scripts/bench_v7_ladder.js --workers 4 --threads 1 --save results/bench_v7_ladder.md
```

### Treino em GPU (CUDA / Modal) e Datasets
- Os datasets binários de *Expert Iteration* (`v8_expert_dataset.bin`, `v7_warmstart_e1.bin`, `expert_search_buffer.npz`) e a telemetria completa do `ThorNet-v8.1` (`metrics_v8.csv`, `eval_probe_samples.npz`) estão disponíveis na **[Release `v8.1-datasets`](https://github.com/MuriloucoLouco/thorvarium-ai/releases/tag/v8.1-datasets)**.
- Instruções de treino e telemetria em GPU em [gpu_pack/README.md](gpu_pack/README.md).

---

## Estrutura do Repositório

```text
thorvarium-ai/
├── engine/
│   ├── js/                 # Simulador de referência em JavaScript
│   └── native/             # Motor C++17 AVX2/OpenMP (física + V7NetCPP + Super-Hybrid Nash)
├── agents/                 # Registro de agentes, busca tática, NNUEs e wrappers RL
├── models/                 # Pesos treinados (.json + .bin) — veja models/README.md
├── gpu_pack/               # Simulador CUDA GPU + treinadores ThorNet-v7/v8 e Modal — veja gpu_pack/README.md
├── arena/                  # Runner paralelo de torneios, Elo/Glicko-2 e Liga PSRO
├── protocol/               # Protocolo externo TPI (JSONL) e ponte FFDK (TCP/WebSocket)
├── scripts/                # Benchmarks, puzzles, autópsia e paridade — veja scripts/README.md
│   └── experiments/        # Scripts de experimentos e ablações históricas (preservados)
├── results/                # Relatórios oficiais de benchmarks em Markdown
├── tests/                  # Testes unitários e diferenciais (16/16 passando)
└── docs/
    ├── ARCHITECTURE.md     # Arquitetura detalhada + Glossário de termos técnicos
    ├── MODELS.md           # Guia de modelos e formato .json + .bin
    ├── RESEARCH_SUMMARY.md # Síntese de ablações positivas e negativas
    └── archive/            # Diários cronológicos completos (AI_DEVLOG e RESEARCH_AND_ABLATIONS)
```

---

## Licença

[GPL-3.0-or-later](LICENSE)
