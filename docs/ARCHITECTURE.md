# Arquitetura do Sistema e Glossário Técnico

Este documento explica **como o `thorvarium-ai` funciona por dentro**, **por que cada escolha arquitetural foi feita** e **o que significa cada termo técnico** usado no código.

---

## 1. Por que Thorvarium 2 é um Problema Difícil para IA?

Diferente de Xadrez ou Go, Thorvarium 2 combina quatro propriedades simultâneas que quebram algoritmos clássicos (como Alpha-Beta ou MCTS padrão):

1. **Movimentos Simultâneos:** os dois jogadores escolhem suas jogadas **ao mesmo tempo**, sem ver o que o adversário decidiu. Não existe "a melhor jogada determinística" — assim como em Pedra-Papel-Tesoura, jogar de forma previsível faz você ser punido. A solução ótima é um **Equilíbrio de Nash** (uma distribuição de probabilidades sobre jogadas).
2. **Espaço de Ação Contínuo e Combinatório (3 Naves):** em cada turno, você controla **3 naves** ao mesmo tempo, escolhendo para cada uma a posição destino `(x, y)`, o ponto de mira `(tx, ty)` e a arma (`arma1` ou `arma2`).
3. **Física Determinística em 24 Sub-Frames:** após os dois times enviarem as ordens, o turno é simulado em 24 passos intermediários com projéteis em movimento (Torpedo, Granada com área de explosão, Laser instantâneo, Triple Torpedo, EMP que paralisa, Escudo que reduz dano em 50%, Cloak que oculta a nave), asteroides (Cenário 1) e Buraco Negro com teleporte (Cenário 2).
4. **Informação Oculta (Cloak):** quando uma nave inimiga ativa invisibilidade, sua posição atual fica oculta (só se conhece a posição anterior).

---

## 2. Visão Geral em 3 Camadas

```mermaid
flowchart LR
    subgraph Engine["1. Simulador de Física Bit-Exato"]
        JS["JS Referência\n(engine/js/)"]
        CPP["C++17 + OpenMP\n(engine/native/)\n~50k turnos/s"]
        CUDA["CUDA GPU\n(gpu_pack/thorvarium_cuda.cu)\n~2,37M turnos/s"]
    end

    subgraph Brain["2. Redes Neurais"]
        NNUE["NNUE v7 (128 KB)\n~5 µs/eval\nTriagem rápida Stage 1"]
        THOR["ThorNet-v7 / v8 (859 KB)\n0,31 ms/eval AVX2\nPolítica AR + Valor"]
    end

    subgraph Search["3. Busca Super-Hybrid Nash (C++17)"]
        S1["Stage 1: Evolução Contínua\n+ NashCounter + CoordPolish\n(usa NNUE + Física C++)"]
        S2["Stage 2: Matriz K×M Exata\n+ ThorNet AVX2 + H=2\n+ Solver CFR+ Nash"]
    end

    CPP --> S1
    NNUE --> S1
    THOR --> S1
    S1 --> S2
    THOR --> S2
    CUDA -.->|"Self-Play GPU\n(Modal L40S)"| THOR
```

### Camada 1 — Motor de Física em 3 Versões (Paridade Bit-a-Bit)
- **JavaScript (`engine/js/`):** implementação de referência legível e usada na Arena oficial.
- **C++17 Nativo (`engine/native/thorvarium_native.cpp`):** compilado como addon nativo do Node.js (`thorvarium_native.node`). Usa pré-cálculo de caixas rotacionadas (AABB) e *early-exit* para rodar **~50.000 simulações de turno por segundo** em CPU mantendo paridade bit-a-bit contra o JS (validado em `npm test`).
- **CUDA GPU (`gpu_pack/thorvarium_cuda.cu`):** reescrita completa da mesma física para rodar milhares de partidas em paralelo na placa de vídeo (`~2,37M turnos/s` em T4/L40S) durante o treinamento por *Self-Play*.

### Camada 2 — Redes Neurais (Dois Velocistas Complementares)
- **`NNUE v7` (`models/nnue_v7.json`, `~5 µs`):** rede MLP minúscula (`80→128→64→1`) que avalia dezenas de milhares de estados por turno durante a triagem do Stage 1.
- **`ThorNet-v7` / `ThorNet-v8` (`engine/native/v7_net_cpp.hpp`, `0,31 ms`):** Entity Transformer de `220k–225k` parâmetros rodando em C++17 com instruções **AVX2 FMA** e processamento em lote das duas perspectivas (`forward_state_pair`). Gera **candidatos táticos multimodais** (coordenando as 3 naves) e avalia posições finais com precisão muito superior à NNUE.

### Camada 3 — Busca `Super-Hybrid Nash` (`engine/native/super_hybrid.hpp`)
Quando um agente como `thornet-v7-h2` tem `500 ms` para pensar em um turno, ele executa dois estágios:
1. **Stage 1 (Geração e Refinamento Contínuo — ~60% do tempo):**
   - Mistura sementes neurais amostradas do `ThorNet` com sementes táticas heurísticas.
   - Evolui a população de planos próprios continuamente via mutação/crossover, avaliando cada plano contra um pool de respostas do oponente (`opp_pool`) usando física C++ exata + `NNUE v7`.
   - Com **`flags=25`** (`SH_FLAG_AR_TURN2 | SH_FLAG_COORD_POLISH | SH_FLAG_NASH_COUNTER`), também evolui **contra-respostas do oponente contra nossa mistura de Nash (`NashCounter`)** e aplica **polimento fino nave-a-nave (`CoordPolish`)**.
2. **Stage 2 (Matriz de Payoff + Equilíbrio de Nash — ~40% do tempo):**
   - Pega os `top_k` (`10`) melhores planos diversos e simula todos os pares contra o `opp_pool`, avaliando cada folha com o `ThorNet` em AVX2 + refinamento seletivo de Turno 2 (`H=2`).
   - Resolve a matriz de payoffs com **CFR+ (Regret Matching+)** para encontrar a estratégia mista de Nash e sorteia o plano final a partir dessa distribuição.

---

## 3. Glossário de Termos Técnicos

| Termo | Explicação simples |
| :--- | :--- |
| **Equilíbrio de Nash** | Estratégia mista (probabilidades sobre jogadas) em que nenhum dos dois lados ganha vantagem se mudar de plano sozinho. Essencial em jogos simultâneos para não ser previsível. |
| **CFR+ / Regret Matching+** | Algoritmo iterativo rápido que calcula o Equilíbrio de Nash de uma matriz de payoffs `K×M` acumulando "arrependimentos" positivos de não ter escolhido jogadas melhores. |
| **Double Oracle / PSRO** | Algoritmo onde dois lados alternam adicionar sua "melhor resposta" contra a estratégia mista atual do adversário até convergir ao equilíbrio. |
| **RHEA** *(Rolling Horizon Evolutionary Algorithm)* | Busca evolutiva que muta e cruza sequências/planos de ação contínuos em tempo real dentro do orçamento de milissegundos do turno. |
| **NNUE** *(Efficiently Updatable Neural Network)* | Termo vindo do Stockfish para redes neurais compactas e ultrarrápidas em CPU (microssegundos) usadas como avaliador de folhas dentro da busca. |
| **Entity Transformer** | Rede neural com *Self-Attention* onde cada objeto do jogo (6 naves + 5 asteroides + 1 buraco negro = 12 tokens) "presta atenção" em todos os outros, aprendendo relações espaciais e táticas. |
| **Decodificação Autoregressiva (AR)** | Em vez de escolher as ações das 3 naves de forma independente, a rede decide a Nave 0, injeta essa decisão como contexto na Nave 1, e ambas na Nave 2 — permitindo foco de fogo e coordenação sem *overkill*. |
| **Mode-Averaging** | Falha clássica de redes contínuas unimodais em jogos simultâneos: se esquivar para cima e para baixo são igualmente bons (`50%/50%`), a média vetorial dos dois é **ficar parado** (péssimo!). Políticas **multimodais** (bins discretos com softmax) evitam isso. |
| **HL-Gauss (51 bins)** | Técnica que troca a previsão escalar de valor (`tanh` + MSE) por uma classificação em 51 faixas suavizadas por Gaussiana entre `[-1, +1]`. Melhora estabilidade e calibração do Value Head. |
| **Expert Iteration (EI)** | Ciclo estilo AlphaZero: usar a busca lenta e forte (ex.: `500 ms`) para gerar jogadas de alto Elo e treinar a rede rápida (`0,3 ms`) para imitar e superar essas jogadas. |
| **Behavior Cloning (BC)** | Fase inicial supervisionada onde a rede aprende a imitar partidas de um professor antes de começar o treinamento por reforço (RL / Self-Play). |
| **Bradley-Terry MLE & Glicko-2** | Métodos estatísticos usados na Arena para calcular o Elo exato (ancorado em `legacy-dificil = 1000`) e a margem de incerteza (`±2RD`) de todos os agentes em uma escada conectada. |
| **TPI** *(Thorvarium Protocol Interface)* | Protocolo via `stdin`/`stdout` JSON-Lines que permite plugar agentes escritos em qualquer linguagem (Python, Rust, Go, C++) na Arena. |
