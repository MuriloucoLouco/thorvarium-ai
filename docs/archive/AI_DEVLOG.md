# Diário de Engenharia & Decisões — Laboratório `thorvarium-ai`

> Registro cronológico das decisões arquiteturais, experimentos, surpresas empíricas e trade-offs de hardware na criação das IAs de **Thorvarium 2** (do zero, sem dataset humano prévio). Estruturado também como base narrativa para documentação pública e vídeo técnico.

---

## Visão Geral da Evolução

```mermaid
flowchart LR
    A["Ato 1: Fundação<br/>Arena 16T + Elo/Nash<br/>(Baselines ~1000 Elo)"] --> B["Ato 2: Busca & Evolução JS<br/>RHEA + ES + Loadout Coevo<br/>(~1350 Elo)"]
    B --> C["Ato 3: Motor C++17 (N-API)<br/>Double Oracle + NNUE v2<br/>(1532 Elo / +14x speed)"]
    C --> D["Ato 4: Poda Científica<br/>Arquivamento de tetos<br/>(evolved-nash 5ms ref)"]
    D --> E["Ato 5: Teste vs Humano<br/>Batalha de 26 turnos<br/>(3 pontos cegos reais)"]
    E --> F["Ato 6: Duas Trilhas<br/>Hardcore JS (<1ms) +<br/>NNUE v3 80-feat (CPU)"]
    F --> G["Próximo: Policy Network<br/>PyTorch + Busca C++<br/>(Estilo AlphaZero)"]
```

---

## Ato 1 — O Problema: Por que Thorvarium ≠ Xadrez?

Antes de escrever qualquer bot, mapeamos a estrutura matemática do motor de batalha (`BattleEngine` v2):

1. **Movimentos simultâneos (*we-go*):** diferente do xadrez (turnos alternados), os dois jogadores decidem ao mesmo tempo. Qualquer estratégia pura determinística é explorável — o conceito central aqui é **estratégia mista / Equilíbrio de Nash** (via *Regret Matching*).
2. **Espaço de ações híbrido (contínuo + discreto):** a cada turno, até 3 naves decidem destino contínuo `(x, y)`, ponto de mira `(tx, ty)` e arma `{0..8}`.
3. **Física determinística e horizonte curto:** 49 frames de movimento + 30 ticks pós-turno, com colisões AABB em *twips* (1/20 px) fiéis ao SWF original. Partidas duram ~6 a 11 turnos.
4. **Zero dataset humano (*tabula rasa*):** não havia histórico de partidas humanas para aprendizado supervisionado — toda inteligência precisou emergir de **busca sobre o simulador, evolução ou self-play**.
5. **Restrição dupla de hardware:**
   - **Estação de treino local:** CPU multi-core (8 cores / 16 threads, 31 GB RAM, sem GPU dedicada).
   - **Servidor de produção limitado:** container gratuito com `0.1 vCPU / 256 MB RAM` compartilhado com o servidor do jogo e o site.

### Decisão Arquitetural #1 — Arena Científica & Protocolo Poliglota (`TPI`)
- **Partidas espelhadas (*Paired / Mirrored Seeds*):** todo confronto joga pares trocando `equipe 1 ↔ equipe 2` com o mesmo cenário/seed, eliminando sorte de lado ou obstáculos.
- **Métricas complementares:** **Elo** (ancorado em `legacy-dificil = 1000`), **Glicko-2 (±2RD)** para intervalo de confiança, **Matriz de Winrate `N × N`** e **Meta-Nash (PSRO)** para detectar ciclos pedra-papel-tesoura.
- **Protocolo TPI (`stdin`/`stdout` JSON-Lines):** análogo ao UCI do xadrez, permite plugar agentes em JS, Python, Rust ou C++ na mesma Arena e conectá-los ao servidor real via ponte FFDK.

---

## Ato 2 — Primeiros Torneios e o Primeiro *Plot Twist*

Implementamos os 4 baselines originais (`random`, `legacy-facil`, `legacy-medio`, `legacy-dificil`) e os 3 motores de busca em JS puro (`nash-matrix`, `sm-mcts` com DUCT e `rhea` contínuo), além do primeiro otimizador evolutivo de pesos (`evolved-nash`).

### Descoberta Inesperada #1: O bot "Médio" vencia o "Difícil" (67%–75%)!
Ao rodar torneios reais na Arena, surgiu um bug clássico de design heurístico manual: **`legacy-medio` consistentemente derrotava `legacy-dificil`**. O diagnóstico no código revelou 3 causas:
1. O `medio` tinha composições ágeis com alto DPS de **Torpedo (300 dano)** e **Granada (200 AoE)**, enquanto o `dificil` usava naves lentas (`Model 5`, velocidade 120) que viravam alvo fácil;
2. O `dificil` aplicava uma mira adiantada agressiva demais (`lead = 25%–65%`), errando alvos que mudavam de direção a cada turno;
3. O `dificil` avançava demais e desperdiçava turnos ofensivos em `SHIELD` / `AUTODESTRUCT`.

*(Mais tarde, reescrevemos e calibramos os 3 níveis no código-fonte para garantir uma escada estritamente monotônica: `random 620 < facil 717 < medio 859 < dificil 1000`.)*

### Descoberta Empírica #2: Otimização contínua vence busca discreta
No primeiro torneio de 336 partidas em JS:
- **`rhea` (busca evolutiva contínua no turno):** **1411 Elo (91,1% winrate)** — dominou sem nenhum treino prévio porque otimizar `(x, y, tx, ty)` diretamente na física exata encontra ângulos que candidatos discretos (`nash-matrix`, `sm-mcts`) não enxergam.
- **`evolved-nash` (`(μ, λ)-ES` em 16 pesos):** ganhou **+105 a +216 Elo** sobre o `nash-matrix` padrão em ~100s de treino, exportando um arquivo JSON de apenas **739 bytes**.

---

## Ato 3 — Evolução de Meta, Neuroevolução e o Primeiro NNUE

Expandimos o laboratório com 4 novas peças:
1. **`rhea-nash`:** combinou otimização contínua (`rhea`) + Equilíbrio de Nash nos top-K planos.
2. **`loadout-coevo`:** algoritmo genético que co-evolui as frotas (3 modelos + 6 armas + cenário) e resolve o Equilíbrio de Nash entre os melhores loadouts.
3. **`neuro-es` (OpenAI-ES antitético):** rede neural compacta (`44→32→16→1`, 1.985 parâmetros, 15 KB) treinada do zero **sem backpropagation**. Em 63s saiu de 0% para empatar 50% com o `legacy-dificil` — validou o conceito, mas mostrou alta variância amostral.
4. **`nnue-search` (inspirado no Stockfish NNUE):** rede de avaliação (`44→48→24→1`, 25 KB) treinada via Adam sobre 3.386 posições de self-play com alvo híbrido (70% resultado final descontado + 30% avaliação tática).

**Resultado (440 partidas):** `rhea-nash` (1355 Elo, 54,9% Meta-Nash) e `nnue-search` (1311 Elo, 45,0% Meta-Nash) tomaram **99,9% do equilíbrio da liga**, derrotando o antigo `rhea` por **75% × 25%**.

---

## Ato 4 — A Quebra de Barreira: Motor Nativo C++17 & Poda Científica

### Decisão Arquitetural #2 — Portar a Física v2 para C++17 (N-API)
Em JS puro, a engine rodava a ~460 batalhas/s em 1 thread (~100–200 simulações por turno de 50ms). Em jogos de busca, velocidade de simulação se converte diretamente em Elo.
- Portamos toda a física v2 + avaliador + inferência neural NNUE inline para `engine/native/thorvarium_native.cpp` (binário de **90 KB** compilado com `g++ -O3 -march=native`).
- **Teste diferencial bit-a-bit:** **150/150 turnos aleatórios (todas as 8 armas + asteroides + buraco negro) com `0` divergências** entre C++ e JS, com **14,4× de aceleração por chamada** (e ~25×–30× dentro da busca sem atravessar fronteira JS/C++).
- Implementamos **Double Oracle Online em C++ (`rhea-do-native` e `nnue-v2-native`)**: durante o próprio turno, o bot co-evolui seus planos contínuos **e** as melhores contra-respostas contínuas do oponente antes de resolver o Nash.

**Salto imediato (624 partidas, 13 agentes):**
- **`rhea-do-native`:** **1532 Elo** (93,2% winrate, 87-5-4, **99,7% Meta-Nash**, média de apenas 6,13 rounds por vitória).
- **`nnue-v2-native`:** **1508 Elo** (91,1% winrate, 86-3-7, modelo de 37 KB).
- Ambos fizeram **100%** contra os antigos campeões em JS!

### Decisão Arquitetural #3 — Poda Científica (`agents/archive/`)
Testamos se as abordagens antigas conseguiriam acompanhar os campeões recebendo o mesmo motor C++17:
- **`evolved-nash` (C++ `evalMatrix` `12×10`):** saltou de 1204 para **1403 Elo em apenas 5,2 ms/turno** → **Mantido** como referência ultrarrápida.
- **`sm-mcts` (C++ até 3.000 simulações/turno):** subiu para 1368 Elo, mas gastou **41,5 ms/turno** (mais lento e mais fraco que `evolved-nash` e -206 Elo abaixo de `rhea-do-native`) → **Bateu no teto (Arquivado)**.
- **`neuro-es` (OpenAI-ES puro):** estagnou em ~1084 Elo → **Bateu no teto (Arquivado)**.
- Todos os códigos antigos foram preservados em `agents/archive/` para histórico e reprodutibilidade.

---

## Ato 5 — O Teste de Fogo: Humano vs IA Ao Vivo

Conectamos os dois campeões C++ (`rhea-do-native` e `nnue-v2-native`) ao servidor remoto **via proxy WebSocket (`/ws`)**, rodando 100% na CPU local sem alterar uma linha do servidor nem consumir recursos do container de produção.

### O que uma única batalha humana de 26 turnos (9 min 17s) revelou
O bot `[AI]NNUEv2` começou forte: executou foco coordenado perfeito (abateu o tanque inimigo em 4 turnos), cravou um Escudo no turno exato de um disparo de Laser e abriu vantagem de **2 naves contra 1**. Mesmo assim, o jogador humano virou o jogo no 1v2 e venceu no turno 26 (dano total quase empatado: 2.450 × 2.400).

A análise turno a turno do replay expôs **3 pontos cegos que milhares de partidas bot-vs-bot não haviam revelado**:
1. **Miopia de 1 turno (`0` usos de EMP em 26 turnos):** a nave rápida do bot era mais veloz que a última nave humana, mas como a busca olhava apenas 1 turno à frente, nunca enxergou *"aproximar no turno $t$ para travar com EMP no turno $t+1$"*.
2. **Viés de loadout contra humanos com Laser:** a frota evoluída do bot tinha só 2.000 HP (com `Model 1` de 400 HP) porque bots raramente usavam Laser; contra uma frota humana de 2.800 HP com 3× Laser, a nave frágil derreteu.
3. **Modelo de oponente viciado em bots:** o bot acertou apenas **14,6% dos torpedos (6/41)** contra o *kiting* imprevisível de um humano, enquanto o humano acertou **40,0% (6/15)**.

### Descoberta Extra — O Vazamento de Aleatoriedade do Buraco Negro
Ao re-evoluir os loadouts contra frotas pesadas de Laser, notamos que **53% dos loadouts evoluídos escolheram `cenario: 2` (Buraco Negro)** — cujo teleporte aleatório adicionava ruído, prejudicava busca de 2 turnos (`H=2`) e permitia que bots fracos roubassem vitórias na sorte. Restringir a co-evolução a cenários determinísticos (`0` e `1`) corrigiu imediatamente a estabilidade dos torneios.

---

## Ato 6 — Separação em Duas Trilhas de Hardware

Definimos uma divisão estratégica clara para o restante do projeto:

### Trilha A — Produção Leve (`0.1 vCPU / 256 MB`): Modo `hardcore` em JS Puro e Legível
- **Princípio:** no servidor de produção, a IA deve ser **100% código JS legível, auditável e ultraleve** (`< 1 ms/turno`, `< 2 MB RAM`), sem runtimes pesados.
- **Método (Destilação Simbólica de Política):** observamos decisões do campeão C++ (`distill_hardcore.js`) e refinamos os 9 parâmetros simbólicos legíveis via evolução (`tune_hardcore.js`), gerando `agents/baselines/hardcore_ai.js`.
- **Resultado inicial (`0,62 ms/turno`):** já derrotou todos os bots legacy no confronto direto (`54%` vs novo `legacy-dificil`, `58%` vs `legacy-medio`, `92%` vs `legacy-facil`).

### Trilha B — Estação CPU Local (16 threads, 31 GB RAM): Máximo Elo Antes de GPU
- **NNUE v3 (80 features geométricas/táticas → `96 → 48 → 1`, 90 KB):** expandimos de 44 para 80 features (armas equipadas, distâncias par-a-par, espalhamento anti-AoE, alcance de EMP, vantagem de velocidade) e treinamos em **1.200 jogos / 28.248 posições**. A acurácia de sinal em validação saltou de `73,7%` para **`81,3%`** (`val_mse = 0.1729`).
- **Comparação `H=1` vs `H=2` (792 partidas Rapid `150 ms`):**
  - `nnue-v2-native` (`H=1` + NNUE inline C++): **99,7% do Meta-Nash** (63% vs `rhea-do-native`, 96% vs novo `legacy-dificil`).
  - `nnue-v3-native` (`H=1` + 80 features) bateu `nnue-v3-h2` (`H=2`) por **71% × 29%** — mostrando que gastar metade do orçamento numa continuação heurística fixa no turno 2 rende menos do que otimizar mais gerações com boa avaliação neural no turno 1.

---

## Ato 7 — Experimento PyTorch: Policy Network v1 → v2 → v3 (O Limite da Imitação)

Construímos a camada Python + PyTorch (`.venv` CPU-only) e coletamos **23.006 decisões de nave** de 400 partidas dos nossos campeões C++ para testar 3 gerações de **Policy Network** (tanto pura `< 5 ms` quanto como *prior* no `alphazero-native`):

1. **Policy v1 (Regressão Contínua `(dx, dy, tx, ty)`):**
   - **Problema clássico descoberto (*Mode-Averaging*):** como os campeões C++ jogam Equilíbrio de Nash misto (ora desviam para a esquerda, ora para a direita na mesma situação), a perda `SmoothL1` aprendeu a **média entre esquerda e direita = ficar parada** (`move_mae = 0,399`, `aim_mae ≈ 90 px`).
   - Resultado: `policy-pure` em 661 Elo; `alphazero-native` em 1121 Elo (`58,3%`).

2. **Policy v2 (Multimodal — 32 Bins Polares Softmax):**
   - Trocamos o movimento para classificação sobre **16 ângulos × 2 raios = 32 classes polares** (`CrossEntropyLoss`), preservando desvios multimodais nítidos (`move_top3 = 35,4%`, `weapon_acc = 86,4%`).
   - Resultado: **`alphazero-native` saltou +111 Elo (`58,3% → 68,3%` winrate)** em 1.092 jogos!

3. **Policy v3 (Target-Relative Aiming + 32 Bins Polares):**
   - Em vez de prever `(tx, ty)` no mapa inteiro (~90 px de erro), a rede escolhe qual dos 3 inimigos mirar (`tgt_acc = 64,4%`) + um ajuste fino relativo (`±80 px`).
   - O erro médio de mira caiu quase **3× (de ~90 px para 33,1 px)**, elevando a winrate esperada do `alphazero-native` contra o Meta-Nash de **16,7% para 42,3%** (`69,2%` de winrate geral, `46%` contra `nnue-v2-native` e `nnue-v3-h2`).

### Conclusão Científica — Quando vale ir para GPU?
- **Por que `policy-pure` (imitação pura sem busca) parou em ~650–700 Elo:** mesmo com 33 px de erro de mira, a hitbox da nave tem apenas **~26 px** e a rede decide cada nave isoladamente (sem simular colisões conjuntas nem trajetória exata de torpedos).
- **Equilíbrio atual da liga (1.092 partidas Rapid `150 ms`):** `nnue-v2-native` (**44,2%**), `rhea-do-native` (**28,3%**) e `nnue-v3-h2` (**27,4%**, vencendo `rhea-do-native` por **71% × 29%**) dividem 99,9% do Meta-Nash.
- **Próximo salto (fronteira de GPU / RL real — infraestrutura já pronta e validada):**
  - **OpenMP multi-thread no C++17:** `#pragma omp parallel for` em `runDoubleOracle` atingiu **49.112 simulações/s em 8 threads** (3× mais rápido por turno).
  - **NNUE v3 escalado (1.500 jogos / 34.040 posições, 80 features):** `nnue-v3-native` assumiu o **#1 absoluto (1393 Elo, 79,6% winrate, 99,8% Meta-Nash)** vencendo todos os outros 13 agentes no confronto direto (`65%` vs `rhea-do-native`, `60%` vs `nnue-v2-native`, `60%` vs `alphazero-native`).
  - **Modo `hardcore` (JS puro legível para Northflank):** com frotas ágeis + mini-avaliação `4×2` (8 simulações/turno, `~3 ms` em 1 thread), saltou **+354 Elo (para 1247 Elo)**, fazendo **100% contra `legacy-dificil`**, **85% contra `legacy-medio`** e **80% contra `evolved-nash`**, já integrado em `thorvarium/src/bots/ai.js`.
  - **PPO Entity Self-Attention vetorizado (`8 envs` paralelos + currículo automático):** rodou **40.960 passos em 51s** na CPU (~800 steps/s), dominou `legacy-facil` (74%) em 10s e já bateu 46,9% contra `legacy-medio`.

---

## Ato 8 — Batalhas Humano vs IA v2, o Bug Histórico de 2005 e o Counter `3× Model 5`

Conectamos o campeão `[AI]NNUEv3` (4 threads OpenMP, 150 ms/turno) diretamente ao servidor online via WebSocket (`wss://.../ws`) sem modificar o servidor remoto e jogamos 3 batalhas consecutivas no **Cenário 1 (Asteroides)**:

| Batalha | Vencedor | Rodadas | Frota Humana (HP) | Frota do Bot (HP) | Destaque |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **#9** | `[AI]NNUEv3` | 13 | `M5 + 2×M3` (2.800) | `M5 + 2×M3` (2.800) | Em HP igual, o bot dominou (**2.800 × 800** de dano; 45,5% em torpedos) |
| **#10** | Humano | 12 | `3× M5` (3.600) | `M5 + 2×M3` (2.800) | Spam de **27 granadas** (10 acertos = 37%) sobre os asteroides; encerramento antecipado pelo bug do SWF |
| **#11** | Humano | 14 | `3× M5` (3.600) | `M5 + 2×M3` (2.800) | **29 granadas** puras (10 acertos = 34,5%); torpedos do bot bloqueados nas pedras |

### Descobertas críticas do replay
1. **O bug autêntico do SWF de 2005 (Batalha #10):** no Round 12 da Batalha #10, a última nave do bot (`S6`) ainda estava **viva com 200 HP**, mas o jogo encerrou como vitória da Equipe 1. Isso ocorre porque em `thorvarium2.swf` (`frame_145`, `checaGameOver()`), o loop de naves mortas da Equipe 2 conta `i = 3..6` (incluindo a nave `S3` da Equipe 1!) — bug fielmente preservado nas nossas engines JS e C++.
2. **Os 3 pontos cegos expostos pelo counter `3× Model 5`:**
   - **Cegueira ao meta Tank + Granada:** o `evolved_loadouts.json` nunca havia enfrentado `3× Model 5 (3.600 HP)` spammando granada no Cenário 1.
   - **Linha de tiro de torpedo:** o gerador de candidatos checava asteroides a partir do destino `(dest.x, dest.y)` em vez da posição inicial `(ship.x, ship.y)` onde o torpedo realmente nasce no Flash.
   - **Zero uso de EMP:** mesmo contra 3 naves `Model 5` lentas (`speed=120`), o bot disparou **0 EMPs** nas 3 partidas porque o arquétipo de rush ultrapassava o alvo.

### Correções aplicadas e validação
- Corrigimos a checagem de asteroide de torpedo em `(ship.x, ship.y)`, adicionamos arquétipo dedicado de `emp_rush` e esquiva lateral anti-granada em `agents/search/tactical_eval.js` e no rollout H=2 de `engine/native/thorvarium_native.cpp`.
- Adicionamos `3× Model 5 (LASER + GRENADE)` (Cenários 0 e 1) no Hall of Fame de `agents/evolution/loadout_coevo.js` e forçamos 25% das partidas do treinamento do NNUE (`agents/hybrid/nnue_v3_worker.js`) contra essa composição (800 jogos, 21.510 amostras, `val_mse=0.16064`, `sign_acc=79,8%`).
- **Resultado no teste direto contra `3× Model 5` em Asteroides (16 jogos @ 80 ms):** `nnue-v3-native` passou a vencer **13W–0D–3L (81,3%)**, usando 91 granadas, 107 torpedos limpos e 2 EMPs.

---

## Ato 9 — Motor C++17 para Python (`98k steps/s`) e Pacote GPU (`gpu_pack/`) Auditado

Para viabilizar treinos longos de RL em GPU NVIDIA (ex.: RTX 4060 / 5060) sem o gargalo de IPC/JSONL entre Python e Node.js:
- **Biblioteca nativa `libthorvarium_py.so` (`engine/native/thorvarium_py.cpp`):** porta a física v2 bit-exata + ambiente vetorizado OpenMP diretamente para Python via `ctypes`, atingindo **~98.472 steps/s** (64 envs, 8 threads) — mais de **100×** mais rápido que o loop via IPC.
- **Arquitetura `ThorvariumAlphaStarNet` (`gpu_pack/model.py`, 423k parâmetros):** Transformer Entity Self-Attention de 3 camadas (`d_model=128, n_heads=4`) sobre 12 tokens de entidade `[12, 16]` com `slot_emb` aprendível e suporte a CUDA `bfloat16`/`float16` AMP.
- **Auditoria e 5 correções críticas antes do treino em GPU:**
  1. **GAE Bootstrap:** corrigido o último passo `T-1` para usar `V(s_T)` em vez de `0`.
  2. **Máscara de naves próprias mortas:** `log_prob` e `entropy` multiplicados por `own_alive` (zero ruído de gradiente após mortes).
  3. **Máscara de inimigos mortos + `fp32` Categorical:** impede probabilidade em alvos mortos (`-1e4`, seguro em `fp16`) e estabiliza softmax sob AMP.
  4. **Eliminação de `W_NONE`:** `wep_head` reduzida para 2 saídas (`arma1` / `arma2`), removendo 33% de exploração desperdiçada.
  5. **Currículo em 4 estágios + telemetria:** `facil → medio → dificil → meta_m5_mix` (incluindo `3× Model 5`) com log de `kl` e `entropy` em `gpu_pack/training_metrics.csv`.
- **Smoke test real na CPU (15 updates / 15.360 steps em 23,9s):** winrate subiu de `35,8% → 44,8% → 51,6% → 54,5%` com `kl ≈ 0,03–0,04` e zero NaNs; `gpu_pack/preflight_check.py` validou ciclo completo de treino + checkpoint + `--resume`.

---

## Ato 10 — O Primeiro Treino em GPU (1,18M Jogos, Geração 151) e o Salto para 1628 Elo / 1805 Glicko-2

Antes do treino em GPU, elevamos o `gpu_pack/` para **v2** removendo os dois tetos artificiais:
1. **9 modos de mira preditiva (`aim_head`):** mira direta, 3 níveis de *velocity lead* (`0.25x / 0.55x / 0.90x`), 4 desvios perpendiculares anti-strafe (`±45 px / ±95 px`) e anti-kite (`-45 px`), 100% simétricos entre Equipe 1 e Equipe 2.
2. **Estágio 4 — Liga de Self-Play Real (`selfplay_league`):** adicionamos `vec_get_opp_obs` e `vec_step_selfplay` em `thorvarium_py.cpp`, permitindo que a rede enfrente até 12 snapshots congelados dela mesma (70% recentes / 30% históricos).

### Execução de 45 minutos em GPU NVIDIA CUDA
- **Volume:** **3.392 updates**, **13.893.632 passos**, **1.187.215 partidas completas** (`5.144 steps/s` sustentados).
- **Progressão do currículo:** `facil` (14,7s) → `medio` (33,3s) → `dificil` (35,5s) → `meta_m5_mix` (36,3s) → **44,4 minutos de Self-Play puro**, subindo até a **Geração 151 (`g151`)**!
- **Exportação zero-Python (`agents/rl/export_alphastar.py` + `agents/rl/alphastar_net.js`):** exportamos os 424.239 parâmetros para `models/alphastar_v1.bin` (**1,62 MB**) rodando em JS puro (`Float32Array`, **~8 ms/forward**, paridade `< 3×10⁻⁶` contra PyTorch, zero GPU em runtime).

### Torneio Oficial na Arena (336 partidas | 100 ms/turno | 16 threads)

| # | Agente | Elo | Glicko-2 (±2RD) | Nash% | V-E-D | Winrate |
| :-: | :--- | ---: | ---: | ---: | :---: | ---: |
| **1** | **`alphastar-search`** | **1628** | **1805 ± 132** | **99,9%** | **86-2-8** | **90,6%** |
| **2** | **`alphastar-pure`** | **1475** | **1560 ± 118** | 0,0% | **69-3-24** | **73,4%** |
| 3 | `hardcore` | 1353 | 1379 ± 112 | 0,0% | 52-6-38 | 57,3% |
| 4 | `rhea-do-native` | 1242 | 1215 ± 112 | 0,0% | 36-8-52 | 41,7% |
| 5 | `nnue-v3-native` | 1227 | 1192 ± 112 | 0,0% | 34-8-54 | 39,6% |
| 6 | `evolved-nash` | 1200 | 1153 ± 114 | 0,0% | 29-11-56 | 35,9% |
| 7 | `legacy-dificil` | 1000 | 839 ± 128 | 0,0% | 9-4-83 | 11,5% |

- **`alphastar-pure` (zero busca, ~8 ms em 1 thread):** saltou **+814 Elo** sobre a imitação supervisionada (`policy-pure` 661 → **1475 Elo**), fazendo **100%** vs `legacy-dificil`, **100%** vs `rhea-do-native`, **97%** vs `evolved-nash` e **88%** vs `nnue-v3-native`.
- **`alphastar-search` (Transformer Self-Play + C++17 Double Oracle + NNUE v3):** **#1 absoluto com 99,9% do Meta-Nash**, **90,6% de winrate geral** (`100%` vs `legacy-dificil`, `100%` vs `alphastar-pure`, `88%` vs `nnue-v3-native`, `84%` vs `rhea-do-native`, `75%` vs `hardcore`) e **1805 de Glicko-2**!

---

## Ato 11 — Transformer C++17 AVX2 (`0,28 ms`), Mini-Nash H=2 e a Quebra da Barreira dos 2000+ Elo (`alphastar-deep`)

Após o `[AI]AlphaStar` (`alphastar-search`) vencer o desafio humano ao vivo por **3–0 em 9 rounds** (3000 vs 1600 de dano total, sem perder nenhuma nave na Batalha #12), atacamos os três gargalos restantes na CPU:

1. **Port do Transformer `ThorvariumAlphaStarNet v2` (424k params) para C++17 com SIMD/AVX2 (`engine/native/alphastar_cpp.hpp`):**
   - Loop invertido em `linear_rows` (mantendo pesos quentes na cache L1/L2) + *skip* de tokens de padding.
   - Latência caiu de `15,3 ms` (JS) para **`0,28 ms/forward`** (**54× mais rápido**, erro máximo `3,3e-6` vs PyTorch). `alphastar-pure` passou a rodar em **`1,28 ms/turno`**.
2. **Equilíbrio de Nash de Loadouts (`agents/evolution/solve_nash_loadouts.js`):**
   - Com o Transformer rodando a `0,28 ms`, disputamos 720 partidas completas em 4,77s entre 10 frotas candidatas.
   - O Nash convergiu para **47,2% `S1_3xM4_TorpGren`**, **30,3% `S0_3xM4_TorpGren`** e **22,3% `S0_EMP_M234`** (frotas lentas `3× M5` perderam para a mira preditiva + esquiva da AlphaStar).
   - Só a troca do `models/evolved_loadouts.json` impulsionou `nnue-v3-native` em **+91 Elo** (`1227 → 1318`) e `rhea-do-native` em **+58 Elo** (`1242 → 1300`).
3. **Agente `alphastar-h2` e Modo Deep Think (`alphastar-deep`):**
   - **Ablação científica:** misturar o Value Head `V(s)` com peso alto no Turno 1 (`0.65`) diluía o sinal exato de dano físico do Turno 1 (`29,2%` vs `alphastar-search`). O padrão AlphaZero correto — manter o Turno 1 nítido, simular o **Turno 2 com a própria Policy da AlphaStar jogando pelos dois lados** e aplicar `V(s)` antissimétrico na **folha (`sim2`)** — inverteu para **60,0% (`16V–4E–10D`)** no A/B de 100 ms e assumiu o **#1 na Arena de 336 jogos (`1644 Elo` / `1807 ± 138 Glicko-2`, `87,5%` winrate)**.
   - **Escalonamento *anytime* + Mini-Nash `2×2` / `3×3` no Turno 2 (`scripts/bench_alphastar_scaling.js`, 4 threads):**

| Configuração | Placar vs `alphastar-h2 @ 100ms` | Winrate | Tempo real/turno | Ganho de Elo | Elo estimado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `alphastar-h2 @ 500ms` *(2×2 mini-Nash T2)* | **15V–1E–4D** | **77,5%** | `337 ms` | **+215 Elo** | **~1859 Elo** *(~2022 Glicko-2)* |
| **`alphastar-deep @ 2000ms`** *(3×3 mini-Nash T2)* | **16V–0E–0D** | **100,0%** | **`1307 ms` (1,3s)** | **+350 a +550 Elo** | **~2000 – 2190 Elo** *(~2160 – 2350 Glicko-2)* |

A barreira dos **2000+ Elo** foi ultrapassada rodando **100% em CPU** em ~1,3s/turno (tempo praticamente imperceptível em partidas online contra humanos).

---

## Ato 12 — Grand Benchmark (47–1–0 / 2055 Glicko-2), Escada até 20s, Destilação `NNUE v4` e `gpu_pack v3`

1. **Grand Benchmark Oficial (216 partidas, 9 agentes, `100 ms` até `2000 ms`, `scripts/bench_grand_elo.js`):**
   - **`#1` `alphastar-deep-2000ms`:** **invicto `47V–1E–0D` (99,0% winrate, 99,9% Nash)**, **2055 ± 194 Glicko-2** (**1764 Elo** comprimido), **100% (6–0)** contra todos os bots de 100 ms e **92%** contra `alphastar-h2-500ms`.
2. **Escada Anytime sem teto (`2s → 5s → 10s → 20s`, `scripts/bench_deep_ladder.js`):**
   - Removemos o teto de 36 ondas em `thorvarium_native.cpp` e adicionamos `4×4` mini-Nash no Turno 2 + lookahead `H=3`.
   - `10s vs 5s` (**68,8%**, +137 Elo) e `20s vs 10s` (**68,8%**, +137 Elo, ~**2285 Glicko-2**; taxa de empates subindo para 37,5% perto do equilíbrio de Nash).
   - O experimento revelou que ativar `H=3` cedo demais (`4s`) truncava células em `5s` (`43,8%` vs `2s`). Subindo o limiar de `H=3` para **`>= 7,5s`** + Double Oracle ponderado por Nash + `NNUE v4`, **`5s vs 2s` saltou para 81,3% (`6V–1E–1D`, ~+255 Elo)**!
3. **Destilação `NNUE v4` (`agents/hybrid/nnue_v4_distill.js` → `models/nnue_v4.json`):**
   - Coletamos **49.114 estados** de 2.400 partidas da AlphaStar em 18,6s e destilamos o `V(s)` antissimétrico + resultado final numa MLP `80→128→64→1` (`18.689` params, `val_mse=0.1048`, `sign_acc=78,8%`, **~5 µs/eval** em C++).
   - Validação A/B (100 ms, 24 jogos): **`nnue-v4-native` 58,3% vs `nnue-v3-native`** e **`alphastar-h2 (v4)` 54,2% vs `alphastar-h2 (v3)`**.
4. **`gpu_pack v3` pronto para a próxima janela de GPU:**
   - **Token 11 (Buraco Negro — Cenário 2)** + **20 features temporais** (`prev_dx`, `prev_dy`, `last_arma`, `hp_delta`) + **64 bins polares** (4 raios × 16 ângulos) + **`ThorvariumAlphaStarNet v3`** (`d=160, 4 layers, 870.639 params`) + **Liga Main Agent + Exploiter** em `gpu_pack/train_gpu_league.py`.
   - 5/5 checks do `preflight_check.py` + teste de ciclo Stage 4/Exploiter validados na CPU.

---

## Ato 13 — `AlphaStar v3` (25M steps / `g301`), Bradley-Terry Convergido, `NNUE v5`, AVX2 4× FMA (`0,29 ms`) e `gpu_pack v4`

1. **Treino GPU do `AlphaStar v3` (107,6 min, 25,08 milhões de passos, `selfplay_g301`, 5 Exploiters descobertos):**
   - Exportado para `models/alphastar_v3.bin` (`3,32 MB`, 870.639 floats) + inferência unificada `v2`/`v3` em `alphastar_cpp.hpp` e `alphastar_net.js` (paridade `< 10⁻⁶`).
   - **Avaliação em escada conectada (`scripts/bench_v3_eval.js`, 436 partidas):** vitória **5/5** do `v3` sobre o `v2` — **Rede Pura `57,8%`** (`+54 Elo`), **100 ms `52,5%`** (`+17`), **Buraco Negro / Cen. 2 `56,7%`** (`+47`), **Deep `2s` `65,0%`** (`+108`), **Deep `10s H=3` `68,8%`** (`+137`).
   - **Experimento Davi vs Golias:** `AlphaStar v3` (`1s`) com `3× M1` (`1200 HP`, só `Laser + PEM`) contra `3× M5` (`3600 HP`, `Torpedo + Granada`): **`11–1–0` (`95,8%`)** vs `legacy-dificil` e **`9–2–1` (`83,3%`)** vs `hardcore`, descobrindo sozinho a estratégia emergente de *kiting* + incapacitação permanente de tanques via PEM.
2. **Correção do Solver de Elo (`arena/rating.js`):**
   - Substituímos o gradiente antigo de `40` passos (que comprimia escadas longas) por **Bradley-Terry MLE via Newton diagonal amortecido** (até 600 iterações) com suavização de Laplace por par jogado (`0,5` empate virtual).
   - Na régua convergida (âncora `legacy-dificil = 1000`), `as-v3-deep-10000ms` chegou a **`2509 Elo` (`2572 ± 332` Glicko-2)**.
3. **Otimizações de CPU pós-v3 (Fase A — Ablação Científica):**
   - **Destilação `NNUE v5` (`agents/hybrid/nnue_v5_distill.js` → `models/nnue_v5.json`):** 63.900 estados de 3.000 jogos do `v3` nos 3 cenários (`val_mse = 0.10405`) → **`61,7%` (`+83 Elo`)** sobre `nnue-v4-native`!
   - **Sequential Halving no Stage 2 + Endgame `H=3`/`H=4` (`thorvarium_native.cpp`) + Classificador de Regime (`agents/search/regime_classifier.js`):** poda ~45% das linhas dominadas antes do lookahead profundo, destrava `H=3`/`H=4` em finais `<= 2v2` e ajusta pesos/tempo por regime (`58,3%`, `+58 Elo` em `500 ms`; `62,5%`, `+89 Elo` em `100 ms` junto com `NNUE v5`).
   - *Ablação negativa honesta:* `piKL-Hedge` (`52,1%`) e `OnlineOpponentModel` (`35,4%` em `100 ms` por diluir colunas do Stage 2) foram mantidos apenas como *opt-in* (`false` por padrão).
   - **Tiling 4× FMA AVX2 + tanh-GELU rápido em `alphastar_cpp.hpp`:** latência do Transformer `v3` (870k params) caiu de **`0,474 ms` → `0,292 ms/eval`** (**+62% mais rápido**, igualando a velocidade do antigo `v2` de 424k params!).
   - **Escada definitiva de alta precisão (360 partidas, `±108–154` Glicko-2, `scripts/bench_accurate_ladder.js`):**
     - `legacy-dificil` (`1000`) → `hardcore` (`1490`) → `v3-pure` (`1726`) → `nnue-v5` (`1749`) → **`v3-100ms` (`2071`)** → **`v3-500ms` (`2246`, `73,8%` vs `100 ms`)** → **`v3-2000ms` (`2384 Elo` / `2445 ± 118` Glicko-2, `71,9%` vs `500 ms`, `87,5%` vs `100 ms`)** → `v3-5000ms-H3` (`2389`, `53,6%` vs `2s` — provando que `H=3` greedy já encosta no platô de retorno do `v3` em `2s`!).
4. **Runtime `AlphaStar v4` (Coordenação Autoregressiva `ship 0→1→2`) + 1º Benchmark GPU (`18,96M` steps, `g223`):**
   - Implementada inferência completa `v4` em `alphastar_cpp.hpp` (`0,301 ms/eval`, apenas `+0,009 ms` sobre `v3`), `alphastar_net.js` (paridade `4,17e-7` vs PyTorch) e `scripts/bench_v4_eval.js`.
   - **Avaliação `v4` (`18,96M` steps) vs `v3` (`25,08M` steps) em 428 partidas (`results/bench_v4_eval.md`):** `v4` venceu no **Buraco Negro (`57,1%`, `+50 Elo`)** e reduziu o MSE da Value Head (`0,7843` vs `0,8162`), mas com 25% menos steps ficou ligeiramente atrás no placar geral (`46,7%` pura, `43,8%` `100 ms`, `45,3%` `500 ms`, `41,7%` `2000 ms`). Ajustando `as_value_blend` para `0,22` (compensando `mean|V|` +24,5% maior), empatou em `100 ms` (`51,6%`, 32g).
   - **Decisão:** mantivemos `v3` como padrão até o `v4` receber `--resume` na GPU até `35–40M` steps.

---

## Ato 14 — Batch Duplo AVX2 (`+45%` Stage 2), CFR+/RM+, `AlphaStar v5` (`+313` a `+458 Elo` pura!) e `NNUE v7`

1. **Otimizações de CPU e Quebra do Platô `5000 ms H=3` (`c4ead70`):**
   - **Batch Duplo (`forward_state_pair`) + Kernel AVX2 2×4 FMA explícito** em `engine/native/alphastar_cpp.hpp`: compacta apenas tokens ativos das duas perspectivas `(team, enemy_team)` no mesmo passe, reutilizando os `3,35 MB` de pesos na cache L2/L3 — **`+24,5%`** no forward isolado (`0,353 → 0,283 ms`) e **`+44,7%`** no Stage 2 (`204 → 142 ms` para 544 evals neurais).
   - **CFR+ / Regret Matching+ + Calibração `H=1→H=2` por coluna (`col_delta`) em `≥ 350 ms`:** corrigiu a ilusão de horizonte do *Sequential Halving* sem amputar linhas diversas do equilíbrio misto — **`+43 Elo`** (`146V–27E–111D`, `56,2%`) em `284` partidas A/B de `500 ms`.
   - **Alinhamento do centro da hitbox do Buraco Negro (`bh_aabb`):** corrigiu deslocamento de `34 px` em `encode_obs` → **`+23 Elo`** pura (`300g`) e **`+49 Elo`** (`57,0%`, `200g`) em busca no Cenário 2.
   - **Expansão `H=3` seletiva no suporte ativo do Mini-Nash de Turno 2 (`rp·cp ≥ 0,12`):** cortou ~65% dos forwards `H=3` e quebrou o platô de `5s` (`53,6% → 62,5%` reprodutível sobre `2s`, elevando o topo para **`~2594 Elo`** / `2667 ± 160` Glicko-2 na régua unificada!).
2. **Ciclo CPU→GPU *Expert Iteration* (`gpu_pack v5`) e Salto Histórico do `AlphaStar v5` (`fade650`):**
   - Corrigimos a hitbox do Buraco Negro (`[+4, +64]`), ampliamos para `10` loadouts diversificados + tie-breaker por HP em `engine/native/thorvarium_py.cpp`, adicionamos Cosine LR e coletamos em CPU **`15.930` transições reais da busca `H=2 @ 360 ms`** (`agents/rl/collect_search_expert.js` → `gpu_pack/expert_search_buffer.npz`, `1,25 MB`).
   - Retomando o checkpoint `v4` (`18,96M → 42,11M` steps, `selfplay_g495`, `8` exploiters, `exp_loss 3,22 → 2,08`), o **`AlphaStar v5`** (`models/alphastar_v5.bin`, `3,35 MB`, `use_coord: true`) demoliu o `v3` no confronto direto (`results/bench_v5_eval.md`, `428` partidas):
     - **Rede Pura (`0,9 ms` sem busca!):** **`111–2–7` (`93,3%`, `+458 Elo`!)** sobre `v3-pure` e **`81,3%` (`+255 Elo`)** sobre `nnue-v6-100ms`!
     - **Busca `100 ms`:** **`58,8%` (`+61 Elo`)** | **Buraco Negro `100 ms`:** **`53,6%` (`+25 Elo`)** | **Busca `500 ms`:** **`62,5%` (`+89 Elo`)**.
   - Promovido para **modelo padrão** em `agents/rl/alphastar_net.js`.
3. **Destilação `NNUE v7` a partir do `v5` (`bf59cca`):**
   - `agents/hybrid/nnue_v7_distill.js` (`80→128→64→1`, `52.914` amostras do `v5`, `val_mse = 0,0910`, `sign_acc = 80,91%`) ganhou **`+44 Elo` em `100 ms`** (`63–9–48`) e **`+55 Elo` em `500 ms`** (`35–4–25`) dentro do `alphastar-h2 (v5)` (`+48 Elo` combinado em `184` jogos), tornando-se a NNUE padrão do Stage 1.
4. **Ranking Unificado de Alta Precisão (`1.092` partidas conectadas, `±66–100` Glicko-2):**
   - `legacy-dificil` (`1000`) → `hardcore` (`1507`) → `v3-pure` (`1727`) → `nnue-v6` (`1762`) → **`v5-pure` (`2040 Elo` em `0,9 ms`!)** → `v3-100ms` (`2128`) → **`v5-100ms` (`2170`)** → `500 ms` (`~2321–2338`) → `2000 ms` (`~2496–2504`) → **`5000 ms H=3` (`~2574–2594 Elo` / `~2642–2667` Glicko-2)**.

## Ato 15 — `AlphaZero v6` (`ThorvariumV6Net` C++ AVX2), Treino em Kaggle/Modal, Busca `H=2` Seletiva e Lições de Calibração

1. **Motor C++17 AVX2 nativo `V6NetCPP` (`engine/native/v6_net_cpp.hpp`):**
   - Implementa a arquitetura completa `ThorvariumV6Net` (`Pre-RMSNorm` + `SwiGLU` + `HL-Gauss 51 bins` + coordenação autoregressiva + crítico bilinear `Q(s, a1, a2)`) direto dos `.bin`/`.json`, com paridade exata contra PyTorch (`value_diff = 2,98e-08`, `q_mat_diff = 1,79e-07`, `scripts/verify_v6_parity.py`).
   - `super_hybrid.hpp` foi generalizado via templates (`NetT, Net2T`) para suportar tanto `AlphaStarNetCPP` quanto `V6NetCPP`, além de um modo **Dual-Brain** (`alphazero-v6-dual`: seeds da raiz por um modelo + busca rápida na árvore por outro).
2. **Primeira sessão Kaggle GPU (6h, `3,93M` env steps / `62,9M` buscas Nash 1-ply `4×4`):**
   - Com **10,7× menos env steps** que o `v5` (`42,11M`), `v6-pure` empatou estatisticamente com `v5-pure` (`59W-9D-52L`, `52,9%`, `+20 ± 63 Elo` em 120 jogos), atingindo `98,4%` vs Difícil.
   - Na busca de `500 ms`, porém, o `v6-super` perdeu/empatou (`-23` vs `super-hybrid-v6`, `-76` vs `alphastar-h2` em 60 jogos) por ser **6,3× mais lento na CPU** (`1,041 ms/eval` vs `0,165 ms/eval` da `v5`), e `v6-qsearch (8×8)` sem física perdeu (`-98 ± 66`).
3. **Evolução `H=2` Seletiva + Destilação GPU (`gpu_pack/distill_v6_fast.py`) + Auditoria Modal (`L40S`):**
   - Adicionamos `vec_eval_pairs_h2` em C++ OpenMP (`engine/native/thorvarium_py.cpp`), reward shaping de HP reduzido 4× (priorizando vitória/derrota em vez de troca de dano míope) e destilação GPU (`3,73M → 845k` `fast`, `0,282 ms/eval` em CPU, paridade `6,04e-08`, executada em `74 s` na `L40S`).
   - Benchmark na `L40S (16 vCPUs)`: **`1.027 env_steps/s`** / **`20.542 search_evals/s`** (~7× mais rápida que Kaggle T4, mesmo com `H=2` ligado).
   - **Diagnósticos críticos descobertos via gates locais:**
     - **Colapso de entropia (Fase 1A):** sem amostragem sem reposição, os candidatos `K=4` colapsaram para **`1,52 / 4,00` ações únicas**, derrubando `L_pi` para `1,56` sem ganho real.
     - **Excesso de ruído uniforme (Fase 1B):** adicionar `eps_mix = 16–35%` + `ent_coef = 0,035` manteve `4,00 / 4,00` únicos, mas borrou a política pura (`-114 ± 67 Elo` vs `v5-pure`). Corrigido mantendo apenas a máscara `used_moves` sem reposição (`eps_mix = 0`, `ent_coef = 0,010`).
     - **Qualidade real do `V(s)` e bug de escala (`mean|V|`):** diagnóstico em 314 estados decisivos de 45 partidas de alto Elo provou que o **`V(s)` `H=2` HL-Gauss do `v6.5b` atingiu `77,1%` de acurácia de vencedor (MSE `0,6821`)**, superando `v5` (`75,5%`, `0,6845`) e `v3` (`71,0%`, `0,7906`), com o aluno `845k` preservando `76,4%` — mas com escala `mean|V| = 0,468` (**+38%** acima da `v5`), exigindo `as_value_blend ≈ 0,24`.
   - **Confirmação de 200 jogos inéditos (`500 ms`):** `v5` raiz + `v6.5b-fast (845k, blend=0,24)` vs `super-hybrid-v6` fechou em empate técnico (`88W-18D-94L`, `48,5%`, `-10 ± 48 Elo`, `C0: 52,2% | C1: 49,2% | C2: 43,9%`), mantendo **`super-hybrid-v6` (`v5`)** como campeão padrão até o próximo ciclo de treino sem o ruído `eps_mix`.

## Ato 16 — Quebra de Barreira na CPU (`$0` GPU): Física C++17 **`5,31×` Mais Rápida** → **`+189 (±56) Elo`** em `500 ms`!

1. **Descoberta de perfilamento:** em `500 ms`, o `super-hybrid-v6` fazia `9.397` simulações de física no Stage 1; cortar o Stage 1 para priorizar `H=2/H=3` perdeu **`-91 (±50) Elo`** em 200 jogos (`64W-21D-115L`), provando que o escalonamento de Elo de `500 ms → 2.000 ms` vinha majoritariamente do throughput de otimização contínua no Stage 1.
2. **Gargalo oculto em `resolve_turn` (`thorvarium_native.cpp` + `thorvarium_py.cpp`):** o simulador recalculava `std::cos` e `std::sin` ~4.000 vezes por turno dentro dos loops de colisão nave-nave e projétil-nave, apesar da rotação de naves e projéteis ser constante o turno inteiro.
3. **Otimização bit-a-bit idêntica:** pré-cálculo das caixas relativas rotacionadas (`ship_nave_rel`, `ship_centro_rel`, cache `ship_nave_cache`) + `cos/sin` pré-calculados por projétil + saída antecipada nos *post-turn ticks* vazios:
   - `500 ms` saltou de **`9.397` → `49.909` simulações/turno (`5,31×` mais rápido!)**, com paridade bit-a-bit validada por `npm test` (15/15 em `0,98 s`).
   - **Prova em 200 jogos espelhados inéditos (`500 ms` novo vs equivalente ao `500 ms` antigo):** **`141W – 17D – 42L` (`74,8% WR`) → `+189 (±56) Elo`** (`C0: 82,4%`, `C1: 72,0%`, `C2: 69,7%`, `p < 10⁻¹¹`), levando `super-hybrid-v6 @ 500 ms` para **`~2557 Elo`** (acima do antigo `2.000 ms`!).
4. **Ablações complementares em 200 jogos (disciplina científica):**
   - `WIDE_500 (pop=44, opp=16, top_k=10)`: `101W-11D-88L` (`+23 ± 49`, tendência positiva dentro da margem).
   - `Geometry-NNUE v8` (`96` features com raycast real de asteroide, `models/nnue_v8.json`): `+12 ± 48` (`C0: 57,4%`, `C1: 57,6%`, mas `C2: 40,2%`); mantida como opt-in, preservando `NNUE v7` como padrão.

## Ato 17 — Simulador 100% CUDA GPU (`2,32 Bilhões` de Turnos), Fim da Linha 64-bin, Raio-X e Estudo Estatístico Real do Jogo

1. **Mais `+10%` na CPU (AVX2 FMA + Padé `fast_tanh`):** otimização vetorial do `NnueNet::forward` e `fast_hypot` em `engine/native/thorvarium_native.cpp`, levando o ganho acumulado de throughput na CPU para **`~5,85×`**.
2. **Simulador de Física 100% GPU-Residente (`gpu_pack/thorvarium_cuda.cu` + `gpu_pack/cuda_env.py`):**
   - Reescrevemos toda a física exata do Thorvarium 2 em CUDA C++ (incluindo a peculiaridade `mortas2` do `frame_145` do SWF original): **`2,37M` turnos/s** na T4 (`100%` paridade de término vs C++).
   - **Encerramento definitivo da linha `V6Net` 64-bin:** após 8h grátis no Kaggle T4 (`220M` search_evals, `uniq=4,00/4`), a rede pura bateu `v5-pure` (`+24` a `+28 Elo`), mas na busca `@ 500 ms` perdeu **`-61` a `-94 Elo`** (`v6-super`, `v6-dual`).
   - **Descoberta `E1 (h2_weight = 0)`:** remover o Turno 2 discreto do `v5` em `500 ms` ganhou **`+32 ± 34 Elo`** em **400 jogos inéditos** (`207W-23D-170L`, `54,6%`, `p = 0,032`, positivo em `C0/C1/C2`), confirmando que ações discretas de 64 bins atrapalham a busca contínua.
3. **Experimento de Busca Profunda Contínua `H = 5` em GPU (`116` features + `FastRolloutPolicy` em Shared Memory):**
   - Adicionamos `116` features (`80` base + velocidades `(vx, vy)` + asteroides + buraco negro + `safe_mobility` em 24 raios + `cover_ratio` de cobertura LOS) e kernel fundido `k_rollout_horizon_continuous` rodando `FastRolloutPolicy [116→64→24]` (`Target + Lead + Move + Weapon`) dentro da Shared Memory da GPU.
   - **Piloto de 30 min na Modal `L40S` (`~$1,00`):** simulou **`2,32 bilhões` de turnos** (`1,29M` turnos/s sustentados em `H = 5`, `shaping = 0,0`, `gamma = 0,99`).
   - **Resultados honestos (`@ 500 ms`, 400 jogos + avaliação pura):**
     - `DeepValueNet (116 feat)` do zero já empatou/passou levemente `E1` (`+9 ± 48 Elo`; com `FastRolloutPolicy` em `H=5`: `+10 ± 48 Elo`) e superou `NNUE v7` em calibração (`+16%` em C1, `+9%` nos Turnos 1–3).
     - Treinando `DeepVal-E1-116` em `42,6k` estados reais do campeão `E1` (`$0` CPU), a calibração bateu recorde histórico (**`+23,3%` em C1**, **`+20,5%` nos Turnos 1–3**, **`86,7%` nos Turnos 8+**), mas em `H=1 @ 500 ms` empatou (`-14 ± 49 Elo`, `C1: 56%`, `C0: 46%`, `C2: 42%`) pelo custo dos `144` raycasts/folha no Stage 1.
     - **Descoberta decisiva sobre `FastRolloutPolicy` MLP contínuo (9k params):** tanto após 30 min de RL (`0,8%` vs `hardcore`) quanto após Behavior Cloning direto do campeão `E1` (`4,2%` vs `hardcore`, `0-60` vs `v5-pure`), uma política contínua **unimodal** trava em `~1450 Elo` por *mode-averaging* de Nash no movimento (a média entre esquivar pra cima e pra baixo é ficar parado!).
4. **Mudança de Direção — Raio-X Comportamental + Estudo Estatístico Real do Jogo (`$0` CPU):**
   - Criamos bateria de 12 probes táticos/estratégicos e um estudo estatístico de `315` partidas reais revelando a física estratégica real do Thorvarium 2:
     - **Encurralamento comprovado:** naves perto da borda (`<60 px`) tomam **`+24%` mais dano nos 2 turnos seguintes** (`558` vs `450 HP`, `n=1448`). Até a única derrota de `E1` em 135 jogos contra bots mais fracos (`45-0 hardcore`, `45-0 v5-pure`, `44-1 evolved-nash`) ocorreu com o campeão colado na parede (`edge=9 px`, tomando `1700` de dano em 1 turno).
     - **Agrupamento comprovado:** naves juntas (`<140 px`) contra Granada tomam **`+18,5%` mais dano em 2 turnos** (`569` vs `480 HP`, `n=1059`).
     - **Eficiência real das armas:** Torpedo perde quase `40%` de dano médio de curta (`156 HP/tiro`) para longa distância (`99 HP/tiro`) e cai para `80 HP/tiro` contra naves rápidas; **Laser supera Torpedo em curta/média distância** (`168,5` e `122,2 HP/tiro`, `82–86%` de consistência em `C1`); **Triple Torpedo** supera Torpedo normal em `C2` (`124,3` vs `120,4 HP/tiro`, `96%`!).

## Ato 18 — `ThorNet-v7` (`2723 → ~2760 Elo`!), `ThorNet-v8.1` (HL-Gauss + AABB + Telemetria), Autópsia Tática e 8 Puzzles Pré-Fabricados

1. **Nova Arquitetura `ThorNet-v7` (`gpu_pack/thornet_v7.py` + `engine/native/v7_net_cpp.hpp`, `219.856` params, `859 KB`):**
   - Resolve o *mode-averaging* de Nash com **movimento polar multimodal (33 bins = parado + 16 direções × 2 raios)** + **alvo relativo (3-way)** + **lead (9 offsets)** + **arma (2)** + **coordenação autoregressiva `Ship 0 → 1 → 2`**, sobre `12×24` tokens de entidade.
   - Treinado em apenas 1 sessão piloto na Modal `L40S` (`22,07M` steps, `401,5M` evals, `gamma=0,99`, `shaping=0,0`) e portado para C++17 AVX2 com `forward_state_pair` em lote (**`0,31 ms/eval`**, `3,1×` mais rápido que `v5`, paridade `9,5e-7` vs PyTorch).
   - **Escada Unificada Oficial (`924` partidas espelhadas, âncora `legacy-dificil = 1000`, `results/bench_v7_ladder.md`):**
     - `v7-bc-pure` (`1776`) → **`v7-pure` (`2062 Elo` em `0,31 ms`, `+81 Elo` direto / `61,5%` em 96g sobre `v5-pure` com 4× menos params!)** → `v7-100ms` (`2432`) → **`v7-500ms` (`2723 Elo` / `2786 ± 118` Glicko-2, `+48 Elo` sobre `v5-500ms`!)**.
     - Escala **`+338 Elo`** de `100 → 500 ms` (vs `+247 Elo` da `v5`) graças ao throughput `2×` maior no Stage 1.
2. **Descobertas em CPU (`$0`, ~1.800 jogos) — Autópsia, 8 Puzzles, Matriz de Arsenal e `+38 Elo` em Busca:**
   - **Autópsia tática (`scripts/autopsy_v7_tactics.js`):** esquiva **não** é o gargalo (`31%–42%` dos turnos ofensivos já dão 0 de dano); o gargalo real é a falta de cerco angular (`61,5°` na busca) e o encurralamento na parede (`58%–76%` das mortes ocorrem em `edge < 60 px`).
   - **8 Cenários Pré-Fabricados (`scripts/tactical_scenarios_lab.js`):** `v7-pure` fez **`59,4%`** de média contra defensor `100 ms` (vs `13,5%` da `v5-pure`, `4×` mais discriminativo que jogos do Turno 0!).
   - **Matriz de Arsenal (`scripts/bench_arsenal_matrix.js`, 192g):** `Cloak-Flank` (`56%`) e `Laser-Sniper` (`56%`) superam o pool em `C0`; `EMP-Lock` (`56%`) supera em `C2`; `TorpGran` lidera `C1` (`50%`); `Triple-Net` (`4%`) e `3×M5` (`10%`) são dominados em 2400+.
   - **Ablação de Busca (`420g`):** formações heurísticas rígidas perderam (`-58 Elo`), mas **`NashCounter + CoordPolish` (`flags=25`) ganhou `+38 a +41 Elo` (`60–13–47`, `55,4%` em 120g)** e foi promovido a padrão no `thornet-v7-h2` (elevando `v7-500ms` para **`~2760 Elo`**!).
3. **`ThorNet-v8.1` (`225k` params, HL-Gauss 51 bins + AABB de asteroides `half_w/half_h` + Telemetria Completa):**
   - Pipeline de observabilidade (`metrics_v8.csv`, `eval_probe_samples.npz`, 4 snapshots `25%/50%/75%/100%` + `scripts/analyze_v8_run.py`) detectou imediatamente na `v8.0` o excesso de ruído (`used_penalty=3,5`, `T=1,60`) e o anel *Intercept-Disk* largo demais (`67%` de turnos zerados), economizando compute antes da escala.
   - Após correção cirúrgica (`v8.1`, `16,87M` steps na L40S, `L_pi = 1,90`, `C1 MSE = 0,0208`, `0/33` bins mortos): bateu `hardcore` (`90,0%`, `C2: 100%`), bateu `v5-pure` (`54,2%`, `+29 Elo`), bateu `v5-h2 @ 100 ms` (`51,7%`, `C1: 60%`) e venceu `v7` em `C2` (`60%` pura / `57%` @ 100 ms / `53%` @ 500 ms), empatando no agregado (`48,3%` @ 100 ms, `45,8%` @ 500 ms) — provando que `225k` + professor `4×4` atingiu seu teto estrutural (`~2050` pura / `~2750` @ 500 ms).

---

## Roteiro Sugerido para o Vídeo no YouTube

| Bloco do Vídeo | Gancho / Narrativa | Visual / Prova Real |
| :--- | :--- | :--- |
| **1. Intro (0:00–1:30)** | *"Tentei criar o Stockfish de um jogo Flash de 2005 — mas ele NÃO é por turnos alternados!"* | Explicação visual de jogadas simultâneas + espaço contínuo |
| **2. A Arena & o Plot Twist (1:30–3:30)** | *"Montei uma Arena científica e descobri que o bot Médio batia no Difícil!"* | Placar do 1º torneio + gráfico de dano Torpedo vs Laser |
| **3. Batalha de Paradigmas (3:30–6:00)** | *"Testei MCTS, Nash, Evolução, Neuroevolução e NNUE — e quase metade bateu no teto"* | Tabela comparativa + explicação simples do porquê RHEA + Nash venceu |
| **4. O Salto do C++17 (6:00–8:00)** | *"Reescrevi a física em C++17: 0 erros em 150 turnos e +220 Elo de graça"* | Gráfico de throughput (JS vs C++) + curva de Elo |
| **5. Humano vs IA Ao Vivo & o Bug de 2005 (8:00–11:00)** | *"Coloquei a IA online, venci com 3× Model 5 de Granada... e descobri um bug de 2005 no SWF!"* | Replay da Batalha #10 (`S6` viva com 200 HP!) + counter `3× M5` |
| **6. 1,18 Milhão de Jogos na GPU (11:00–14:00)** | *"45 minutos numa RTX, 151 gerações de Self-Play... e a IA finalmente me derrotou 3–0!"* | Curva `training_metrics.csv` (`g1 → g151`) + replay da Batalha #12 (3000 vs 1600 dmg) |
| **7. Quebrando 2000+ Elo na CPU (14:00–16:30)** | *"Portei o Transformer pra C++ AVX2 (0,28 ms) + Mini-Nash no Turno 2: 16–0 na versão de 100 ms!"* | Benchmark `100ms → 500ms → 2000ms` + replay cinematográfico `alphastar-deep vs alphastar-deep` |
| **8. Expert Iteration & 2600 Elo (16:30–19:00)** | *"Destilei a busca C++ de volta na GPU: a rede pura de 0,9 ms saltou +313 Elo (93,3% no v3!) e a busca H=3 quebrou ~2600 Elo"* | Gráfico `v3-pure (1727)` → `v5-pure (2040)` → `5s H=3 (~2594 Elo)` em `1.092` partidas |
