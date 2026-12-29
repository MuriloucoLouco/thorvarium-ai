# Caderno de Pesquisa, Ablações e Lições Aprendidas (`thorvarium-ai`)

Este documento registra o estudo sistemático de **IA para jogos de movimento simultâneo e ação contínua** realizado no `thorvarium-ai` — incluindo tanto **o que gerou ganhos comprovados de Elo** quanto **o que falhou em ablação A/B** e as causas técnicas de cada resultado.

> **Regra de ouro adotada no laboratório:** nenhuma ideia — por mais elegante que pareça na teoria — entra como padrão sem provar ganho em confronto espelhado A/B com significância prática.

---

## 1. Estudo da Literatura SOTA Aplicado ao Thorvarium 2

O Thorvarium 2 combina quatro propriedades raras juntas: **movimentos simultâneos** (sem turnos alternados), **espaço contínuo** `(x, y, tx, ty)` para **3 unidades coordenadas**, **física determinística de projéteis/obstáculos** e **informação parcialmente oculta** (invisibilidade e escolha simultânea).

| Referência (Jogo) | Técnica Central | Ideia Traduzida para o `thorvarium-ai` | Status & Resultado Real |
| :--- | :--- | :--- | :--- |
| **AlphaStar** *(DeepMind — StarCraft II)* | Entity Self-Attention + Liga Main/Exploiter + Coordenação Autoregressiva | `ThorvariumAlphaStarNet` (12 tokens × 20 features + 64 bins polares + Exploiters no Stage 4 + coordenação `ship 0→1→2` no `v4`) | **Sucesso massivo:** `v3` venceu `v2` em **5/5** blocos (`+54` pura até `+137` em `10s`) |
| **Gumbel AlphaZero / MuZero** *(DeepMind)* | Gumbel-Top-k + *Sequential Halving* | Poda progressiva no Stage 2 C++: triagem rápida `H=1 + V(s)` em toda a matriz e lookahead profundo (`H=2/3/4`) apenas nos `~55%` finalistas | **Sucesso:** cortou ~45% do custo do Stage 2, viabilizando `H=3` já em `4s` (`+163 Elo` em `5s`) |
| **Stockfish & Leela Chess Zero** *(Xadrez)* | Especialização por Fase/Endgame + *Time Management* + Micro-otimização AVX2 | Classificador de Regime (`ENDGAME_DUEL`, `BLACK_HOLE`, `ASYMMETRIC_EMP`), `H=3`/`H=4` em `<= 2v2` e **tiling 4× FMA AVX2** em C++17 | **Sucesso massivo:** `0,474 ms → 0,292 ms/eval` (**+62% velocidade**), `use_regime` **`+58 Elo`** em `500 ms` |
| **KataGo** *(Go — 50× mais eficiente)* | Cabeças Auxiliares densas (0 FLOPs em runtime) | `aux_hp_head` (HP das 6 naves em `T+3`), `aux_opp_move_head` (setor direcional inimigo) e `aux_len_head` no `gpu_pack v4` | **Treinado (`v4` 18,96M steps):** reduziu MSE do Value Head (`0,7843` vs `0,8162`) e venceu no Buraco Negro (`57,1%`, `+50 Elo`), mas com 25% menos steps que `v3` ainda ficou atrás no geral (`42–47%`) |
| **DeepNash** *(DeepMind — Stratego)* | **R-NaD** *(Regularized Nash Dynamics)* | Regularização de recompensa ancorada em `ref_model` no Stage 4 do `gpu_pack v4` (`r - η(log π - log π_ref)`) | **Treinado (`v4` `g223`):** convergiu limpo sem NaN; requer `--resume` até `30–40M` steps para ultrapassar `v3` (`25,08M` steps) |
| **Cicero** *(Meta — Diplomacy)* | **`piKL-Hedge`** (Equilíbrio simultâneo regularizado por KL) | `solve_pikl_hedge` em `agents/search/tactical_eval.js` | **Negativo com rank-prior de Stage 1 (`52,1%` vs `58,3%`):** mantido *opt-in* (ver Seção 3) |

---

## 2. O que DEU CERTO (Ganhos Medidos e Mantidos)

### 2.1 Evolução Neural `AlphaStar v3` (GPU: 25,08M steps, `g301`, 5 Exploiters)
Em 436 partidas em escada conectada (`scripts/bench_v3_eval.js`), o `v3` (870k params, 12×20 com Buraco Negro e 64 bins polares) bateu o `v2` (424k params) em **todos os 5 blocos**:

| Bloco (`v3` vs `v2`) | Placar `v3` (V–E–D) | Winrate | `ΔElo` direto |
| :--- | :---: | ---: | ---: |
| 1. Rede Pura (`~1 ms`) | **113–5–82** | **57,8%** | **+54** |
| 2. Busca Rápida (`100 ms`) | **20–2–18** | **52,5%** | **+17** |
| 3. Buraco Negro / Cen. 2 (`100 ms`, isolado) | **16–2–12** | **56,7%** | **+47** |
| 4. Deep Think (`2s`) | **11–4–5** | **65,0%** | **+108** |
| 5. Deep `H=3` (`10s`) | **5–1–2** | **68,8%** | **+137** |

### 2.2 Destilação `NNUE v5` (`agents/hybrid/nnue_v5_distill.js` → `models/nnue_v5.json`)
- **Motivação:** a antiga `NNUE v4` usada no Stage 1 ainda tinha sido destilada do `v2` (sem Buraco Negro e com política inferior).
- **Execução:** 63.900 estados de 3.000 partidas do `AlphaStar v3` cobrindo os 3 cenários (`80→128→64→1`, 18.689 params, `val_mse = 0.10405`, ~5 µs/eval em C++).
- **Resultado A/B (`100 ms`):**
  - `nnue-v5-native` vs `nnue-v4-native` (30g): **`17V–3E–10D` (`61,7%`, ~`+83 Elo`)**.
  - `alphastar-h2` com `NNUE v5` vs `NNUE v4` (24g): **`12V–4E–8D` (`58,3%`, ~`+58 Elo`)**.

### 2.3 Micro-Otimização AVX2 4× FMA em C++17 (`engine/native/alphastar_cpp.hpp`)
- **Gargalo:** com o dobro de parâmetros (`870k` vs `424k`), o `v3` levava `0,474 ms/eval` em 1 thread, apertando o orçamento de `100 ms`.
- **Otimização:** compactação de tokens ativos (pulando padding) + **tiling 4× FMA** em `linear_rows` com `__attribute__((optimize("fast-math", "unroll-loops")))` isolado na rede neural (mantendo a física do jogo 100% IEEE-754 bit-exata) + **tanh-GELU rápido**.
- **Resultado:** latência caiu de **`0,474 ms` → `0,292 ms/eval`** (**+62% mais rápido**, `3.424 evals/s` em 1 thread, erro máximo `2,67e-4` vs JS). O `v3` passou a rodar na CPU na mesma velocidade do antigo `v2`!

### 2.4 Sequential Halving + Classificador de Regime + `H=3 @ 4s` + Mutações Táticas
- **Classificador de Regime (`agents/search/regime_classifier.js`):** após calibrar `est_fwd_ms` para o `v3`, fez **`13V–2E–9D` (`58,3%`, `+58 Elo`)** sobre `use_regime=false` em `500 ms`, e **`62,5%` (`+89 Elo`)** somado à `NNUE v5` em `100 ms`.
- **Desbloqueio de `H=3` em `>= 4s` + Mutações Coordenadas (`Focus-Fire` 14% + `Strafe Perpendicular` 10% em `mutate_plan`):**
  - Antes do `H=3 @ 4s`, `5000 ms` empatava com `2000 ms` (`5V–2E–5D`, `50,0%`).
  - Depois da aceleração 4× FMA + Sequential Halving + `H=3 @ 4s` + mutações táticas, **`5000 ms (H=3)` vs `2000 ms` saltou para `11V–1E–4D` (`71,9%`, `ΔElo +163`)!**

### 2.5 Curva Definitiva de Alta Precisão em CPU (360 partidas, `±108–154` Glicko-2, `scripts/bench_accurate_ladder.js`)

| # | Agente | Elo | Glicko-2 (±2RD) | Tempo real/turno | Confronto direto |
| :-: | :--- | ---: | ---: | ---: | :--- |
| 1 | **`v3-5000ms-H3`** | **2389** | **2417 ± 154** | `4171 ms` | `13–4–11` (`53,6%`) vs `2s` *(platô do H=3 greedy!)* |
| 2 | **`v3-2000ms`** | **2384** | **2445 ± 118** | `1688 ms` | **`21–4–7` (`71,9%`, `+163`)** vs `500 ms`; **`19–4–1` (`87,5%`)** vs `100 ms` |
| 3 | **`v3-500ms`** | **2246** | **2243 ± 114** | `461 ms` | **`29–1–10` (`73,8%`, `+179`)** vs `100 ms` |
| 4 | **`v3-100ms`** | **2071** | **2073 ± 108** | `97 ms` | **`23–5–4` (`79,7%`, `+237`)** vs `nnue-v5` |
| 5 | `nnue-v5-100ms` | **1749** | `1743 ± 120` | `52 ms` | Beneficiado pelas mutações Focus-Fire/Strafe |
| 6 | `v3-pure` | **1726** | `1736 ± 120` | `0,5 ms` | Rede pura sem busca |
| 7 | `hardcore` | **1490** | `1433 ± 148` | `4,1 ms` | Bot JS leve |
| 8 | `legacy-dificil` | **1000** | `783 ± 262` | `0,1 ms` | Âncora fixa |

- **Bloco isolado Buraco Negro (Cenário 2, 44 partidas):** `500 ms` vs `100 ms` = **`16–1–7` (`68,8%`)** | `100 ms` vs `nnue-v5` = **`15–1–4` (`77,5%`)**.
- **Achado estatístico importante:** numa amostra menor (16 jogos), `5s H=3` chegou a parecer `+163 Elo` sobre `2s`, mas com **28 jogos diretos** (360 partidas no total, `±118` de margem), ficou provado que `5s H=3` empata tecnicamente com `2s` (`53,6%`). O **campeão real de custo-benefício em CPU** é o **`v3-2000ms` (`2384 Elo` / `2445 ± 118` Glicko-2 em `1,69s/turno`)**, e o próximo salto sólido acima de `~2450 Elo` depende da rede **`v4`** (Coordenação das 3 naves + KataGo Aux + R-NaD).

### 2.6 Destilação `NNUE v6` via *Expert Iteration* (`agents/hybrid/nnue_v6_distill.js` → `models/nnue_v6.json`) + Cache Stage 2A→2B
- **Motivação:** toda melhoria na `NNUE` do Stage 1 sempre deu ganhos reais de Elo; a `NNUE v5` tinha sido destilada apenas de jogos `v3-pure` (`1726 Elo`), sem nunca ver trajetórias da busca `H=2` (`2000+ Elo`).
- **Execução:** coletamos **360 partidas reais de busca `H=2`** (peso `2×`) + **1.600 partidas `v3`/`v4`** nos 3 cenários (`43.824` amostras ponderadas), rotuladas pelo **ensemble `0,55·V_v3 + 0,45·V_v4`** (que bate ambas as redes isoladas em `SignAcc`) + resultado real da partida (`val_mse = 0,11094`, `sign_acc = 78,22%`).
- **Resultado A/B (`100 ms`, 40 jogos espelhados):**
  - `nnue-v6-native` vs `nnue-v5-native`: **`22V–7E–11D` (`63,7%`, `+98 Elo`!)** → saltou de `1749` para **~`1847 Elo`** standalone (`+120 Elo` acima da rede pura `v3`!).
  - `alphastar-h2 (v6)` vs `alphastar-h2 (v5)`: **`17V–8E–15D` (`52,5%`, `+17 Elo`)** em `100 ms` e `50,0%` em `500 ms`.
- **Cache Stage 2A→2B + NNUE 4× FMA AVX2 (`thorvarium_native.cpp`):**
  - Cache Stage 2A→2B elimina os 2 forwards duplicados do Transformer por célula sobrevivente no Stage 2B (`268 → 224` evals/turno, ~16% menos forwards neurais).
  - Tiling **4× FMA AVX2** em `NnueNet::forward` acelerou o Stage 1 em **`+20,3%` (`100 ms`: `6.012 → 7.235` evals/turno)** e **`+28,3%` (`500 ms`: `37.505 → 48.109` evals/turno)**.
- **Ablações negativas registradas nessa rodada (revertidas / descartadas pela regra de ouro):**
  - *Cortar tempo do Stage 1 para aprofundar `T2`/`H=3` (`2×2` em `100 ms`, `3×3` em `500 ms`, `4×4` em `2s`) + truncar linhas no Nash:* perdeu nos 3 orçamentos (`47,5%` / `45,8%` / `43,8%`), provando que **a geração de planos no Stage 1 é o gargalo principal**.
  - *Fusão de sementes `v3+v4` + especialista Buraco Negro em `100 ms`:* neutro (`51,4%` geral, `45,8%` Buraco Negro).
  - *Hill-climbing nave-a-nave no Stage 1 sobre `H=1` NNUE:* neutro/negativo (`51,0%` em `100 ms`, `45,8%` em `500 ms`) — refinar demais sobre `H=1` faz *overfitting* no avaliador raso.
  - *`NNUE v7` alargada (`80→192→96→1`, 34k params):* perdeu para a `NNUE v6` (`80→128→64→1`) por **`40,0%` (`-70 Elo`)** standalone e **`45,0%` (`-35 Elo`)** no `alphastar-h2` (`val_mse` pior `0,1359` vs `0,1109` + 1,8× mais lenta por eval). **`NNUE v6` (`128×64` + AVX2) permanece como campeã.**

---

## 3. O que DEU ERRADO (Ablações Negativas, Armadilhas e Bugs Descobertos)

Registrar falhas evita repetir erros caros no futuro. Abaixo estão todas as hipóteses que **não** funcionaram como esperado e o diagnóstico exato de cada uma:

### 3.1 `OnlineOpponentModel` injetando seed extra no `opp_pool` em `100 ms` → **`35,4%` (`7V–3E–14D`)**
- **O que tentamos:** observar o estilo do inimigo turno a turno (agressividade/strafe) e adicionar uma contra-seed heurística extra no `opp_pool` do Double Oracle.
- **Por que falhou:** em `100 ms`, cada coluna extra no `opp_pool` aumenta o custo do Stage 2 em `~12–15%`. Como a seed heurística era mais fraca que as contra-respostas geradas pelo próprio Transformer `v3`, ela roubava tempo de busca útil e distorcia a matriz contra adversários fortes.
- **Decisão:** mantido no código apenas como *opt-in* (`use_opponent_model: false` por padrão), útil somente se quiser explorar bots muito repetitivos/previsíveis.

### 3.2 `piKL-Hedge` com `row_prior` baseado no ranking do Stage 1 → **`52,1%` (vs `58,3%` sem `piKL`)**
- **O que tentamos:** usar o solver `solve_pikl_hedge` (Cicero) no Stage 2 com prior decrescente `exp(-0.18 * i)` na ordem dos planos vindos do Stage 1.
- **Por que falhou:** o Stage 1 ranqueia planos usando apenas `NNUE` (`H=1`), enquanto o Stage 2 tem física exata + `H=2`/`H=3` + `AlphaStar V(s)`. Puxar o equilíbrio de Stage 2 de volta para o ranking ruidoso de Stage 1 degradou a precisão tática!
- **Lição:** `piKL-Hedge` só deve ser retestado quando o `row_prior` for a **probabilidade real da Policy neural `log π_v3(plan)`**, nunca o ranking heurístico do Stage 1. Mantido *opt-in* (`use_pikl: false`).

### 3.3 Exagerar o peso da Value Head (`as_value_blend = 0.65`, `h2_weight = 0.50`) → **`40,0%` (`-70 Elo`)**
- **O que tentamos:** como a rede `v3` é muito mais forte que a `v2`, testamos subir o peso da Value Head neural de `0.35` para `0.55` e `0.65`.
- **Por que falhou:** `0.55 / 0.45` empatou (`50–51,7%`), e `0.65 / 0.50` despencou para `40,0%` (`5V–6E–9D`). A Value Head neural tem visão estratégica suave, mas subestima swings táticos agudos de 1 turno (ex.: tomar 300 de dano de torpedo por 2 pixels) que a combinação `NNUE v5 + avaliação física` captura com nitidez.
- **Lição:** o equilíbrio ótimo entre tática exata e intuição neural fica em `as_value_blend ≈ 0.35–0.45`.

### 3.4 Ativar `H=3` sem tempo suficiente (antes do 4× FMA) → **`43,8%` (`5s` perdendo para `2s`)**
- **O que aconteceu:** antes da otimização 4× FMA + Sequential Halving, ativar `H=3` em `budget_ms >= 4000 ms` fazia a matriz de `5s` estourar o *hard deadline* e deixar células sem avaliar, perdendo para o próprio `2s`.
- **Lição:** só vale aumentar a profundidade da árvore quando o orçamento garante cobertura completa das células sobreviventes — depois do 4× FMA + Sequential Halving (~3× mais rápido no Stage 2), o mesmo `5s H=3` virou **`71,9%` (`+163 Elo`)** sobre `2s`!

### 3.5 Bug de Convergência no Elo (`40` iterações em `arena/rating.js`) + Efeito Teto em Benchmarks
- **Bug 1 (Compressão em escadas longas):** o solver antigo de `rating.js` fazia só `40` passos de gradiente com taxa decrescente; em escadas de 11 agentes com poucos jogos nas pontas, ele parava antes de convergir e chegou a colocar `v2-2s (1480)` acima de `v3-2s (1462)` mesmo após `v3-2s` vencer o confronto direto por `11–4–5` (`65%`)!
  - **Solução:** substituído por **Bradley-Terry MLE via Newton diagonal amortecido** (até 600 iterações) com suavização de Laplace por par (`0,5` empate virtual).
- **Bug 2 (Efeito Teto / *Ceiling Effect*):** jogar `alphastar-deep 30s` apenas contra bots rápidos (`100 ms`) produziu `11–0–1` (`91,7%`), mas 1 derrota isolada contra `nnue-v4` derrubou o Elo estimado para `1622` porque `100%` contra bots fracos não diferencia `1900` de `2600`.
  - **Solução:** benchmarks em **escada conectada com pontes de 60–85% winrate** (`scripts/bench_v3_eval.js`).

### 3.6 Auditoria Pré-GPU do `gpu_pack v4` — 3 Bugs Silenciosos Pegos Antes de Queimar GPU
Antes de enviar o `gpu_pack v4` para treino em GPU, uma revisão linha a linha em `gpu_pack/train_gpu_league.py` revelou 3 bugs que teriam corrompido o treinamento:
1. **`aux_hp_tgt` lendo `feat[5]` (`vx`) em vez de `feat[2]` (`hp/max_hp`):** a cabeça auxiliar de HP em `T+3` (com `sigmoid`) estava tentando prever velocidade horizontal negativa!
2. **`aux_opp_dir` lendo `feat[16..17]` (`prev_dx/prev_dy` de `t-1`) em vez de `feat[5..6]` (deslocamento do turno `t`):** a rede estava prevendo um movimento passado que já constava na própria entrada `obs[t]`.
3. **`ref_model` do R-NaD não sincronizada no Stage 4 / `--resume`:** nos primeiros 19 updates do Stage 4 (e após retomar checkpoint), o R-NaD puxava o agente treinado de volta para pesos aleatórios de inicialização.
- **Solução:** todos os 3 bugs corrigidos, `ref_state` salvo no checkpoint e validados em teste de estresse de 14 updates de Stage 4 em CPU (`preflight 5/5` + `export_alphastar.py` com 0 tensores `aux_*` vazados).

### 3.7 Primeiro Checkpoint `AlphaStar v4` (`18,96M` steps, `g223`) vs `v3` (`25,08M` steps, `g302`) — Diagnóstico A/B
Em **428 partidas** na escada conectada (`scripts/bench_v4_eval.js`, `results/bench_v4_eval.md`), implementamos o runtime completo `v4` (`coord_proj` autoregressivo em JS e C++17 AVX2, apenas **`0,301 ms/eval`**, `+0,009 ms` sobre `v3`, paridade `4,17e-7` vs PyTorch) e testamos o 1º checkpoint GPU (`18,96M` steps):
- **O que funcionou:** `v4` venceu o `v3` no **Buraco Negro (`13V–6E–9D`, `57,1%`, `+50 Elo`)**, reduziu o MSE do Value Head (`0,7843` vs `0,8162`), e o bloco `coord_proj` aprendeu sinal real (alterando o argmax da nave 2 em `7/10` aberturas).
- **Por que perdeu no placar geral (`46,7%` pura | `43,8%` `100 ms` | `45,3%` `500 ms` | `41,7%` `2000 ms`):**
  1. **25% menos passos de treino (`18,96M` / `g223` vs `25,08M` / `g302`):** com 3 cabeças auxiliares KataGo + coordenação autoregressiva + penalidade R-NaD, a rede precisa de mais updates na Liga Stage 4 para amadurecer a política.
  2. **Escala maior do `V(s)` (`mean|V| = 0,325` vs `0,261`, `+24,5%`):** com `as_value_blend = 0,35` o `v4` pesava demais a Value Head na busca; reduzindo para `as_value_blend = 0,22` em `100 ms` (32g), recuperou para **`15V–3E–14D` (`51,6%`)** contra o `v3`.
- **Decisão (regra de ouro):** **`v3` permanece como modelo padrão** em `agents/rl/alphastar_net.js`, mantendo suporte completo ao `v4` pronto para quando o checkpoint receber `--resume` até `30–40M` steps na GPU.

---

## 4. Estudo de Caso — Comportamento Emergente ("Davi vs Golias")

Para testar se a IA realmente generaliza para loadouts arbitrários escolhidos por humanos, colocamos o **`AlphaStar v3` (`1s/turno`)** com o pior loadout ofensivo (**`3× M1`, `1200 HP` total, só `Laser + PEM`**) contra bots com o melhor loadout tanque (**`3× M5`, `3600 HP` total — 3× mais vida — com `Torpedo + Granada`**):
- **vs `legacy-dificil` (`3× M5`):** **`11V–1E–0D` (`95,8%`, invicto)**.
- **vs `hardcore` (`3× M5`):** **`9V–2E–1D` (`83,3%`)**, incluindo vitórias de 27 turnos nos Asteroides (aniquilação total com `1× M1` intacta `400/400 HP`) e 39 turnos no Buraco Negro.
- **Estratégia emergente:** em vez de tentar trocar DPS frontal contra 3× mais vida, o `v3` explorou a velocidade das `M1` (`360 px/turno`) para esquivar de torpedos e **neutralizar os tanques `M5` via PEM**.

---

## 5. Próximas Fronteiras (Sem GPU e Com GPU)

### Em CPU (próximos experimentos possíveis)
1. **Validar `H=3` já em `2000 ms`** (agora que o forward leva `0,29 ms` e Sequential Halving poda ~45% das linhas).
2. **Testar `10s (H=3/H=4)` sobre o novo `5s`** para mapear se a curva log-linear passa dos **2600+ Elo** na CPU.
3. **Destilação `NNUE v6` via *Expert Iteration* de busca (`500 ms`):** hoje a `NNUE v5` foi destilada de partidas da rede pura `v3`; destilar direto de estados avaliados pela busca `H=2` pode dar mais +30–50 Elo em `100 ms`.

### Em GPU (`--resume` do `alphastar_v4.pt`)
- Continuar o treino do **`ThorvariumAlphaStarNet v4`** via `--resume` de `18,96M` (`g223`) até **`35–40M` steps** (com runtime C++/JS e `npm run bench:v4` já prontos para validação imediata).
