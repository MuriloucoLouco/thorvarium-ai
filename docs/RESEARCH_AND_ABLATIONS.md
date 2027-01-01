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

### 2.7 Batch Duplo AVX2 2×4 FMA (`+45%` Stage 2) + CFR+/RM+ + Calibração `H=1→H=2` + `H=3` Seletivo → **2638 Elo em CPU**
Para quebrar o platô de `5000 ms H=3` (`2389 Elo`, `53,6%` vs `2s`) e acelerar todos os orçamentos na CPU sem nenhuma heurística arriscada, implementamos 4 melhorias ortogonais e validamos em A/B amplo (`352` jogos) + escada oficial (`360` jogos, `results/bench_accurate_v6_avx2.md`):

1. **Batch Duplo (`forward_state_pair`) + Kernel AVX2 2×4 FMA explícito (`engine/native/alphastar_cpp.hpp`):**
   - No Stage 2, toda posição avalia `(sim, team)` e `(sim, enemy_team)` em par. Compactar apenas os tokens ativos das duas perspectivas em um único buffer denso (eliminando 100% do padding e naves mortas) com kernel `_mm256_fmadd_ps` `2×4` reutiliza os `3,35 MB` de pesos do Transformer uma única vez na cache L2/L3.
   - **Resultado medido:** forward isolado `+24,5%` mais rápido (`0,353 → 0,283 ms`) e **Stage 2 `+44,7%` mais rápido** (`204 → 142 ms` para 544 evals neurais), liberando `+95 ms` extras para evolução de planos no Stage 1 em `500 ms` e `~1s` extra em `5s`.
2. **CFR+ / Regret Matching+ + Calibração `H=1→H=2` em `>= 350 ms` (`tactical_eval.js` + `thorvarium_native.cpp`):**
   - Com Mini-Nash `2×2`/`3×3` no Turno 2 (`t2_samples >= 2`), usar **CFR+ com peso linear `t`** + poda de cauda `< 6%` + calibração por coluna `col_delta` nas linhas podadas (mantendo **todas** as linhas diversas na matriz de Nash!) rendeu **`+43 Elo` (`146V–27E–111D`, `56,2%`)** em `284` partidas espelhadas de `500 ms` (e **`+47 Elo`** nos `120` jogos finais).
3. **Alinhamento exato do centro da hitbox do Buraco Negro (`bh_aabb`) em `encode_obs` (`alphastar_cpp.hpp` + `alphastar_net.js`):**
   - Corrigiu o deslocamento de `34 px` entre a inferência e o centro real da hitbox `[+4, +64]`: **`+23 Elo`** na rede pura (`300g`) e **`+49 Elo`** (`104V–20E–76D`, `57,0%`) em `200` jogos de busca `H=2` no Buraco Negro.
4. **Expansão `H=3` seletiva no suporte ativo do Mini-Nash de Turno 2 (`>= 3500 ms` global, `>= 1200 ms` Endgame):**
   - Em vez de expandir `H=3` em todas as `R×R` subcélulas do Turno 2, resolve primeiro o Mini-Nash `H=2` e expande `H=3` apenas nos pares `(a, b)` com probabilidade `rp[a]·cp[b] >= 0,12`, calibrando os não-expandidos por `mean_h3_d` (~65% menos forwards `H=3`).

**Nova Escada Oficial de Alta Precisão (`360` partidas, `results/bench_accurate_v6_avx2.md`, âncora `legacy-dificil = 1000`):**

| # | Agente | Elo Anterior | **Elo Atual** | **Glicko-2 (±2RD)** | `ΔElo` | Confronto Direto Atual |
| :-: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | **`v3-5000ms-H3`** | `2389` | **`2638`** | **2712 ± 160** | **`+249`** | **`17–1–10` (`62,5%`, `+89`)** vs `2s` \| **`12–3–1` (`84,4%`)** vs `500ms` |
| 2 | **`v3-2000ms`** | `2384` | **`2542`** | **2588 ± 122** | **`+158`** | **`20–4–8` (`68,8%`, `+137`)** vs `500ms` \| **`22–1–1` (`93,8%`)** vs `100ms` |
| 3 | **`v3-500ms`** | `2246` | **`2398`** | **2399 ± 120** | **`+152`** | **`31–5–4` (`83,8%`, `+285`)** vs `100ms` |
| 4 | **`v3-100ms`** | `2071` | **`2122`** | **2114 ± 116** | **`+51`** | **`26–3–3` (`85,9%`, `+314`)** vs `nnue-v6` |
| 5 | `v3-pure` | `1726` | `1745` | `1769 ± 122` | `+19` | Rede pura (`1,0 ms/turno`) |
| 6 | `nnue-v6-100ms` | — | `1718` | `1700 ± 122` | — | `31,3%` vs `v3-pure` na escada completa |
| 7 | `hardcore` | `1490` | `1485` | `1429 ± 146` | `-5` | Bot JS leve (âncora estável) |
| 8 | `legacy-dificil` | `1000` | `1000` | `783 ± 264` | `0` | Âncora fixa |

- **Bloco Buraco Negro (Cenário 2):** `500 ms` vs `100 ms` = **`16–3–5` (`72,9%`, `+172`)** | `100 ms` vs `nnue-v6` = **`18–1–1` (`92,5%`, `+436`)**!

**Ablações negativas dessa rodada (revertidas pela regra de ouro):**
- *Heurística manual de cobertura LoS em Asteroides (`±22` por par nave-inimigo em `evaluate_state_cpp` + override de arma em `mutate_plan`):* perdeu **`-26 Elo`** (`46,3%` em `268` partidas de Asteroides) — distorcia a escala da `NNUE v6` e levava naves a se esconder atrás de rochas em vez de punir alvos expostos.
- *Amputar linhas podadas do Sequential Halving (`returned_rows = survive_k`):* perdeu **`-17` a `-22 Elo`** (`47,5%` em `100 ms`, `46,9%` em `500 ms`) — em jogos simultâneos, remover 45% das linhas diversas destrói a mistura defensiva de Nash; a solução vencedora foi **manter todas as linhas** e apenas calibrar a escala `H=1→H=2` por coluna (`col_delta`).
- *Alterar o centro do token de Asteroide em `encode_obs` para os pesos já treinados da `v3`:* perdeu `-66 Elo` em `100 ms` (fora da distribuição `[110..520]` vista no treino GPU). Mantido apenas o alinhamento do Buraco Negro (`+49 Elo`).

### 2.8 Salto Histórico `AlphaStar v5` (`42,11M` steps, `g495`, Expert Iteration + Coord + KataGo Aux + R-NaD) — **Novo Modelo Padrão!**
Após retomar o checkpoint `v4` (`18,96M` steps) com o **`gpu_pack v5`** (adicionando `15.930` transições da busca C++ `H=2 @ 360 ms`, hitbox exata do Buraco Negro, 10 loadouts e Cosine LR até `42,11M` steps / `g495` / `e8`), exportamos `models/alphastar_v5.bin` + `.json` (`3,35 MB`, `use_coord: true`) e rodamos **428 partidas espelhadas** (`results/bench_v5_eval.md`) contra o `v3` (`25,08M` steps):

| Bloco (`v5` `42,11M` + ExpertIter vs `v3` `25,08M`) | Placar `v5` (V–E–D) | Winrate | `ΔElo` direto |
| :--- | :---: | ---: | ---: |
| **1. Rede Pura (`~0,9 ms`, SEM busca!)** | **111–2–7** | **93,3%** | **`+458`** |
| **2. Busca Rápida (`100 ms`)** | **22–3–15** | **58,8%** | **`+61`** |
| **3. Buraco Negro (`100 ms`, Cen. 2)** | **14–2–12** | **53,6%** | **`+25`** |
| **4. Busca Média (`500 ms`)** | **18–4–10** | **62,5%** | **`+89`** |
| **5. Deep Think (`2000 ms`)** | 11–1–12 | 47,9% | `-14` *(empate técnico; ainda usando `NNUE v6` destilada do `v3`)* |

- **Diagnóstico:** o salto de **`+458 Elo` na rede pura** (`46,7% → 93,3%`!) comprova o poder do ciclo **AlphaZero / Expert Iteration** (destilar a busca C++ de `2280+ Elo` de volta nos pesos da rede neural na GPU). Promovido para **modelo padrão** em `agents/rl/alphastar_net.js`.
- **Calibração `as_value_blend` para `v5` (`648` partidas):** `0,35` manteve-se como ótimo (`0,45` e `0,55` perderam em `100 ms` e `500 ms`, `0,25` empatou em `50,0%`).
- **Destilação `NNUE v7` a partir do `v5` (`agents/hybrid/nnue_v7_distill.js` → `models/nnue_v7.json`):**
  - Mantendo a arquitetura rápida `80→128→64→1` (`18.689` params, ~4 µs/eval AVX2) treinada em `52.914` amostras de `440` jogos `v5 H=2` + `2.000` jogos `v5-pure`, caiu o `val_mse` de `0,1109 → 0,0910` (`-18%`) e subiu `sign_acc` de `78,2% → 80,9%`.
  - **Resultado A/B dentro do `alphastar-h2 (v5)` (`184` jogos):** **`63–9–48` (`56,3%`, `+44 Elo`) em `100 ms`** e **`35–4–25` (`57,8%`, `+55 Elo`) em `500 ms`** (`98–13–73`, **`+48 Elo`** combinado!). Ativada como NNUE padrão do `alphastar-h2`/`alphastar-deep` em `agents/registry.js`.
- **Escada Oficial `v5 + NNUE v7` (`392` partidas, `results/bench_accurate_v5_nn7.md`):**
  - `v5-5000ms-H3` vs `v5-2000ms`: **`16–3–9` (`62,5%`, `+89 Elo`)** | vs `v5-500ms`: **`12–2–2` (`81,3%`, `+255 Elo`)**
  - `v5-2000ms` vs `v5-500ms`: **`24–3–5` (`79,7%`, `+237 Elo`)** | vs `v5-100ms`: **`21–0–3` (`87,5%`, `+338 Elo`)**
  - `v5-100ms` vs `v3-100ms`: **`17–3–12` (`57,8%`, `+55 Elo`)** | `v5-pure (0,9 ms)` vs `nnue-v6-100ms`: **`25–2–5` (`81,3%`, `+255 Elo`)**!

### 2.9 Ranking Unificado Global (`1.092` partidas conectadas — `v3` + `v5`, âncora `legacy-dificil = 1000`)
Consolidando todas as partidas conectadas de `bench_accurate_v6_avx2.matches.json` + `bench_accurate_v5_nn7.matches.json` + `bench_v5_eval.matches.json` no mesmo solver Bradley-Terry MLE + Glicko-2 (margens `±66` a `±100` Elo):

| # | Agente | Elo | Glicko-2 (±2RD) | V–E–D | Winrate | ms/turno |
| :-: | :--- | ---: | ---: | :---: | ---: | ---: |
| 1 | **`v3-5000ms-H3`** | **2594** | 2667 ± 160 | 29–4–11 | 70,5% | 4389,1 ms |
| 2 | **`v5-5000ms-H3`** | **2574** | 2642 ± 160 | 28–5–11 | 69,3% | 4424,9 ms |
| 3 | **`v3-2000ms`** | **2504** | 2549 ± 98 | 75–9–40 | 64,1% | 1795,1 ms |
| 4 | **`v5-2000ms`** | **2496** | 2540 ± 98 | 75–8–41 | 63,7% | 1788,7 ms |
| 5 | **`v3-500ms`** | **2338** | 2338 ± 88 | 69–20–67 | 50,6% | 481,5 ms |
| 6 | **`v5-500ms`** | **2321** | 2310 ± 86 | 64–18–74 | 46,8% | 482,5 ms |
| 7 | **`v5-100ms`** | **2170** | 2171 ± 74 | 108–19–101 | 51,5% | 100,3 ms |
| 8 | **`v3-100ms`** | **2128** | 2127 ± 66 | 137–24–131 | 51,0% | 99,6 ms |
| 9 | **`v5-pure`** *(sem busca!)* | **2040** | 2144 ± 80 | 178–9–41 | 80,0% | 0,9 ms |
| 10 | `nnue-v6-100ms` | **1762** | 1742 ± 90 | 80–14–94 | 46,3% | 86,0 ms |
| 11 | `nnue-v5-100ms` | **1762** | 1702 ± 120 | 27–7–62 | 31,8% | 85,0 ms |
| 12 | `v3-pure` *(sem busca)* | **1727** | 1664 ± 78 | 77–8–155 | 33,8% | 0,9 ms |
| 13 | `hardcore` | **1507** | 1450 ± 100 | 65–11–92 | 42,0% | 8,7 ms |
| 14 | `legacy-dificil` | **1000** | 787 ± 176 | 0–4–92 | 2,1% | 0,3 ms |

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

## 5. Próximas Fronteiras (CPU & `gpu_pack v5` pronto para GPU)

### Em CPU (teto já elevado para **`2638 Elo`** em `5s H=3`!)
- O motor C++17 atingiu **`2398 Elo` em `500 ms`**, **`2542 Elo` em `2s`** e **`2638 Elo` (`2712 ± 160` Glicko-2) em `5s H=3`** usando a rede `v3` (`25M` steps).
- O próximo salto acima de **`2750–2900+ Elo`** depende agora da nova geração neural treinada em GPU com **Expert Iteration**.

### Em GPU (`gpu_pack v5` — pronto para `--resume` de `alphastar_v4.pt`!)
Preparamos e validamos integralmente o pacote **`gpu_pack v5`** (testado em `--resume` real sobre `alphastar_v4.pt`, `preflight 5/5` aprovado):
1. **Buffer Expert Iteration gerado em CPU (`gpu_pack/expert_search_buffer.npz`, `1,25 MB`):** `15.930` transições coletadas de `800` partidas reais da busca `alphastar-h2 @ 360 ms` (`~2280+ Elo`), com inversão exata para `(move_bin_64, tgt_3, wep_2, aim_9)` e retorno descontado `G_t` na escala exata do PPO.
2. **Correções de paridade em `engine/native/thorvarium_py.cpp`:** hitbox exata do Buraco Negro (`[+4, +64]` alinhada ao centro do token 11), `10` loadouts diversificados (incluindo `M1`, `Torpedo Triplo` e `Autodestruição`) e tie-breaker suave por HP em timeout (`round > 35`).
3. **Treino estável até `50M–60M` steps (`gpu_pack/train_gpu_league.py`):** Cosine LR schedule (`--lr 2.5e-4 --lr-min 6e-5`), perda mista PPO + R-NaD + KataGo Aux + Expert Iteration (`--expert-weight 0.14` com decaimento suave) e métricas completas (`aux_hp`, `aux_opp`, `aux_len`, `exp_loss`, `lr`) no CSV — já validado em treino real até `42,11M` steps (`AlphaStar v5`, **`2040 Elo` na rede pura**).

### Próxima fronteira exploratória (Estratégias Emergentes — "Fase 2 de Desamarração")
- Caso o objetivo futuro seja incentivar táticas verdadeiramente não-humanas/emergentes (ex.: *ramming* intencional com Escudo na *wrap collision*, *body-blocking* de torpedo, teleporte tático no Buraco Negro e combos inéditos de loadout), o caminho a partir do `v5` (~6h–12h de GPU em blocos `--resume`) é:
  1. Zerar `--expert-weight 0.0` (deixar Self-Play + Exploiters livres da busca atual);
  2. Reduzir o *reward shaping* de HP (4× menor, priorizando vitória/derrota para destravar sacrifícios de 2–3 turnos);
  3. Adicionar um *residual* contínuo `(Δx, Δy, Δtx, Δty)` inicializado em zero sobre os bins do `v5` (mira/posição livres) + co-evolução do loadout pela própria rede.

---

## 6. Ablações e Diagnósticos do Ciclo `AlphaZero v6` (`ThorvariumV6Net`)

### 6.1 O que funcionou e foi validado
- **Runtime C++17 AVX2 (`engine/native/v6_net_cpp.hpp`):** paridade numérica `< 1e-4` contra PyTorch (`value_diff = 2,98e-08`, `q_mat_diff = 1,79e-07`), `1,041 ms/eval` para `small` (`3,73M`) e **`0,282 ms/eval`** para `fast` (`845k`, `3,23 MB`).
- **Destilação GPU (`gpu_pack/distill_v6_fast.py`):** em apenas `74 s` numa `L40S` (`140k` estados, 14 épocas), comprimiu `3,73M → 845k` preservando `kl_pi = 0,196` e `kl_hlv = 0,0264` (acurácia de previsão de vitória `77,1% → 76,4%`).
- **Busca `H=2` seletiva (`vec_eval_pairs_h2`) + shaping reduzido 4×:** elevou a acurácia de previsão de vencedor do `V(s)` em 314 estados decisivos de alto Elo para **`77,1%` (MSE `0,6821`)**, acima de `v5` (`75,5%`, `0,6845`) e `v3` (`71,0%`, `0,7906`), com apenas `6,5M` env steps.

### 6.2 Falhas e armadilhas diagnosticadas (para não repetir)
1. **Latência 6,3× maior na CPU (`1,04 ms` vs `0,165 ms`):** jogar a rede `3,73M` crua na busca de `500 ms` cortou drasticamente a profundidade da árvore (`-23` vs `super-hybrid-v6`, `-76` vs `alphastar-h2` em 60g). **Solução:** sempre destilar para `fast` (`845k`) para busca em CPU.
2. **Crítico Bilinear `Q(s, a1, a2)` sem física (`v6-qsearch`):** perdeu `-98 ± 66 Elo` contra `v5-pure` — não substitui simulação física exata na inferência.
3. **Colapso de candidatos (`1,52 / 4,00` únicos) na Fase 1A:** sem amostragem sem reposição, o `4×4` encolheu para `~1,5×1,5` e travou o aprendizado (`L_pi → 1,56` sem ganho de Elo).
4. **Excesso de ruído uniforme (`eps_mix = 16–35%` + `ent_coef = 0,035`) na Fase 1B:** garantiu `4,00 / 4,00` únicos, mas borrou a política pura (`-114 ± 67 Elo` vs `v5-pure`, causando `-168 Elo` na comparação de seeds da raiz em `500 ms`). **Correção aplicada:** manter apenas a máscara `used_moves` sem reposição (`eps_mix = 0`, `ent_coef = 0,010`).
5. **Escala maior do `V(s)` HL-Gauss (`mean|V| = 0,468` vs `0,339` da `v5`, `+38%`):** exige calibrar `as_value_blend ≈ 0,24` (em vez de `0,35`). Em confirmação de **200 jogos inéditos @ `500 ms`**, `v5` raiz + `v6.5b-fast (0,24)` empatou tecnicamente com `super-hybrid-v6` (`88W-18D-94L`, `48,5%`, `-10 ± 48 Elo`).

---

## 7. Aceleração de `5,31×` da Física C++ (`+189 Elo` em `500 ms` por `$0`) e Ablações de CPU

- **Aceleração bit-a-bit em `resolve_turn` (`thorvarium_native.cpp` + `thorvarium_py.cpp`):** eliminar ~4.000 chamadas redundantes de `std::cos`/`std::sin` por turno via cache de AABB rotacionado por nave + `cos/sin` por projétil + *early-exit* em *post-turn ticks* vazios elevou `500 ms` de `9.397` → **`49.909` simulações/turno (`5,31×`)**. Em **200 jogos inéditos**, entregou **`141W–17D–42L` (`74,8%`, `+189 ± 56 Elo`, `p < 10⁻¹¹`)** (`C0: 82,4%`, `C1: 72,0%`, `C2: 69,7%`).
- **Ablação negativa — `SH_FLAG_REAL_H2_H3` (cortar Stage 1 de `9.397 → 5.331` evals para fazer `1.180` evals `H=2/H=3`):** **`64W–21D–115L` (`37,3%`, `-91 ± 50 Elo`)** em 200 jogos → revertida. Prova que a qualidade da otimização contínua no Stage 1 domina o desempenho em `500 ms`.
- **Ablações neutras (mantidas *opt-in*, `NNUE v7` preservada como padrão):**
  - `WIDE_500 (pop=44, opp=16, top_k=10)`: `101W–11D–88L` (`53,3%`, `+23 ± 49` em 200g).
  - `Geometry-NNUE v8` (`96` features com raycast real de asteroide + Buraco Negro + alvos `v6.5b + v5 + z`): `94W–19D–87L` (`51,7%`, `+12 ± 48` em 200g; forte em `C0 57,4%` e `C1 57,6%`, mas `40,2%` em `C2`).

---

## 8. Física 100% CUDA GPU, Fim da Grade 64-bin, Limite de Políticas Unimodais e Estudo Estatístico Real

### 8.1 Resultados Verificados (`200–400` jogos espelhados `@ 500 ms`)
- **AVX2 FMA + Padé `fast_tanh` no `NnueNet` (`thorvarium_native.cpp`):** `+9,2%–10,2%` extras de simulações/turno (`~5,85×` acumulado na CPU).
- **`E1: h2_weight = 0` (remover Turno 2 discreto `v5` em `500 ms`):** **`207W–23D–170L` (`54,6%`, `+32 ± 34 Elo`, `p = 0,032`)** em **400 jogos inéditos** (`C0:55% C1:53% C2:57%`).
- **Encerramento da linha `V6Net` 64-bin (`8h` Kaggle T4 CUDA, `220M` search_evals):** venceu `v5-pure` pura (`+24` a `+28 Elo`), mas perdeu em `500 ms`: `v6-super` **`-72` a `-94 Elo`**, `v6-dual` **`-61 ± 49 Elo`**.
- **Experimentos `H = 4` contínuo heurístico (`E2`) e Mini-Nash contínuo `4×4` (`E3`):** empataram com `E1` (`+0 ± 48` e `-5 ± 48 Elo`), ambos fortes em `C1` (`56–58%`) mas fracos em `C0/C2` (`43–48%`).
- **Piloto `Phase 4A` na Modal `L40S` (`30 min`, `~$1,00`, `2,32 bilhões` de turnos CUDA em `H = 5`, `116` features, `shaping = 0,0`, `gamma = 0,99`):**
  - `DeepValueNet H=5 (116 feat)` sozinha vs `E1`: `93W–19D–88L` (`+9 ± 48 Elo`, `C1: 54%`).
  - `Phase 4A FULL` (`FastRolloutPolicy AVX2 + DeepValueNet` em `H=5`) vs `E1`: `91W–24D–85L` (`+10 ± 48 Elo`, `C0: 56%`).
- **`DeepVal-E1-116` (`42.620` estados reais de `E1`, `$0` CPU):** recorde absoluto de calibração (**`C0: 72,3%`, `C1: 79,2%` (+23,3% vs `v7`), `C2: 85,2%`, `Turnos 1–3: 68,1%` (+20,5% vs `v7`), `Turnos 8+: 86,7%`**), mas em `H=1 @ 500 ms` empatou (`85W–22D–93L`, `-14 ± 49 Elo`, `C1: 56%`, `C0: 46%`, `C2: 42%`) porque rodar `144` raycasts/folha no Stage 1 reduziu o throughput em `C0/C2`.

### 8.2 Duas Lições Estruturais Definitivas
1. **Política contínua unimodal (MLP `116→64→24`) tem teto estrutural de `~1450 Elo`:** mesmo com Behavior Cloning direto do campeão `E1` e decomposição `Target (3-way) + Lead`, fez `4,2%` vs `hardcore` e `0W–60L` vs `v5-pure` (`move_err = 0,599`) devido ao *mode-averaging* de estratégias mistas de Nash no movimento. Políticas de movimento em jogos simultâneos **precisam ser multimodais** (distribuição sobre direções/modos) e **autoregressivas** para coordenar foco de fogo entre as 3 naves.
2. **Trocar apenas o avaliador escalar em `H = 1` atingiu platô (`±14 Elo`):** `NNUE v9` (`-12`), `DeepVal H5` (`+9`) e `DeepVal E1-116` (`-14`) provam que o próximo salto de Elo exige atacar **como o jogo é jogado** (geração de táticas coordenadas, posicionamento multi-turno, uso das armas/terreno) sem sacrificar o throughput do Stage 1.

### 8.3 Estudo Estatístico Real da Dinâmica de Thorvarium 2 (`315` partidas na CPU, `$0`)
- **Autópsia contra bots mais fracos (`135` jogos):** `E1` fez `45–0` vs `hardcore`, `45–0` vs `v5-pure` e `44–1` vs `evolved-nash`. A **única derrota** ocorreu em `C2` quando o campeão ficou colado na parede (`edge = 9 px`) no Turno 5 e tomou `1.700` de dano em um único turno.
- **Efeito posicional nos 2 turnos seguintes (`t → t+1 + t+2`):**
  - **Encurralamento:** naves perto da borda (`edge < 60 px`, `n = 1.328`) tomam **`558 HP`** em 2 turnos vs **`450 HP`** no centro (`edge > 130 px`, `n = 120`) — **`+24%` mais dano**.
  - **Agrupamento vs Granada:** naves juntas (`< 140 px`, `n = 464`) tomam **`569 HP`** em 2 turnos vs **`480 HP`** espalhadas (`> 260 px`, `n = 595`) — **`+18,5%` mais dano**. (Sem Granada, espalhar demais não reduz dano: `521` juntas vs `600` espalhadas.)
- **Eficiência real das armas (dano médio estimado por tiro):**
  - **Torpedo:** `156,3 HP` curta (`<180 px`) → `116,6` média → `98,8` longa (`>340 px`); `80,1 HP` contra alvo rápido vs `122,9` contra lento; cai para `103,6` em `C1`.
  - **Laser:** **`168,5 HP` curta** e **`122,2 HP` média** (acima do Torpedo!) com `82–86%` de consistência em `C1`.
  - **Triple Torpedo:** `146,6 HP` curta (`100%` acerto) e **`124,3 HP` em `C2`** (`96%`, acima do Torpedo normal!).
  - **Granada:** `80,2 HP` curta (ruim) → `108,5 HP` média (ótimo) → `59,4 HP` contra alvo rápido.
- **Composições de naves:** o pool evoluído de `E1` bateu todos os 6 arquétipos fixos (`3×M5`: `0%`, `3×M1`: `1,7%`, `3×M2 Cloak`: `6,7%`, `Cloak+EMP`: `10%`, `Triple`: `20%`, `Meta 3×M4`: `30%`), com maior resistência em `C1` (`40–45%` para `Triple` e `Meta`).

---

## 9. `ThorNet-v7` (`2723 → ~2760 Elo`), `ThorNet-v8.1` (HL-Gauss + AABB) e Telemetria Científica

### 9.1 Escada Unificada Oficial (`924` partidas espelhadas, `results/bench_v7_ladder.md`, âncora `legacy-dificil = 1000`)

| # | Agente | Elo | Glicko-2 (±2RD) | Latência C++17 | Observação |
| :-: | :--- | ---: | ---: | :---: | :--- |
| **1** | **`v7-500ms`** *(antes de `flags=25`)* | **2723** | **2786 ± 118** | `0,31 ms` | `+48 Elo` sobre `v5-500ms`; escala **`+338 Elo`** de `100 → 500 ms` |
| 2 | `v5-500ms` | **2675** | 2705 ± 118 | `0,96 ms` | Antigo campeão (`880k` params) |
| **3** | **`v7-100ms`** | **2432** | **2447 ± 96** | `0,31 ms` | — |
| 4 | `v5-100ms` | **2411** | 2447 ± 84 | `0,96 ms` | — |
| **5** | **`v7-pure`** *(220k params)* | **2062** | **2062 ± 66** | `0,31 ms` | **`+81 Elo` direto** (`61,5%`, 96g) vs `v5-pure` com **4× menos parâmetros** |
| 6 | `v5-pure` *(880k params)* | **2014** | 2034 ± 62 | `0,96 ms` | `42,1M` steps + Expert Iteration |
| 7 | `v6-pure` *(3,73M params)* | **1977** | 1944 ± 100 | `1,04 ms` | — |
| 8 | `v3-pure` | **1811** | 1813 ± 86 | `0,95 ms` | — |
| 9 | `nnue-v6-100ms` | **1807** | 1809 ± 106 | `86 ms` | — |
| 10 | `v7-bc-pure` *(pré-RL)* | **1776** | 1730 ± 86 | `0,31 ms` | `+267 Elo` de ganho no RL GPU |
| 11 | `hardcore` | **1550** | 1477 ± 102 | `8 ms` | Bot JS |
| 12 | `legacy-dificil` | **1000** | 814 ± 260 | `0,1 ms` | Âncora fixa |

### 9.2 Ablações em CPU (`$0`) e Validação de `ThorNet-v8.1`
- **O que deu certo (mantido):**
  - **Runtime unificado `V7NetCPP` (`engine/native/v7_net_cpp.hpp`)** com `forward_state_pair` em lote (AVX2 2×4 FMA), paridade exata `8e-8`–`9e-7` vs PyTorch e **`0,31 ms/eval` (`~3.200 evals/s`)** em 1 thread — suporta `v7` e `v8` (`HL-Gauss 51 bins` + geometria AABB `half_w/half_h`).
  - **`SH_FLAG_COORD_POLISH | SH_FLAG_NASH_COUNTER` (`flags=25`) no `thornet-v7-h2`:** **`+38 a +41 Elo`** (`60W–13D–47L`, `55,4%` em 120g; positivo nos 3 cenários `C0/C1/C2`) → promovido a padrão (elevando `v7-500ms` para **`~2760 Elo`**).
  - **Laboratório de 8 Cenários Pré-Fabricados (`scripts/tactical_scenarios_lab.js`):** provou ser `4×` mais discriminativo que partidas do Turno 0 (`v7-pure 59,4%` vs `v5-pure 13,5%` contra defensor `100 ms`), mantendo-se estritamente como suíte de diagnóstico offline (sem *distribution shift* no treino).
  - **Telemetria de treino + 4 Snapshots (`metrics_v8.csv`, `eval_probe_samples.npz`, `scripts/analyze_v8_run.py`):** detectou no gate de 25 min (`$0,85`) a causa exata do colapso da `v8.0` antes de investir compute em escala.
- **O que falhou (revertido pela regra de ouro):**
  - **Formações heurísticas fixas (`Pincer + Crossfire + Hammer&Anvil`):** **`-58` a `-70 Elo`** (`40%–41,7%` em 120g) — previsíveis frente à busca física exata.
  - **Anel *Intercept-Disk* (`40..210 px`) + `used_penalty=3,5` / `T=1,60` (`v8.0`):** elevou taxa de turnos sem dano de `36% → 67%` (`140,5` vs `258,4 HP/turno`, `-232 Elo` vs `v7-pure`). Corrigido na `v8.1` (`85 px` + `penalty=0,8` + `T=1,05`).
- **Teto estrutural comprovado (`v8.1`, `16,87M` steps, `225k` params):**
  - Curado `C1` (`C1 MSE = 0,0208`, `99,0%` SignAcc nos probes), venceu `hardcore` (`90,0%`, `C2: 100%`), `v5-pure` (`54,2%`, `+29 Elo`) e `v5-h2 @ 100 ms` (`51,7%`, `C1: 60%`), além de vencer `v7` em `C2` (`60%` pura / `57%` @ 100 ms / `53%` @ 500 ms), empatando no agregado com `v7-h2` (`48,3%` @ 100 ms, `45,8%` @ 500 ms).
  - **Conclusão para o próximo ciclo:** o teto de `~2050` pura / `~2760` @ 500 ms é estrutural do par **`225k` params + professor GPU `4×4` raso (`~2150 Elo`)**. Rompê-lo exigirá **Expert Replay contínuo** durante o RL (não apenas 12 épocas de BC) e/ou **CoordPolish dentro do kernel CUDA** + escala de capacidade (`d=160–192, L=4`).
