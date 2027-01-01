# Guia dos Modelos e Evolução das Arquiteturas

Este documento explica **cada família de modelo neural** do repositório, o motivo de existir, sua estrutura interna e o papel de cada arquivo em `models/`.

---

## 1. Como funciona o formato `.json` + `.bin`

No `thorvarium-ai`, treinamos redes grandes em **PyTorch (Python/GPU)** e executamos em **C++17 AVX2 (Node.js/CPU)** sem nenhuma dependência de Python em produção:

1. Durante o export (`export_binary()`), todos os pesos `float32` da rede são concatenados em um único arquivo binário contínuo (`.bin`).
2. Um arquivo `.json` com o mesmo nome guarda o **manifesto**: hiperparâmetros da arquitetura (`d_model`, `n_layers`, `n_heads`, `value_bins`, etc.), metadados do treino (`iter`, `steps`, `evals`) e o `offset` + `shape` de cada tensor no `.bin`.
3. Em runtime, o Node.js lê o `.bin` em um `Float32Array` e passa o ponteiro direto para o C++ via N-API (`engine/native/v7_net_cpp.hpp`, `alphastar_cpp.hpp`, `v6_net_cpp.hpp`).

---

## 2. Comparação das Arquiteturas Neurais

| Família | Parâmetros | Latência C++17 | Entrada | Espaço de Ação | Cabeça de Valor | Status |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`NNUE v7`** (`models/nnue_v7.json`) | `18,7k` | `~0,005 ms` | `80` features fixas | Nenhuma (só avalia estado) | Escalar `tanh` | **Ativo (Stage 1 padrão)** |
| **`AlphaStar v5`** (`models/alphastar_v5.*`) | `880k` | `0,96 ms` | `12×20` tokens | Grade absoluta `64` bins + `3` alvos + `9` leads + `2` armas (AR) | Escalar `tanh` + cabeças auxiliares KataGo | Histórico (ex-campeão, `2675 Elo @ 500 ms`) |
| **`AlphaZero v6`** (`models/alphazero_v6*`) | `3,73M` / `845k` | `1,04 ms` / `0,28 ms` | `12×20` tokens | Grade `64` bins + AR | **HL-Gauss 51 bins** + Crítico Bilinear `Q(s,a1,a2)` | Experimental (64-bin perdeu `-61` a `-94 Elo` em `500 ms`) |
| **`DeepValue / FastPolicy`** (`deep_value_*`, `fast_policy_*`) | `55k` / `9k` | `~0,03 ms` | `116` features (com 144 raycasts) | Contínuo unimodal `(x,y,tx,ty)` | Escalar `tanh` | Experimental (provou teto de *mode-averaging* em políticas unimodais) |
| **`ThorNet-v7`** (`models/thornet_v7.*`) | **`220k`** | **`0,31 ms`** | **`12×24` tokens** (com velocidade, mobilidade e cobertura) | **Polar multimodal `33` bins** (parado + 16 dirs × 2 raios) + `3` alvos + `9` leads (`85 px`) + `2` armas (AR) | Escalar `tanh` | **Campeão Atual (`2062 Elo` pura / `~2760 Elo @ 500 ms`)** |
| **`ThorNet-v8.1`** (`models/thornet_v8_fast.*`) | **`225k`** | **`0,31 ms`** | **`12×24` tokens + AABB `(half_w, half_h)` de asteroides/BH** | Igual `ThorNet-v7` (`33/3/9/2` AR) | **HL-Gauss 51 bins** | **Ativo Experimental** (cura `C1`, vence `v7` em `C2: 60%`, empata no geral) |

---

## 3. Por que o `ThorNet-v7` superou modelos 4× maiores?

A mudança de `AlphaStar v5` (`880k`) para `ThorNet-v7` (`220k`) não foi "uma rede maior" — foi uma **mudança de representação**:

1. **Movimento Polar Relativo (`33` bins) em vez de Grade Absoluta da Arena (`64` bins):**
   - Na `v5`/`v6`, a rede precisava adivinhar qual das 64 células da tela ficava perto da nave. Na `v7`, o movimento é sempre relativo à própria nave: `0` = ficar parado, `1..16` = 16 direções a `50%` da velocidade, `17..32` = 16 direções a `100%` da velocidade.
   - Isso elimina *mode-averaging* (a política pode misturar 50% norte / 50% sul para esquivar) e generaliza para qualquer ponto do mapa.
2. **Entrada mais rica (`12×24` tokens ordenados por HP):**
   - Cada nave recebe velocidade anterior `(prev_dx, prev_dy)`, `safe_mobility` (fração de 24 raios livres de parede/obstáculo) e `cover_ratio` (cobertura de linha de visão por asteroides).
   - Na `v8`, os tokens de asteroides (`6..10`) e buraco negro (`11`) ganharam ainda as dimensões reais `(half_w, half_h)` da caixa de colisão (AABB).
3. **3,1× mais rápido na CPU (`0,31 ms` vs `0,96 ms`):**
   - Em `500 ms` de busca, o `ThorNet-v7` faz o **dobro de simulações no Stage 1** que o `v5` e entrega sementes multimodais mais limpas, escalando **`+338 Elo`** de `100 ms → 500 ms` (contra `+247 Elo` da `v5`).

---

## 4. Como carregar ou testar qualquer modelo na prática

```bash
# Testar ThorNet-v7 puro (0,31 ms, sem busca) ou com busca (500 ms)
node scripts/bench_v7_ladder.js --workers 4 --threads 1

# Testar ThorNet-v8.1 contra v7 e v5
THORVARIUM_V7_MODEL=models/thornet_v8_fast.json node scripts/tactical_scenarios_lab.js

# Verificar paridade numérica exata PyTorch x C++17 AVX2
PYTHONPATH=. .venv/bin/python scripts/verify_v7_parity.py models/thornet_v7.json
PYTHONPATH=gpu_pack:. .venv/bin/python scripts/verify_v8_parity.py
```
