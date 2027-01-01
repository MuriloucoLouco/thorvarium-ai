# Resumo Científico: O Que Funcionou, O Que Falhou e Por Quê

> **Regra de ouro do laboratório:** nenhuma ideia entra como padrão sem provar ganho em confronto espelhado A/B na Arena. Os diários cronológicos completos (Atos 1–18 e todas as ablações brutas) ficam preservados em [docs/archive/AI_DEVLOG.md](archive/AI_DEVLOG.md) e [docs/archive/RESEARCH_AND_ABLATIONS.md](archive/RESEARCH_AND_ABLATIONS.md).

---

## 1. Linha do Tempo do Salto de Elo (`1000 → ~2760 Elo`)

Escada unificada ancorada em **`legacy-dificil = 1000`** ([results/bench_v7_ladder.md](../results/bench_v7_ladder.md), 924 partidas espelhadas balanceadas em C0/C1/C2):

| Marco / Geração | Elo | Glicko-2 (±2RD) | O que gerou o salto |
| :--- | ---: | ---: | :--- |
| `legacy-dificil` | **1000** | 814 ± 260 | Bot oficial do servidor (âncora fixa) |
| `hardcore` | **1550** | 1477 ± 102 | Bot leve em JS puro com mini-lookahead `4×2` |
| `nnue-v6-100ms` | **1807** | 1809 ± 106 | Física C++17 + Double Oracle + NNUE `80→128→64→1` |
| `v3-pure` *(Transformer 870k)* | **1811** | 1813 ± 86 | Primeiro Entity Transformer treinado em GPU (`25M` steps) |
| `v5-pure` *(Transformer 880k)* | **2014** | 2034 ± 62 | **Expert Iteration** (destilação de busca C++ de volta na GPU: `+458 Elo` vs `v3-pure`) |
| **`v7-pure` *(ThorNet 220k, 0,31 ms)*** | **2062** | **2062 ± 66** | **Representação Polar Multimodal 33/3/9/2 + AR (`+81 Elo` sobre `v5-pure` com 4× menos params)** |
| `v5-100ms` / `v7-100ms` | **2411 / 2432** | 2447 ± 84 | Física C++ **`5,85×` mais rápida** (`+189 Elo` grátis em CPU) + Super-Hybrid Nash |
| `v5-500ms` | **2675** | 2705 ± 118 | Antigo campeão geral (`AlphaStar v5` + `NNUE v7`) |
| **`v7-500ms` (`flags=1`)** | **2723** | **2786 ± 118** | **`+48 Elo` sobre `v5-500ms`; escala `+338 Elo` de `100 → 500 ms`** |
| **`v7-500ms` (`flags=25`, padrão atual)** | **~2760** | — | **`+38 Elo` extras** verificados em 120g com `NashCounter + CoordPolish` |

---

## 2. O Que Provou Ganho Real (Mantido)

1. **Aceleração bit-exata da física C++17 (`+189 ± 56 Elo` em `500 ms`):** eliminar ~4.000 chamadas redundantes de `cos`/`sin` por turno com cache de AABB multiplicou simulações/turno em **`5,85×`**.
2. **Arquitetura `ThorNet-v7` (`+81 Elo` pura, `+48 Elo` @ 500 ms sobre `v5`):** trocar grade absoluta `64-bin` por **movimento polar relativo multimodal (`33` bins) + alvo relativo (`3`) + lead (`9`) + coordenação AR (`Ship 0→1→2`)** superou uma rede 4× maior e ficou `3,1×` mais rápida na CPU (`0,31 ms/eval`).
3. **Co-Evolução `NashCounter` + Polimento por Coordenadas `CoordPolish` (`flags=25`, `+38` a `+41 Elo` em 120g):** evoluir contra-respostas do oponente contra nossa mistura de Nash + polimento fino nave-a-nave vence nos 3 cenários (`C0/C1/C2`).
4. **Expert Iteration (`+458 Elo` pura na `v5`):** destilar jogadas reais da busca C++ de volta na GPU é historicamente a alavanca mais poderosa do projeto.
5. **Telemetria completa + 4 snapshots + 8 Cenários Pré-Fabricados (`tactical_scenarios_lab.js`):** permitiram diagnosticar bugs invisíveis em jogos do Turno 0 (como regressão em `C1` e excesso de ruído na `v8.0`) gastando menos de `$1` na nuvem.

---

## 3. O Que Falhou em Ablação A/B (Lições para Não Repetir)

| Ideia testada | Resultado medido | Por que falhou |
| :--- | :---: | :--- |
| **Política contínua unimodal (`FastRolloutPolicy`, 9k)** | `0–60` vs `v5-pure` (`4%` vs `hardcore`) | ***Mode-averaging* de Nash:** em jogos simultâneos, a média entre esquivar para cima e para baixo é ficar parado. |
| **Crítico Bilinear `Q(s,a1,a2)` sem física (`v6-qsearch`)** | `-98 ± 66 Elo` vs `v5-pure` | Aproximação neural da matriz não substitui simulação física exata de 24 sub-frames. |
| **Cortar Stage 1 para fazer mais `H=2`/`H=3` (`SH_FLAG_REAL_H2_H3`)** | `-91 ± 50 Elo` (200g) | Em espaço contínuo, qualidade dos candidatos do Stage 1 domina o desempenho em `500 ms`. |
| **Formações heurísticas fixas (`Pincer + Crossfire + Hammer`)** | `-58` a `-70 Elo` (120g) | Regras rígidas são previsíveis e cegas às colisões exatas dos projéteis; a busca física + Nash descobre táticas superiores. |
| **Anel de mira *Intercept-Disk* (`40..210 px`) + `used_penalty=3,5` (`v8.0`)** | `-232 Elo` vs `v7-pure` (`67%` turnos sem dano) | Anel largo demais errava quase o dobro dos tiros (`140` vs `258 HP/turno`) e ruído alto induziu ciclo passivo no self-play. |

---

## 4. O Teto Atual e o Próximo Salto

O experimento controlado **`v7` (`220k`, `22M` steps) vs `v8.1` (`225k`, `16,9M` steps, HL-Gauss 51 bins + AABB de asteroides)** provou um limite estrutural claro:
- A `v8.1` curou `C1` (`MSE = 0,0208`), bateu `v5-pure` (`54,2%`), bateu `v5-h2 @ 100 ms` (`51,7%`, `C1: 60%`) e venceu `v7` no Buraco Negro (`C2: 60%` pura / `57%` @ 100 ms), mas ambas estacionaram no **mesmo teto global (`~2050` pura / `~2750` @ 500 ms)**.
- **Para romper `2200+` pura e `2900+` @ 500 ms**, o próximo passo não é ajustar loss/LR — é **elevar o teto do professor durante o RL**: manter *Expert Replay* contínuo do campeão `2760 Elo` durante todo o treino em GPU, rodar `CoordPolish` direto no kernel CUDA e escalar capacidade (`d=160–192, L=4`).
