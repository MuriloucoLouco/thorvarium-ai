# `scripts/` — Ferramentas de Benchmark, Diagnóstico e Validação

Os scripts estão divididos em **ferramentas gerais ativas** (na raiz de `scripts/`) e **experimentos históricos/pontuais** (em `scripts/experiments/`, preservados para reprodutibilidade).

## Scripts Principais (Ativos)

| Script | O que faz | Exemplo de uso |
| :--- | :--- | :--- |
| `bench_v7_ladder.js` | **Escada unificada de Elo + Glicko-2 (±2RD)** ancorada em `legacy-dificil = 1000`, comparando gerações puras (`v3`, `v5`, `v6`, `v7`) e busca (`100 ms` / `500 ms`). | `node scripts/bench_v7_ladder.js --workers 4 --threads 1 --save results/bench_v7_ladder.md` |
| `tactical_scenarios_lab.js` | **Bateria de 8 cenários pré-fabricados ("puzzles")** de meio/fim de jogo (Pinça 3v1, Parede 3v2, Fuga 2v3, Asteroides C1, Buraco Negro C2, EMP+Burst, Cloak, 2v2 simétrico). | `node scripts/tactical_scenarios_lab.js` |
| `autopsy_v7_tactics.js` | **Autópsia comportamental** de partidas reais: mede taxa de esquiva/erro, dano por tiro, ângulo de cerco das 3 naves, tempo na parede e uso de armas. | `node scripts/autopsy_v7_tactics.js` |
| `bench_arsenal_matrix.js` | Testa 8 arquétipos de composição/armas (`Laser`, `EMP`, `Cloak`, `Triple`, `TorpGran`, etc.) separadamente em `C0`, `C1` e `C2`. | `node scripts/bench_arsenal_matrix.js` |
| `collect_v8_expert.js` | Coleta partidas reais da busca C++ em CPU e exporta o dataset binário nativo `v8` para *Expert Iteration*. | `node scripts/collect_v8_expert.js --games 640 --budget 90` |
| `analyze_v8_run.py` | **Analisador pós-treino offline** para telemetria do Modal (`metrics_v8.csv`, `eval_probe_samples.npz` e curva dos 4 snapshots na Arena CPU). | `PYTHONPATH=. .venv/bin/python scripts/analyze_v8_run.py results/v8_telemetry` |
| `verify_v7_parity.py` / `verify_v8_parity.py` | Verifica paridade numérica exata (`< 1e-4`) entre PyTorch e o motor C++17 AVX2 (`V7NetCPP`) e mede latência por avaliação. | `PYTHONPATH=gpu_pack:. .venv/bin/python scripts/verify_v8_parity.py` |
| `bench_engine.js` | Mede velocidade bruta (turnos/segundo) da física JS vs C++17 nativo. | `node scripts/bench_engine.js` |

## `scripts/experiments/` (Histórico e Ablações Pontuais)
Contém scripts de rodadas anteriores (`bench_v3_eval.js`, `bench_v4_eval.js`, `bench_v6_eval.js`, `bench_v7_formations_ab.js`, `tune_v7_search.js`, `diagnose_v7.js`, `bench_sm_mcts.js`, etc.) preservados intactos para consulta e reprodução de ablações documentadas em [docs/RESEARCH_SUMMARY.md](../docs/RESEARCH_SUMMARY.md).
