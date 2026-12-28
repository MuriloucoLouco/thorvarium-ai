# Arquivo de Abordagens Descontinuadas (`agents/archive/`)

Código preservado para consulta histórica e comparação científica. Estas abordagens foram movidas para fora da liga ativa após benchmarks controlados com o motor nativo C++17 mostrarem que **atingiram teto claro de Elo** ou foram **estritamente dominadas** por sucessores mais fortes e rápidos:

| Arquivo(s) | Melhor Elo medido | Latência | Motivo do arquivamento |
| :--- | ---: | ---: | :--- |
| `sm_mcts.js` (+ teste nativo C++ 3.000 sims) | 1368 Elo | 41,5 ms | Mesmo acelerado 20× em C++, perdeu tanto em Elo quanto em velocidade para `evolved-nash` (1403 Elo em 5,2 ms) e `rhea-do-native` (1574 Elo em 33,7 ms). A discretização de ações limita MCTS puro no espaço contínuo. |
| `neuro_es.js`, `neuro_worker.js` | 1084 Elo | 5,9 ms | Neuroevolução pura sem gradiente (OpenAI-ES) tem alta variância amostral e bateu teto ~490 Elo abaixo dos motores híbridos. |
| `nash_matrix.js` | 1062 Elo | 86,9 ms | Substituído diretamente por `agents/search/evolved_nash.js` (1403 Elo em 5,2 ms). |
| `rhea.js`, `rhea_nash.js` | 1312 Elo | 97,3 ms | Predecessores em JS puro estritamente dominados por `rhea-do-native` (1574 Elo em 33,7 ms). |
| `nnue_search.js`, `nnue_trainer.js`, `nnue_worker.js` | 1380 Elo | 94,2 ms | NNUE v1 em JS substituído por `nnue-v2-native` (1537 Elo em 34,6 ms com inferência C++ inline). |
