# Models Directory

Active production checkpoints loaded by `agents/registry.js`:

- `thornet_v7.json` + `thornet_v7.bin` — **ThorNet-v7** (219,856 params, scalar `tanh` value head, `0.31 ms/eval` in C++17 AVX2). Active champion paired with `Super-Hybrid` (`flags=25`, `~2760 Elo @ 500ms`).
- `thornet_v8_fast.json` + `thornet_v8_fast.bin` — **ThorNet-v8.1** (224,706 params, HL-Gauss 51-bin value head + C1 asteroid AABB geometry, `~2730 Elo @ 500ms`, strongest in C2 black-hole scenarios).
- `nnue_v7.json` — **NNUE v7** (80-feature `CompactMLP`, `~0.005 ms/eval`). Used as the Stage 1 evaluator inside `Super-Hybrid`.
- `evolved_weights.json` — ES-tuned heuristic evaluation weights (`agents/search/tactical_eval.js`).
- `evolved_loadouts.json` — Co-evolved 3-ship loadout pool (`agents/evolution/loadout_coevo.js`).

All historical checkpoints (`alphastar_v1..v5`, `alphazero_v6`, `nnue_v1..v6/v8`, `policy_v1..v3`, BC warm-start checkpoints, `deep_value_*`, `fast_policy_*`) are preserved under `models/legacy/` and remain loadable through `agents/registry.js`.

For the binary weight format (`.json` header + `.bin` IEEE-754 `float32` payload) and full architecture specifications, see [docs/03_NEURAL_ARCHITECTURES.md](../docs/03_NEURAL_ARCHITECTURES.md).
