# Models Directory

Stores trained parameter files and tuned configuration weights loaded by `agents/registry.js`.

## Layout

- **Top level (`models/`):** Active weight files currently wired into default agent configurations (neural network weights, compact MLP evaluators, evolved heuristic weights, and evolved fleet loadouts).
- **`models/legacy/`:** Preserved weights from earlier experimental generations. They remain loadable through `agents/registry.js` for historical comparisons and regression checks.

## File Formats

- **`<name>.json` + `<name>.bin`:** Format used by C++17 native neural runtimes. The `.bin` file is a flat little-endian IEEE-754 `float32` tensor buffer; the `.json` file is its header describing version, architecture configuration, and tensor offsets/shapes. See [docs/architecture.md](../docs/architecture.md#5-native-weight-serialization-convention).
- **Standalone `.json`:** Used for small MLP evaluators (`agents/hybrid/nn_core.js`), evolved heuristic weights, and evolved fleet loadout pools.

Details on the specific model architectures represented by the current weight files are documented in [docs/research/neural_models.md](../docs/research/neural_models.md).
