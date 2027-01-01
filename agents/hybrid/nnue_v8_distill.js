'use strict';

/**
 * Geometry-NNUE v8 (96 -> 160 -> 80 -> 1, ~28.4k params, ~6 µs/eval em C++ AVX2):
 *   - 96 features (80 v3 + 16 geométricas: velocidades, linha de visão livre por asteroide,
 *     distância ao Buraco Negro e naves em alcance de abate em 1 turno).
 *   - Coleta estados reais de partidas `super-hybrid-v6` + `v5-pure` nos 3 cenários.
 *   - Rotula cada estado com o ensemble: resultado real `z` + `v6.5b` (77.1% HL-Gauss H=2) + `v5`.
 *   - Treina com PyTorch em CPU (16 threads, AdamW + Cosine LR) e exporta para `models/nnue_v8.json`.
 */

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const { BattleEngine, WEAPONS, generate_scenario, mulberry32 } = require('../../engine/js/index.js');
const { is_native_available, alphastar_forward_native, v6_forward_native } = require('../../engine/native/index.js');
const { load_alphastar_net, decode_alphastar_plan } = require('../rl/alphastar_net.js');
const { load_v6_net } = require('../rl/alphazero_v6_agent.js');
const { create_super_hybrid_agent } = require('../rl/alphastar_agent.js');
const { pick_evolved_loadout } = require('../search/evolved_nash.js');
const { FEATURE_DIM_V4, extract_state_features_v4 } = require('./nn_core.js');
const { DEFAULT_LOADOUTS_MODEL_PATH } = require('../evolution/loadout_coevo.js');
const { DEFAULT_NNUE_V7_MODEL_PATH } = require('./nnue_v7_distill.js');

const ROOT_DIR = path.join(__dirname, '..', '..');
const DEFAULT_NNUE_V8_MODEL_PATH = path.join(ROOT_DIR, 'models', 'legacy', 'nnue_v8.json');
const V5_PATH = path.join(ROOT_DIR, 'models', 'legacy', 'alphastar_v5.json');
const V6_PATH = path.join(ROOT_DIR, 'models', 'legacy', 'alphazero_v6.json');

const DIVERSE_LOADOUTS = [
  {
    cenario: 2,
    ships: [
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    cenario: 1,
    ships: [
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.LASER, arma2: WEAPONS.GRENADE },
    ],
  },
  {
    cenario: 0,
    ships: [
      { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
      { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
    ],
  },
  {
    cenario: 2,
    ships: [
      { model: 2, arma1: WEAPONS.CLOAK, arma2: WEAPONS.TORPEDO },
      { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
      { model: 5, arma1: WEAPONS.GRENADE, arma2: WEAPONS.SHIELD },
    ],
  },
];

function choose_loadout(equipe, rng, evolved) {
  if (evolved && rng() < 0.75) {
    const out = pick_evolved_loadout(evolved, equipe, rng);
    const r = rng();
    out.scenario = generate_scenario(r < 0.34 ? 0 : r < 0.67 ? 1 : 2, rng);
    return out;
  }
  const tpl = DIVERSE_LOADOUTS[Math.floor(rng() * DIVERSE_LOADOUTS.length)];
  return {
    equipe,
    raca: rng() < 0.5 ? 1 : 2,
    scenario: generate_scenario(tpl.cenario, rng),
    ships: tpl.ships.map((s) => ({ ...s })),
  };
}

if (!isMainThread && require.main === module) {
  const { jobs, evolved_loadouts, search_budget_ms } = workerData;
  const net5 = load_alphastar_net(V5_PATH);
  const net6 = fs.existsSync(V6_PATH) ? load_v6_net(V6_PATH) : null;
  const sh_agent = create_super_hybrid_agent({
    model_path: V5_PATH,
    nnue_model_path: DEFAULT_NNUE_V7_MODEL_PATH,
    nn_blend: 0.45,
    as_value_blend: 0.35,
    h2_weight: 0.32,
    pop_size: 28,
    top_k: 8,
    threads: 1,
    flags: (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4),
    evolved_loadouts,
  });

  const rowsX = [];
  const rowsY = [];

  for (const job of jobs) {
    const rng = mulberry32(job.seed);
    const c1 = choose_loadout(1, rng, evolved_loadouts);
    const c2 = choose_loadout(2, rng, evolved_loadouts);
    c2.scenario = c1.scenario;
    const eng = new BattleEngine({ team1_choices: c1, team2_choices: c2, version: 'v2' });

    const traj = [];
    const temp = rng() < 0.35 ? 0.15 : rng() < 0.75 ? 0.55 : 0.90;
    const is_search = job.mode === 'search';

    for (let t = 0; t < 28 && !eng.outcome; t += 1) {
      const o1 = alphastar_forward_native(eng, net5.raw_weights, 1);
      const o2 = alphastar_forward_native(eng, net5.raw_weights, 2);
      const v5 = 0.5 * (o1.value - o2.value);
      let v6 = v5;
      if (net6) {
        const q1 = v6_forward_native(eng, net6.raw_weights, net6.cfg, 1);
        const q2 = v6_forward_native(eng, net6.raw_weights, net6.cfg, 2);
        v6 = 0.5 * (q1.value - q2.value);
      }

      if (t >= 1) {
        traj.push({
          f1: extract_state_features_v4(eng, 1),
          f2: extract_state_features_v4(eng, 2),
          v5,
          v6,
        });
      }

      let m1;
      let m2;
      if (is_search) {
        m1 = sh_agent.plan_turn(eng, 1, { time_budget_ms: search_budget_ms, seed: job.seed * 31 + t * 2, rng });
        m2 = sh_agent.plan_turn(eng, 2, { time_budget_ms: search_budget_ms, seed: job.seed * 31 + t * 2 + 1, rng });
      } else {
        m1 = decode_alphastar_plan(eng, 1, o1, { temp, rng, net: net5 });
        m2 = decode_alphastar_plan(eng, 2, o2, { temp, rng, net: net5 });
      }
      eng.resolve_turn(m1, m2);
    }

    const z1 = eng.outcome === 'team1' || eng.outcome === 'team1_win' ? 1.0 : eng.outcome === 'team2' || eng.outcome === 'team2_win' ? -1.0 : 0.0;
    const reps = is_search ? 2 : 1;
    for (const step of traj) {
      const y1 = 0.40 * z1 + 0.35 * Math.tanh(step.v6 * 0.85) + 0.25 * Math.tanh(step.v5 * 0.72);
      for (let r = 0; r < reps; r += 1) {
        rowsX.push(step.f1, step.f2);
        rowsY.push(y1, -y1);
      }
    }
  }

  const N = rowsY.length;
  const flatX = new Float32Array(N * FEATURE_DIM_V4);
  for (let i = 0; i < N; i += 1) flatX.set(rowsX[i], i * FEATURE_DIM_V4);
  const flatY = Float32Array.from(rowsY);
  parentPort.postMessage({ flatX, flatY }, [flatX.buffer, flatY.buffer]);
} else {
  async function distill_nnue_v8({
    search_games = 320,
    pure_games = 2200,
    search_budget_ms = 60,
    workers = Math.min(8, os.cpus().length),
    out_path = DEFAULT_NNUE_V8_MODEL_PATH,
  } = {}) {
    if (!is_native_available()) throw new Error('Addon nativo C++ necessário');
    const evolved_loadouts = fs.existsSync(DEFAULT_LOADOUTS_MODEL_PATH)
      ? JSON.parse(fs.readFileSync(DEFAULT_LOADOUTS_MODEL_PATH, 'utf8'))
      : null;

    const jobs = [];
    for (let i = 0; i < search_games; i += 1) jobs.push({ mode: 'search', seed: 500000 + i * 17 });
    for (let i = 0; i < pure_games; i += 1) jobs.push({ mode: 'pure', seed: 600000 + i * 19 });

    const buckets = Array.from({ length: workers }, () => []);
    jobs.forEach((j, idx) => buckets[idx % workers].push(j));

    const t0 = performance.now();
    console.log(`[nnue_v8] Coletando ${search_games} jogos super-hybrid (@${search_budget_ms}ms) + ${pure_games} jogos pure em ${workers} workers...`);
    const parts = await Promise.all(
      buckets.map(
        (chunk) =>
          new Promise((resolve, reject) => {
            const w = new Worker(__filename, {
              workerData: { jobs: chunk, evolved_loadouts, search_budget_ms },
            });
            w.on('message', resolve);
            w.on('error', reject);
          })
      )
    );

    let totalN = 0;
    for (const p of parts) totalN += p.flatY.length;
    const allX = new Float32Array(totalN * FEATURE_DIM_V4);
    const allY = new Float32Array(totalN);
    let off = 0;
    for (const p of parts) {
      allX.set(p.flatX, off * FEATURE_DIM_V4);
      allY.set(p.flatY, off);
      off += p.flatY.length;
    }
    console.log(`[nnue_v8] Coletadas ${totalN.toLocaleString()} amostras (96 features) em ${((performance.now() - t0) / 1000).toFixed(1)}s`);

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'thor-nnue8-'));
    try {
      const xPath = path.join(tmpDir, 'X.bin');
      const yPath = path.join(tmpDir, 'Y.bin');
      fs.writeFileSync(xPath, Buffer.from(allX.buffer));
      fs.writeFileSync(yPath, Buffer.from(allY.buffer));

      const pyBin = path.join(ROOT_DIR, '.venv', 'bin', 'python');
      const pyCode = `
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(min(12, ${os.cpus().length}))
torch.manual_seed(42)
X = np.fromfile(${JSON.stringify(xPath)}, dtype=np.float32).reshape(-1, 96)
Y = np.fromfile(${JSON.stringify(yPath)}, dtype=np.float32)
N = len(Y)
perm = np.random.default_rng(42).permutation(N)
n_val = max(2000, N // 10)
X_val, Y_val = torch.from_numpy(X[perm[:n_val]]), torch.from_numpy(Y[perm[:n_val]])
X_tr, Y_tr = torch.from_numpy(X[perm[n_val:]]), torch.from_numpy(Y[perm[n_val:]])

class NnueMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(96, 160)
        self.l2 = nn.Linear(160, 80)
        self.l3 = nn.Linear(80, 1)
    def forward(self, x):
        x = torch.tanh(self.l1(x))
        x = torch.tanh(self.l2(x))
        return torch.tanh(self.l3(x)).squeeze(-1)

m = NnueMLP()
opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=2e-4)
epochs = 45
bs = 1024
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
best_mse = 1e9
best_sd = None
for ep in range(1, epochs + 1):
    m.train()
    idx = torch.randperm(len(Y_tr))
    for i in range(0, len(Y_tr), bs):
        bi = idx[i:i+bs]
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(m(X_tr[bi]), Y_tr[bi])
        loss.backward()
        opt.step()
    sched.step()
    if ep % 5 == 0 or ep == epochs:
        m.eval()
        with torch.no_grad():
            vp = m(X_val)
            vmse = float(F.mse_loss(vp, Y_val).item())
            sacc = float(((vp > 0) == (Y_val > 0)).float().mean().item()) * 100.0
            if vmse < best_mse:
                best_mse = vmse
                best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
            print(f"[nnue_v8 ep={ep:2d}/{epochs}] val_mse={vmse:.4f} sign_acc={sacc:.2f}%")

m.load_state_dict(best_sd)
flat = []
for l in [m.l1, m.l2, m.l3]:
    flat.append(l.weight.detach().numpy().reshape(-1))
    flat.append(l.bias.detach().numpy().reshape(-1))
params = np.round(np.concatenate(flat).astype(np.float64), 4).tolist()
out = {
    "version": 8,
    "feature_dim": 96,
    "samples": int(N),
    "val_mse": round(best_mse, 5),
    "network": {"sizes": [96, 160, 80, 1], "param_count": len(params), "params": params},
}
with open(${JSON.stringify(out_path)}, "w", encoding="utf-8") as f:
    json.dump(out, f)
print(f"[nnue_v8] Salvo em ${out_path} ({len(params)} params, best val_mse={best_mse:.4f})")
`;
      execFileSync(pyBin, ['-c', pyCode], { stdio: 'inherit' });
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  if (require.main === module) {
    distill_nnue_v8().catch((err) => {
      console.error(err);
      process.exit(1);
    });
  }

  module.exports = { DEFAULT_NNUE_V8_MODEL_PATH, distill_nnue_v8 };
}
