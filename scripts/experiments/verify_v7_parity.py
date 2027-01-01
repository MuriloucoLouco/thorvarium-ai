"""
Verifica paridade numérica exata (max_abs_diff < 1e-4) entre ThorNetV7 em PyTorch
e o motor C++17 AVX2 (V7NetCPP via thorvarium_native.node):
  - Value scalar
  - Autoregressive 3-ship logits (move 33, tgt 3, lead 9, wep 2)
  - Pooled embedding
  - Latência CPU do forward C++ (ms/eval)

Uso:
  PYTHONPATH=. .venv/bin/python scripts/verify_v7_parity.py [models/thornet_v7.json]
"""
import json
import os
import subprocess
import sys
import numpy as np
import torch

from gpu_pack.thornet_v7 import ThorNetV7, V7_TOKENS, V7_FEAT_DIM


def load_v7_pytorch_from_export(json_path: str) -> ThorNetV7:
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    bin_path = os.path.join(os.path.dirname(os.path.abspath(json_path)), meta["bin_file"])
    flat = np.fromfile(bin_path, dtype=np.float32)
    c = meta["cfg"]
    net = ThorNetV7(
        in_dim=c["in_dim"],
        d_model=c["d_model"],
        n_layers=c["n_layers"],
        n_heads=c["n_heads"],
        ff_dim=c["ff_dim"],
        coord_dim=c["coord_dim"],
    ).eval()
    sd = {}
    for name, info in meta["tensors"].items():
        off = info["offset"]
        ln = info["len"]
        shape = info["shape"]
        sd[name] = torch.from_numpy(flat[off:off + ln].copy()).view(*shape)
    net.load_state_dict(sd, strict=True)
    return net


def main():
    json_path = sys.argv[1] if len(sys.argv) > 1 else "models/thornet_v7.json"
    net = load_v7_pytorch_from_export(json_path)

    node_script = r"""
const { performance } = require('node:perf_hooks');
const { BattleEngine, generate_scenario, mulberry32, WEAPONS } = require('./engine/js/index.js');
const { v7_forward_native } = require('./engine/native/index.js');
const { load_v7_net } = require('./agents/rl/thornet_v7_agent.js');

const jsonPath = process.argv[1];
const net = load_v7_net(jsonPath);
const results = [];
for (const cen of [0, 1, 2]) {
  const rng = mulberry32(12345 + cen * 77);
  const scenario = generate_scenario(cen, rng);
  const ships1 = [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ];
  const ships2 = [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ];
  const eng = new BattleEngine({
    team1_choices: { equipe: 1, raca: 1, scenario, ships: ships1 },
    team2_choices: { equipe: 2, raca: 2, scenario, ships: ships2 },
    version: 'v2',
  });
  for (const team of [1, 2]) {
    const f = v7_forward_native(eng, net.raw_weights, net.cfg, team);
    results.push({
      cen,
      team,
      obs: Array.from(f.obs),
      move_logits: Array.from(f.move_logits),
      tgt_logits: Array.from(f.tgt_logits),
      lead_logits: Array.from(f.lead_logits),
      wep_logits: Array.from(f.wep_logits),
      pooled: Array.from(f.pooled),
      value: f.value,
    });
  }
}

// Benchmark C++ forward latency (500 calls)
const rngB = mulberry32(999);
const scenB = generate_scenario(1, rngB);
const engB = new BattleEngine({
  team1_choices: { equipe: 1, raca: 1, scenario: scenB, ships: [
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ]},
  team2_choices: { equipe: 2, raca: 2, scenario: scenB, ships: [
    { model: 2, arma1: WEAPONS.EMP, arma2: WEAPONS.TORPEDO },
    { model: 3, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.GRENADE },
    { model: 4, arma1: WEAPONS.TORPEDO, arma2: WEAPONS.SHIELD },
  ]},
  version: 'v2',
});
for (let i = 0; i < 20; i++) v7_forward_native(engB, net.raw_weights, net.cfg, 1);
const t0 = performance.now();
const N = 500;
for (let i = 0; i < N; i++) v7_forward_native(engB, net.raw_weights, net.cfg, 1);
const msPerEval = (performance.now() - t0) / N;

process.stdout.write(JSON.stringify({ results, msPerEval }));
"""
    proc = subprocess.run(
        ["node", "-e", node_script, json_path],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)

    max_v = max_p = max_m = max_t = max_l = max_w = 0.0
    for item in payload["results"]:
        obs = torch.tensor(item["obs"], dtype=torch.float32).view(1, V7_TOKENS, V7_FEAT_DIM)
        with torch.no_grad():
            tokens, pooled, val = net.encode(obs)
            opp_alive = obs[:, 3:6, 0] > 0.5
            opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))
            ctx = torch.zeros((1, net.coord_dim), dtype=torch.float32)
            lm_list, lt_list, ll_list, lw_list = [], [], [], []
            for s in range(3):
                lm, lt, ll, lw = net._ship_logits(tokens[:, s], pooled, ctx, opp_alive)
                lm_list.append(lm[0].numpy())
                lt_list.append(lt[0].numpy())
                ll_list.append(ll[0].numpy())
                lw_list.append(lw[0].numpy())
                if s < 2 and obs[0, s, 0].item() > 0.5:
                    im = lm.argmax(-1)
                    it = lt.argmax(-1)
                    il = ll.argmax(-1)
                    iw = lw.argmax(-1)
                    ctx = ctx + net.move_emb(im) + net.tgt_emb(it) + net.lead_emb(il) + net.wep_emb(iw)

        dv = abs(float(val[0].item()) - float(item["value"]))
        dp = float(np.max(np.abs(pooled[0].numpy() - np.array(item["pooled"], dtype=np.float32))))
        dm = float(np.max(np.abs(np.concatenate(lm_list) - np.array(item["move_logits"], dtype=np.float32))))
        dt = float(np.max(np.abs(np.concatenate(lt_list) - np.array(item["tgt_logits"], dtype=np.float32))))
        dl = float(np.max(np.abs(np.concatenate(ll_list) - np.array(item["lead_logits"], dtype=np.float32))))
        dw = float(np.max(np.abs(np.concatenate(lw_list) - np.array(item["wep_logits"], dtype=np.float32))))
        max_v = max(max_v, dv)
        max_p = max(max_p, dp)
        max_m = max(max_m, dm)
        max_t = max(max_t, dt)
        max_l = max(max_l, dl)
        max_w = max(max_w, dw)

    print(f"[PARITY V7] model={json_path} cases={len(payload['results'])}")
    print(f"  max_diff value  = {max_v:.3e}")
    print(f"  max_diff pooled = {max_p:.3e}")
    print(f"  max_diff move   = {max_m:.3e}")
    print(f"  max_diff tgt    = {max_t:.3e}")
    print(f"  max_diff lead   = {max_l:.3e}")
    print(f"  max_diff wep    = {max_w:.3e}")
    print(f"  C++ AVX2 latency = {payload['msPerEval']:.4f} ms/eval ({1000.0/payload['msPerEval']:.0f} evals/s)")

    worst = max(max_v, max_p, max_m, max_t, max_l, max_w)
    assert worst < 1e-4, f"Parity check FAILED: worst_diff={worst:.3e}"
    print("[PARITY V7 PASSED]")


if __name__ == "__main__":
    main()
