"""
Numerical parity verifier (< 1e-4) between PyTorch ThorNet (v7 scalar tanh and
v8 HL-Gauss 51 bins + obstacle AABB) and the C++17 AVX2 native runtime.

Verifies both exported production checkpoints (models/thornet_v7.json and
models/thornet_v8_fast.json) and freshly exported fast/large presets.
"""
import json
import os
import subprocess
import tempfile
import numpy as np
import torch

from gpu_pack.thornet import ThorNet, TOKENS, FEAT_DIM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODE_DRIVER = r"""
const { performance } = require('node:perf_hooks');
const { BattleEngine, generate_scenario, mulberry32, WEAPONS } = require('./engine/js/index.js');
const { v7_forward_native } = require('./engine/native/index.js');
const { load_v7_net } = require('./agents/rl/thornet_v7_agent.js');

const jsonPath = process.argv[1];
const net = load_v7_net(jsonPath);
const results = [];
for (const cen of [0, 1, 2]) {
  const rng = mulberry32(22345 + cen * 77);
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
      cen, team,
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
for (let i = 0; i < 10; i++) v7_forward_native(engB, net.raw_weights, net.cfg, 1);
const N = 200;
const t0 = performance.now();
for (let i = 0; i < N; i++) v7_forward_native(engB, net.raw_weights, net.cfg, 1);
const msPerEval = (performance.now() - t0) / N;

process.stdout.write(JSON.stringify({ results, msPerEval }));
"""


def verify_export(label: str, net: ThorNet, json_path: str):
    net.eval()
    proc = subprocess.run(["node", "-e", NODE_DRIVER, json_path], cwd=ROOT, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)

    max_v = max_p = max_m = max_t = max_l = max_w = 0.0
    c1_geom_ok = False
    for item in payload["results"]:
        obs = torch.tensor(item["obs"], dtype=torch.float32).view(1, TOKENS, net.in_dim)
        if item["cen"] == 1 and obs[0, 6, 3].item() > 0.01 and obs[0, 6, 4].item() > 0.01:
            c1_geom_ok = True
        with torch.no_grad():
            tokens, pooled, _, val = net.encode(obs)
            opp_alive = obs[:, 3:6, 0] > 0.5
            opp_alive = torch.where(opp_alive.any(dim=-1, keepdim=True), opp_alive, torch.ones_like(opp_alive))
            ctx, _ = net.get_init_ctx(pooled)
            lm_list, lt_list, ll_list, lw_list = [], [], [], []
            for s in range(3):
                lm, lt, ll, lw = net._ship_logits(tokens[:, s], pooled, ctx, opp_alive)
                lm_list.append(lm[0].numpy())
                lt_list.append(lt[0].numpy())
                ll_list.append(ll[0].numpy())
                lw_list.append(lw[0].numpy())
                if s < 2 and obs[0, s, 0].item() > 0.5:
                    im, it, il, iw = lm.argmax(-1), lt.argmax(-1), ll.argmax(-1), lw.argmax(-1)
                    ctx = ctx + net.move_emb(im) + net.tgt_emb(it) + net.lead_emb(il) + net.wep_emb(iw)

        max_v = max(max_v, abs(float(val[0].item()) - float(item["value"])))
        max_p = max(max_p, float(np.max(np.abs(pooled[0].numpy() - np.array(item["pooled"], dtype=np.float32)))))
        max_m = max(max_m, float(np.max(np.abs(np.concatenate(lm_list) - np.array(item["move_logits"], dtype=np.float32)))))
        max_t = max(max_t, float(np.max(np.abs(np.concatenate(lt_list) - np.array(item["tgt_logits"], dtype=np.float32)))))
        max_l = max(max_l, float(np.max(np.abs(np.concatenate(ll_list) - np.array(item["lead_logits"], dtype=np.float32)))))
        max_w = max(max_w, float(np.max(np.abs(np.concatenate(lw_list) - np.array(item["wep_logits"], dtype=np.float32)))))

    worst = max(max_v, max_p, max_m, max_t, max_l, max_w)
    print(
        f"[PARITY {label:20s}] max_err={worst:.2e} "
        f"(v={max_v:.2e} m={max_m:.2e} t={max_t:.2e} l={max_l:.2e} w={max_w:.2e}) "
        f"| C++={payload['msPerEval']:.3f} ms/eval | c1_aabb={c1_geom_ok}"
    )
    assert worst < 1e-4, f"Parity failed for {label}: worst={worst}"
    if net.version >= 8:
        assert c1_geom_ok, "C1 asteroid half_w/half_h missing in token 6 for v8"


def main():
    for name, rel in [
        ("prod-v7", "models/thornet_v7.json"),
        ("prod-v8-fast", "models/thornet_v8_fast.json"),
        ("prod-v9-medium", "models/thornet_v9_medium.json"),
        ("prod-v10-fast", "models/thornet_v10_fast.json"),
    ]:
        full = os.path.join(ROOT, rel)
        if os.path.exists(full):
            net = ThorNet.load_from_export(full)
            verify_export(name, net, full)

    with tempfile.TemporaryDirectory() as tmpdir:
        for version, preset in [(7, "fast"), (8, "fast"), (9, "medium"), (10, "fast"), (10, "medium")]:
            torch.manual_seed(42 + version * 10)
            net = ThorNet.from_preset(preset, version=version).eval()
            jp = os.path.join(tmpdir, f"v{version}_{preset}.json")
            net.export_binary(jp)
            verify_export(f"fresh-v{version}-{preset}", net, jp)

    print("ALL PARITY CHECKS PASSED (< 1e-4).")


if __name__ == "__main__":
    main()
