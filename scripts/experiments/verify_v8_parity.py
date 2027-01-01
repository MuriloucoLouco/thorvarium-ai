"""
Verifica paridade numérica exata (< 1e-4) entre ThorNetV8 (fast ~225k e large ~1.22M,
HL-Gauss 51 bins + geometria de asteroides half_w/half_h) em PyTorch e o motor C++17 AVX2.
"""
import json
import os
import subprocess
import tempfile
import numpy as np
import torch

from gpu_pack.thornet_v8 import ThorNetV8, V8_TOKENS, V8_FEAT_DIM


def check_preset(preset: str):
    torch.manual_seed(42 if preset == "fast" else 99)
    net = ThorNetV8.from_preset(preset).eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, f"v8_{preset}.json")
        net.export_binary(json_path, meta={"preset": preset})

        node_script = r"""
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
        proc = subprocess.run(["node", "-e", node_script, json_path], capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout)

        max_v = max_p = max_m = max_t = max_l = max_w = 0.0
        c1_geom_ok = False
        for item in payload["results"]:
            obs = torch.tensor(item["obs"], dtype=torch.float32).view(1, V8_TOKENS, V8_FEAT_DIM)
            if item["cen"] == 1:
                # Verify asteroid AABB half_w / half_h are populated in token 6!
                if obs[0, 6, 3].item() > 0.01 and obs[0, 6, 4].item() > 0.01:
                    c1_geom_ok = True
            with torch.no_grad():
                tokens, pooled, _, val = net.encode(obs)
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
            f"[PARITY V8:{preset:5s}] params={net.count_params():,} | "
            f"val={max_v:.2e} pool={max_p:.2e} mv={max_m:.2e} tg={max_t:.2e} ld={max_l:.2e} wp={max_w:.2e} | "
            f"c1_aabb_ok={c1_geom_ok} | latency={payload['msPerEval']:.3f}ms ({1000.0/payload['msPerEval']:.0f} evals/s)"
        )
        assert c1_geom_ok, "C1 asteroid half_w/half_h geometry missing!"
        assert worst < 1e-4, f"V8:{preset} parity FAILED: worst={worst:.3e}"


if __name__ == "__main__":
    check_preset("fast")
    check_preset("large")
    print("[PARITY V8 PASSED]")
