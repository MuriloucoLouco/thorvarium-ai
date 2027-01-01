"""
Verifica paridade numérica exata (max_abs_diff < 1e-4) entre ThorvariumV6Net em PyTorch
e o motor C++17 AVX2 (V6NetCPP via thorvarium_native.node):
  - HL-Gauss value scalar
  - Autoregressive 3-ship logits (move, tgt, wep, aim)
  - Pooled embedding
  - Bilinear Q(s, a_my, a_opp) matrix [K, M]
  - Latência CPU do forward C++ (ms/eval)

Uso:
  PYTHONPATH=. .venv/bin/python scripts/verify_v6_parity.py [caminho/para/alphazero_v6.pt]
"""

import json
import os
import subprocess
import sys
import tempfile
import numpy as np
import torch

from gpu_pack.export_v6 import export_v6_checkpoint
from gpu_pack.model_v6 import ThorvariumV6Net


def main():
    in_pt = sys.argv[1] if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory() as tmpdir:
        if in_pt is None:
            torch.manual_seed(42)
            net = ThorvariumV6Net.from_preset("small").eval()
            pt_path = os.path.join(tmpdir, "dummy_v6.pt")
            torch.save(
                {
                    "state_dict": net.state_dict(),
                    "preset": "small",
                    "d_model": net.d_model,
                    "n_heads": net.n_heads,
                    "n_layers": net.n_layers,
                    "value_bins": net.value_bins,
                    "q_dim": net.q_dim,
                },
                pt_path,
            )
            bin_path = os.path.join(tmpdir, "dummy_v6.bin")
            json_path = os.path.join(tmpdir, "dummy_v6.json")
            export_v6_checkpoint(pt_path, bin_path, json_path)
        else:
            ck = torch.load(in_pt, map_location="cpu", weights_only=False)
            net = ThorvariumV6Net(
                d_model=int(ck.get("d_model", 224)),
                n_heads=int(ck.get("n_heads", 7)),
                n_layers=int(ck.get("n_layers", 6)),
                value_bins=int(ck.get("value_bins", 51)),
                q_dim=int(ck.get("q_dim", 96)),
            ).eval()
            net.load_state_dict(ck["state_dict"], strict=True)
            bin_path = os.path.join(tmpdir, "check_v6.bin")
            json_path = os.path.join(tmpdir, "check_v6.json")
            export_v6_checkpoint(in_pt, bin_path, json_path)

        node_script = r"""
const { BattleEngine, generate_scenario, mulberry32, WEAPONS } = require('./engine/js/index.js');
const { encode_obs } = require('./agents/rl/alphastar_net.js');
const { v6_forward_native, v6_predict_q_matrix_native } = require('./engine/native/index.js');
const { load_v6_net } = require('./agents/rl/alphazero_v6_agent.js');

const jsonPath = process.argv[1];
const net = load_v6_net(jsonPath);
const rng = mulberry32(12345);
const scenario = generate_scenario(1, rng);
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
const obs1 = Array.from(encode_obs(eng, 1, 20));
const fwd1 = v6_forward_native(eng, net.raw_weights, net.cfg, 1);

const myActs = Int32Array.from([
  5, 0, 1, 2,   17, 1, 0, 4,   42, 2, 1, 7,
  12, 1, 0, 0,  31, 0, 1, 3,   60, 2, 0, 8,
  0, 2, 1, 1,   19, 1, 1, 5,   33, 0, 0, 6,
]);
const oppActs = Int32Array.from([
  9, 2, 0, 1,   28, 0, 1, 3,   51, 1, 0, 5,
  14, 0, 1, 8,  40, 2, 0, 2,   63, 1, 1, 0,
]);
const qMat = v6_predict_q_matrix_native(net.raw_weights, net.cfg, fwd1.pooled, myActs, 3, oppActs, 2);

const N_BENCH = 50;
const t0 = performance.now();
for (let i = 0; i < N_BENCH; i++) {
  v6_forward_native(eng, net.raw_weights, net.cfg, 1);
}
const msPerEval = (performance.now() - t0) / N_BENCH;

console.log(JSON.stringify({
  obs1,
  value: fwd1.value,
  pooled: Array.from(fwd1.pooled),
  move_logits: Array.from(fwd1.move_logits),
  tgt_logits: Array.from(fwd1.tgt_logits),
  wep_logits: Array.from(fwd1.wep_logits),
  aim_logits: Array.from(fwd1.aim_logits),
  myActs: Array.from(myActs),
  oppActs: Array.from(oppActs),
  qMat,
  msPerEval,
}));
"""
        proc = subprocess.run(
            ["node", "-e", node_script, json_path],
            capture_output=True,
            text=True,
            check=True,
        )
        cpp = json.loads(proc.stdout)

        obs_t = torch.tensor(cpp["obs1"], dtype=torch.float32).view(1, 12, 20)
        with torch.no_grad():
            h, pooled, _, val_scalar = net.encode(obs_t)
            safe_enemy = net._safe_enemy_mask(obs_t)
            own_alive = (obs_t[:, :3, 0] > 0.5).float()
            ctx = torch.zeros_like(h[:, 0, :])
            mls, tls, wls, als = [], [], [], []
            for ship in range(3):
                hk = h[:, ship, :] + ctx
                ml, tl, wl, al = net._ship_logits(hk, safe_enemy)
                mls.append(ml[0].numpy())
                tls.append(tl[0].numpy())
                wls.append(wl[0].numpy())
                als.append(al[0].numpy())
                if ship < 2:
                    am, at, aw, aa = ml.argmax(-1), tl.argmax(-1), wl.argmax(-1), al.argmax(-1)
                    ctx = ctx + net.coord_proj(net._embed_ship_action(am, at, aw, aa)) * own_alive[:, ship].unsqueeze(-1)

            my_a = torch.tensor(cpp["myActs"], dtype=torch.long).view(1, 3, 3, 4)
            opp_a = torch.tensor(cpp["oppActs"], dtype=torch.long).view(1, 2, 3, 4)
            q_py = net.predict_q_matrix(pooled, my_a, opp_a)[0].numpy()

        d_val = abs(float(val_scalar.item()) - float(cpp["value"]))
        d_pool = float(np.max(np.abs(pooled[0].numpy() - np.array(cpp["pooled"], dtype=np.float32))))
        d_ml = float(np.max(np.abs(np.concatenate(mls) - np.array(cpp["move_logits"], dtype=np.float32))))
        d_tl = float(np.max(np.abs(np.concatenate(tls) - np.array(cpp["tgt_logits"], dtype=np.float32))))
        d_wl = float(np.max(np.abs(np.concatenate(wls) - np.array(cpp["wep_logits"], dtype=np.float32))))
        d_al = float(np.max(np.abs(np.concatenate(als) - np.array(cpp["aim_logits"], dtype=np.float32))))
        d_q = float(np.max(np.abs(q_py - np.array(cpp["qMat"], dtype=np.float32))))

        print(f"[parity_v6] value_diff  = {d_val:.2e}")
        print(f"[parity_v6] pooled_diff = {d_pool:.2e}")
        print(f"[parity_v6] move_diff   = {d_ml:.2e}")
        print(f"[parity_v6] tgt_diff    = {d_tl:.2e}")
        print(f"[parity_v6] wep_diff    = {d_wl:.2e}")
        print(f"[parity_v6] aim_diff    = {d_al:.2e}")
        print(f"[parity_v6] q_mat_diff  = {d_q:.2e}")
        print(f"[parity_v6] C++ latency = {cpp['msPerEval']:.3f} ms/eval (small 3.73M params)")

        tol = 1e-4
        assert max(d_val, d_pool, d_ml, d_tl, d_wl, d_al, d_q) < tol, "Divergência PyTorch vs C++!"
        print("[parity_v6] OK: paridade exata confirmada (< 1e-4)!")


if __name__ == "__main__":
    main()
