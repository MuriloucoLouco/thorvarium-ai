"""
Preflight check para o pipeline AlphaZero v6 (HL-Gauss + Bilinear Q + Sampled Nash Search).
Valida tudo na CPU em poucos segundos antes de rodar em GPU (Kaggle / Modal / RTX).
"""

import os
import tempfile
import numpy as np
import torch

from gpu_pack.hl_gauss import HLGaussLoss
from gpu_pack.model_v6 import ThorvariumV6Net
from gpu_pack.native_env import NativeVecThorvariumEnv
from gpu_pack.train_alphazero_gpu import batched_cfr_plus, train_alphazero_v6


def run_preflight_v6():
    print("[1/5] Verificando HL-Gauss (Farebrother et al., ICML 2024)...")
    hl = HLGaussLoss(min_val=-1.0, max_val=1.0, num_bins=51)
    targets = torch.tensor([-0.9, -0.35, 0.0, 0.42, 0.88])
    probs = hl.transform_to_probs(targets)
    assert probs.shape == (5, 51)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)
    rec = hl.transform_from_logits(torch.log(probs.clamp(min=1e-9)))
    max_err = float((rec - targets).abs().max().item())
    assert max_err < 0.02, f"HL-Gauss reconstruction error too high: {max_err}"
    print(f"      OK (max_err={max_err:.5f})")

    print("[2/5] Verificando batched_cfr_plus em Pedra-Papel-Tesoura...")
    rps = torch.tensor([[[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]])
    row_s, col_s, eq_v = batched_cfr_plus(rps, iters=200)
    assert float((row_s[0] - 1.0 / 3.0).abs().max().item()) < 0.015
    assert abs(float(eq_v[0].item())) < 0.02
    print(f"      OK (row={row_s[0].tolist()}, eq_v={eq_v[0].item():+.4f})")

    print("[3/5] Verificando ThorvariumV6Net (small/medium) + Bilinear Q(s, a_my, a_opp)...")
    model = ThorvariumV6Net.from_preset("small")
    n_params = sum(p.numel() for p in model.parameters())
    obs = torch.randn(4, 12, 20)
    obs[:, :6, 0] = 1.0
    acts_my, lp_my, val_s, pooled = model.sample_k_actions(obs, k_samples=4)
    acts_opp, _, _, _ = model.sample_k_actions(obs, k_samples=4)
    q_mat = model.predict_q_matrix(pooled, acts_my, acts_opp)
    assert acts_my.shape == (4, 4, 3, 4)
    assert q_mat.shape == (4, 4, 4)
    assert float(q_mat.abs().max().item()) <= 1.0 + 1e-5
    print(f"      OK (small={n_params/1e6:.2f}M params, q_mat={tuple(q_mat.shape)})")

    print("[4/5] Verificando NativeVecThorvariumEnv.eval_pairs (sem mutação de estado)...")
    env = NativeVecThorvariumEnv(num_envs=4, threads=2)
    o0 = env.reset(opp_mode=3, base_seed=123)
    o0_opp = env.get_opp_obs()
    a_my = np.zeros((4, 3, 3, 4), dtype=np.int32)
    a_opp = np.zeros((4, 3, 3, 4), dtype=np.int32)
    o1, o2, rew, done = env.eval_pairs(a_my, a_opp)
    assert o1.shape == (4, 3, 3, 12, 20)
    assert o2.shape == (4, 3, 3, 12, 20)
    assert rew.shape == (4, 3, 3) and done.shape == (4, 3, 3)
    assert np.allclose(env.get_opp_obs(), o0_opp), "eval_pairs mutou o estado do env!"
    env.close()
    print("      OK (zero mutação de estado confirmada)")

    print("[5/5] Smoke test completo do loop AlphaZero v6 + --resume em CPU...")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = os.path.join(tmpdir, "v6_smoke.pt")
        csv_p = os.path.join(tmpdir, "v6_smoke.csv")
        train_alphazero_v6(
            preset="small",
            minutes=5.0,
            max_iters=2,
            num_envs=4,
            threads=2,
            k_samples=2,
            m_samples=2,
            steps_per_iter=2,
            train_steps_per_iter=2,
            batch_size=8,
            buffer_size=500,
            out_ckpt=ckpt,
            metrics_csv=csv_p,
            resume=False,
        )
        assert os.path.exists(ckpt)
        train_alphazero_v6(
            preset="small",
            minutes=5.0,
            max_iters=1,
            num_envs=4,
            threads=2,
            k_samples=2,
            m_samples=2,
            steps_per_iter=2,
            train_steps_per_iter=2,
            batch_size=8,
            buffer_size=500,
            out_ckpt=ckpt,
            metrics_csv=csv_p,
            resume=True,
        )
    print("\n[PREFLIGHT v6] TODOS OS 5 CHECKS PASSARAM!")


if __name__ == "__main__":
    run_preflight_v6()
