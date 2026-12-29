import os
import tempfile
import time
import numpy as np
import torch

from gpu_pack.model import ThorvariumAlphaStarNet
from gpu_pack.native_env import NativeVecThorvariumEnv
from gpu_pack.train_gpu_league import train_gpu_league


def main():
    print("=== PREFLIGHT CHECK v4 — thorvarium-ai gpu_pack (12x20 + Black Hole + 64 bins + Coord + KataGo Aux + R-NaD) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/5] PyTorch {torch.__version__} | device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (modo CPU local)"))

    # 2. Native C++ library throughput (bot curriculum + self-play + Black Hole)
    env = NativeVecThorvariumEnv(num_envs=32, threads=4)
    obs = env.reset(opp_mode=3, base_seed=7)
    assert obs.shape == (32, 12, 20) and np.isfinite(obs).all(), f"Obs inválida: {obs.shape}"
    rng = np.random.default_rng(1)
    t0 = time.time()
    bh_seen = 0
    for s in range(50):
        act = np.stack([
            rng.integers(0, 64, (32, 3)),
            rng.integers(0, 3, (32, 3)),
            rng.integers(0, 2, (32, 3)),
            rng.integers(0, 9, (32, 3)),
        ], axis=-1)
        obs, rew, done, win = env.step(act, opp_mode=3, next_seed=100 + s * 32)
        bh_seen += int((obs[:, 11, 0] > 0.5).sum())
    sps = int((50 * 32) / max(1e-4, time.time() - t0))
    assert bh_seen > 0, "Token 11 (Buraco Negro) nunca foi ativado!"
    print(f"[2/5] libthorvarium_py.so v3 OK ({sps:,} steps/s em 4 threads, Black Hole tokens vistos={bh_seen})")

    # 3. Self-play API test
    opp_obs = env.get_opp_obs()
    assert opp_obs.shape == (32, 12, 20) and np.isfinite(opp_obs).all(), "Opp obs inválida!"
    obs2, rew2, done2, win2 = env.step_selfplay(act, act, next_seed=9999)
    assert obs2.shape == (32, 12, 20) and np.isfinite(rew2).all(), "Self-play step inválido!"
    env.close()
    print("[3/5] Self-Play C++ API v3 (vec_get_opp_obs + vec_step_selfplay) OK!")

    # 4. Model forward + backward check
    net = ThorvariumAlphaStarNet().to(device)
    x = torch.from_numpy(obs2).to(device)
    act_t, lp, val = net.act(x)
    assert act_t.shape == (32, 3, 4), f"Esperado shape (32, 3, 4), obtido {act_t.shape}"
    assert int(act_t[:, :, 0].max().item()) < 64, "move_bin fora de 0..63!"
    lp2, ent, val2, p_hp, p_opp, p_len = net.evaluate(x, act_t, return_aux=True)
    assert p_hp.shape == (32, 6) and p_opp.shape == (32, 3, 16) and p_len.shape == (32,)
    loss = -(lp2.mean()) + val2.pow(2).mean() + 0.1 * p_hp.pow(2).mean() + 0.1 * p_len.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss).item(), "Loss NaN/Inf!"
    print(f"[4/5] ThorvariumAlphaStarNet v4 OK ({sum(p.numel() for p in net.parameters()):,} params, Coord + KataGo Aux, sem NaN)")

    # 5. Full train + Expert Iteration + checkpoint + resume cycle
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "test_ckpt.pt")
        csv_p = os.path.join(tmp, "metrics.csv")
        exp_p = os.path.join(tmp, "dummy_exp.npz")
        np.savez_compressed(
            exp_p,
            obs=obs2[:16].astype(np.float32),
            act=act[:16].astype(np.int64),
            val=np.zeros((16,), dtype=np.float32),
        )
        train_gpu_league(
            minutes=1.0, max_updates=2, num_envs=16, rollout_steps=16, threads=4,
            out_ckpt=ckpt, metrics_csv=csv_p, resume=False, expert_data=exp_p, expert_weight=0.14,
        )
        assert os.path.exists(ckpt), "Checkpoint não foi salvo!"
        train_gpu_league(
            minutes=1.0, max_updates=1, num_envs=16, rollout_steps=16, threads=4,
            out_ckpt=ckpt, metrics_csv=csv_p, resume=True, expert_data=exp_p, expert_weight=0.14,
        )
        loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert loaded["update"] == 3 and loaded["version"] == 4, f"Checkpoint inesperado: {loaded.keys()}"
    print("[5/5] Treino + Expert Iteration + Checkpoint + Resume v5 100% VALIDADO!")
    print("\nALL PREFLIGHT CHECKS PASSED!")


if __name__ == "__main__":
    main()
