import os
import tempfile
import time
import numpy as np
import torch

from gpu_pack.model import ThorvariumAlphaStarNet
from gpu_pack.native_env import NativeVecThorvariumEnv
from gpu_pack.train_gpu_league import train_gpu_league


def main():
    print("=== PREFLIGHT CHECK — thorvarium-ai gpu_pack ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/4] PyTorch {torch.__version__} | device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (modo CPU local)"))

    # 2. Native C++ library throughput
    env = NativeVecThorvariumEnv(num_envs=32, threads=4)
    obs = env.reset(opp_mode=2, base_seed=7)
    assert obs.shape == (32, 12, 16) and np.isfinite(obs).all(), "Obs inválida!"
    rng = np.random.default_rng(1)
    t0 = time.time()
    for s in range(50):
        act = np.stack([rng.integers(0, 32, (32, 3)), rng.integers(0, 3, (32, 3)), rng.integers(1, 3, (32, 3))], axis=-1)
        obs, rew, done, win = env.step(act, opp_mode=2, next_seed=100 + s * 32)
    sps = int((50 * 32) / max(1e-4, time.time() - t0))
    env.close()
    print(f"[2/4] libthorvarium_py.so OK ({sps:,} steps/s em 4 threads)")

    # 3. Model forward + backward + AMP check
    net = ThorvariumAlphaStarNet().to(device)
    x = torch.from_numpy(obs).to(device)
    act_t, lp, val = net.act(x)
    lp2, ent, val2 = net.evaluate(x, act_t)
    loss = -(lp2.mean()) + val2.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss).item(), "Loss NaN/Inf!"
    print(f"[3/4] ThorvariumAlphaStarNet OK ({sum(p.numel() for p in net.parameters()):,} params, sem NaN)")

    # 4. Full train + checkpoint + resume cycle
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "test_ckpt.pt")
        csv_p = os.path.join(tmp, "metrics.csv")
        train_gpu_league(minutes=1.0, max_updates=2, num_envs=16, rollout_steps=16, threads=4, out_ckpt=ckpt, metrics_csv=csv_p, resume=False)
        assert os.path.exists(ckpt), "Checkpoint não foi salvo!"
        train_gpu_league(minutes=1.0, max_updates=1, num_envs=16, rollout_steps=16, threads=4, out_ckpt=ckpt, metrics_csv=csv_p, resume=True)
        loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert loaded["update"] == 3, f"Esperado update=3 após resume, obtido {loaded['update']}"
    print("[4/4] Treino + Checkpoint + Resume 100% VALIDADO!")
    print("\nALL PREFLIGHT CHECKS PASSED!")


if __name__ == "__main__":
    main()
