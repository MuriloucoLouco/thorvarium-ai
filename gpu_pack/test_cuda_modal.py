"""
Ultra-cheap (~$0.01) Modal T4 verification of `thorvarium_cuda.cu`:
1. Compiles both `thorvarium_py.cpp` (CPU reference) and `thorvarium_cuda.cu` (GPU).
2. Verifies parity across reset, step, step_selfplay, eval_pairs, and eval_pairs_h2.
3. Benchmarks GPU sims/sec vs CPU sims/sec.
"""
import os
import subprocess
import sys
import time
import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("g++", "ninja-build")
    .pip_install("torch", "numpy")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "thorvarium_cuda.cu"), "/app/gpu_pack/thorvarium_cuda.cu")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "cuda_env.py"), "/app/gpu_pack/cuda_env.py")
    .add_local_file(os.path.join(ROOT, "gpu_pack", "native_env.py"), "/app/gpu_pack/native_env.py")
    .add_local_file(os.path.join(ROOT, "engine", "native", "thorvarium_py.cpp"), "/app/engine/native/thorvarium_py.cpp")
)

app = modal.App("thorvarium-cuda-verify")


@app.function(image=image, gpu="T4", cpu=4.0, timeout=180)
def verify_and_bench():
    import numpy as np
    import torch

    sys.path.insert(0, "/app/gpu_pack")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    # 1. Compile CPU reference
    t0 = time.perf_counter()
    subprocess.check_call([
        "g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17",
        "/app/engine/native/thorvarium_py.cpp", "-o", "/app/engine/native/libthorvarium_py.so",
    ])
    print(f"CPU compile: {time.perf_counter() - t0:.2f}s", flush=True)

    # 2. Compile CUDA extension
    t0 = time.perf_counter()
    from cuda_env import CudaVecThorvariumEnv
    from native_env import NativeVecThorvariumEnv
    gpu_env = CudaVecThorvariumEnv(num_envs=64, verbose=False)
    print(f"CUDA compile: {time.perf_counter() - t0:.2f}s", flush=True)

    # 3. Parity check vs CPU
    cpu_env = NativeVecThorvariumEnv(num_envs=64, threads=4, lib_path="/app/engine/native/libthorvarium_py.so")
    obs_c = cpu_env.reset(opp_mode=2, base_seed=12345)
    obs_g = gpu_env.reset(opp_mode=2, base_seed=12345)
    print(f"PARITY reset max_abs_diff = {np.max(np.abs(obs_c - obs_g)):.6e}", flush=True)

    rng = np.random.default_rng(77)
    own_k = np.stack([
        rng.integers(0, 64, size=(64, 4, 3)),
        rng.integers(0, 3, size=(64, 4, 3)),
        rng.integers(0, 2, size=(64, 4, 3)),
        rng.integers(0, 9, size=(64, 4, 3)),
    ], axis=-1).astype(np.int32)
    opp_m = np.stack([
        rng.integers(0, 64, size=(64, 4, 3)),
        rng.integers(0, 3, size=(64, 4, 3)),
        rng.integers(0, 2, size=(64, 4, 3)),
        rng.integers(0, 9, size=(64, 4, 3)),
    ], axis=-1).astype(np.int32)

    oc1, eoc1, rc1, dc1 = cpu_env.eval_pairs(own_k, opp_m)
    og1, eog1, rg1, dg1 = gpu_env.eval_pairs(own_k, opp_m)
    obs_diff = np.abs(oc1 - og1)
    rew_diff = np.abs(rc1 - rg1)
    done_match = float(np.mean(dc1 == dg1))
    print(
        f"PARITY eval_pairs (1024 turns): mean_obs_diff={obs_diff.mean():.6e} "
        f"p99_obs_diff={np.quantile(obs_diff, 0.99):.6e} "
        f"mean_rew_diff={rew_diff.mean():.6e} done_match={done_match*100:.2f}%",
        flush=True,
    )

    # H=2 parity
    o1 = own_k[:, :4]
    e1 = opp_m[:, :4]
    o2 = opp_m[:, :4]
    e2 = own_k[:, :4]
    oc2, _, rc2, dc2 = cpu_env.eval_pairs_h2(o1, e1, o2, e2)
    og2, _, rg2, dg2 = gpu_env.eval_pairs_h2(o1, e1, o2, e2)
    print(
        f"PARITY eval_pairs_h2 (256 2-ply turns): mean_obs_diff={np.abs(oc2 - og2).mean():.6e} "
        f"mean_rew_diff={np.abs(rc2 - rg2).mean():.6e} done_match={float(np.mean(dc2 == dg2))*100:.2f}%",
        flush=True,
    )

    # Step parity (10 turns)
    max_r_diff = 0.0
    for step_i in range(10):
        a_own = own_k[:, step_i % 4]
        a_opp = opp_m[:, step_i % 4]
        oc, rc, dc, wc = cpu_env.step_selfplay(a_own, a_opp, next_seed=5000 + step_i * 100)
        og, rg, dg, wg = gpu_env.step_selfplay(a_own, a_opp, next_seed=5000 + step_i * 100)
        max_r_diff = max(max_r_diff, float(np.mean(np.abs(rc - rg))))
    print(f"PARITY 10-turn selfplay mean_rew_diff={max_r_diff:.6e}", flush=True)

    cpu_env.close()
    gpu_env.close()

    # 4. Throughput benchmark: CPU (4 cores) vs GPU (T4)
    for N in [256, 1024]:
        K, M = 4, 4
        total_sims = N * K * M
        own_t = torch.randint(0, 2, (N, K, 3, 4), dtype=torch.int32, device="cuda")
        own_t[..., 0] = torch.randint(0, 64, (N, K, 3), dtype=torch.int32, device="cuda")
        own_t[..., 1] = torch.randint(0, 3, (N, K, 3), dtype=torch.int32, device="cuda")
        own_t[..., 3] = torch.randint(0, 9, (N, K, 3), dtype=torch.int32, device="cuda")
        opp_t = own_t.clone()

        genv = CudaVecThorvariumEnv(num_envs=N)
        genv.reset_gpu(opp_mode=3, base_seed=42)
        # warmup
        for _ in range(5):
            genv.eval_pairs_gpu(own_t, opp_t)
        torch.cuda.synchronize()
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            genv.eval_pairs_gpu(own_t, opp_t)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sims_per_s = (iters * total_sims) / dt
        print(
            f"BENCH GPU T4 eval_pairs (N={N}, K=4, M=4 -> {total_sims} turns/call): "
            f"{dt/iters*1000:.2f} ms/call = {sims_per_s:,.0f} turn_sims/sec!",
            flush=True,
        )
        genv.close()

    # Compare CPU (4 cores) at N=256
    cenv = NativeVecThorvariumEnv(num_envs=256, threads=4, lib_path="/app/engine/native/libthorvarium_py.so")
    cenv.reset(opp_mode=3, base_seed=42)
    own_np = np.zeros((256, 4, 3, 4), dtype=np.int32)
    opp_np = np.zeros((256, 4, 3, 4), dtype=np.int32)
    cenv.eval_pairs(own_np, opp_np)
    t0 = time.perf_counter()
    for _ in range(5):
        cenv.eval_pairs(own_np, opp_np)
    dt = time.perf_counter() - t0
    print(
        f"BENCH CPU 4c eval_pairs (N=256, K=4, M=4 -> 4096 turns/call): "
        f"{dt/5*1000:.2f} ms/call = {(5 * 4096) / dt:,.0f} turn_sims/sec",
        flush=True,
    )
    cenv.close()


@app.local_entrypoint()
def main():
    verify_and_bench.remote()
