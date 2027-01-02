"""
GPU-resident vectorized Thorvarium 2 environment backed by `thorvarium_cuda.cu`.
Runs physics, action decoding, and observation encoding 100% on NVIDIA GPU VRAM
(zero CPU<->GPU copies during self-play and H=1/H=2 search!).

Exposes BOTH:
  - GPU-native methods (`*_gpu`) returning `torch.Tensor` on CUDA directly
  - Drop-in numpy-compatible methods matching `NativeVecThorvariumEnv`
"""
import os
import numpy as np
import torch
from torch.utils.cpp_extension import load as _load_ext

_CUDA_EXT = None


def load_thorvarium_cuda_ext(verbose: bool = False):
    global _CUDA_EXT
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    cu_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "thorvarium_cuda.cu"))
    if not os.path.exists(cu_path):
        raise FileNotFoundError(f"CUDA source not found: {cu_path}")
    if torch.cuda.is_available() and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    _CUDA_EXT = _load_ext(
        name="thorvarium_cuda_ext",
        sources=[cu_path],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_cflags=["-O3"],
        verbose=verbose,
    )
    return _CUDA_EXT


class CudaVecThorvariumEnv:
    def __init__(self, num_envs: int = 256, verbose: bool = False):
        if not torch.cuda.is_available():
            raise RuntimeError("CudaVecThorvariumEnv requires a CUDA GPU")
        self.ext = load_thorvarium_cuda_ext(verbose=verbose)
        self.num_envs = int(num_envs)
        self.handle = self.ext.cuda_vec_create(self.num_envs)

    # --- 100% GPU-native methods (zero CPU transfers!) ---
    def reset_gpu(self, opp_mode: int = 0, base_seed: int = 1) -> torch.Tensor:
        return self.ext.cuda_vec_reset(self.handle, int(opp_mode), int(base_seed) & 0xFFFFFFFF)

    def get_opp_obs_gpu(self) -> torch.Tensor:
        return self.ext.cuda_vec_get_opp_obs(self.handle)

    def step_gpu(self, actions: torch.Tensor, opp_mode: int = 0, next_seed: int = 1000):
        act = actions.reshape(self.num_envs, 12)
        obs, rew, done, win = self.ext.cuda_vec_step(
            self.handle, act, int(opp_mode), int(next_seed) & 0xFFFFFFFF
        )
        return obs, rew, done, win

    def step_selfplay_gpu(self, own_actions: torch.Tensor, opp_actions: torch.Tensor, next_seed: int = 1000):
        own = own_actions.reshape(self.num_envs, 12)
        opp = opp_actions.reshape(self.num_envs, 12)
        obs, rew, done, win = self.ext.cuda_vec_step_selfplay(
            self.handle, own, opp, int(next_seed) & 0xFFFFFFFF
        )
        return obs, rew, done, win

    def eval_pairs_gpu(self, own_actions_k: torch.Tensor, opp_actions_m: torch.Tensor):
        N = self.num_envs
        K = int(own_actions_k.shape[1])
        M = int(opp_actions_m.shape[1])
        own = own_actions_k.reshape(N, K, 12)
        opp = opp_actions_m.reshape(N, M, 12)
        obs_own, obs_opp, rew, done = self.ext.cuda_vec_eval_pairs(self.handle, own, opp)
        return obs_own, obs_opp, rew, done

    def eval_pairs_h2_gpu(
        self,
        own_t1: torch.Tensor,
        opp_t1: torch.Tensor,
        own_t2: torch.Tensor,
        opp_t2: torch.Tensor,
    ):
        N = self.num_envs
        P = int(own_t1.shape[1])
        obs_own2, obs_opp2, rew2, done2 = self.ext.cuda_vec_eval_pairs_h2(
            self.handle,
            own_t1.reshape(N, P, 12),
            opp_t1.reshape(N, P, 12),
            own_t2.reshape(N, P, 12),
            opp_t2.reshape(N, P, 12),
        )
        return obs_own2, obs_opp2, rew2, done2

    def get_features_116_gpu(self):
        """Returns (feat_own [N, 116], feat_opp [N, 116]) float32 CUDA tensors."""
        return self.ext.cuda_vec_get_features_116(self.handle)

    def rollout_continuous_gpu(
        self,
        own_t1: torch.Tensor,
        opp_t1: torch.Tensor,
        policy_w: torch.Tensor,
        horizon: int = 5,
        gamma: float = 0.99,
        shaping_weight: float = 0.0,
    ):
        """
        Fused H=1..8 multi-turn continuous rollout 100% inside a single CUDA kernel!
        own_t1, opp_t1: [N, P, 24] float32 CUDA tensors (3 ships x [dx, dy, tgt0, tgt1, tgt2, lx, ly, w_logit])
        policy_w: [9048] float32 CUDA tensor (FastRolloutPolicy 116->64->24 loaded into Shared Memory!)
        Returns: feat_own [N, P, 116], feat_opp [N, P, 116], ret [N, P], done [N, P], depth [N, P]
        """
        N = self.num_envs
        P = int(own_t1.shape[1])
        return self.ext.cuda_vec_rollout_continuous(
            self.handle,
            own_t1.reshape(N, P, 24),
            opp_t1.reshape(N, P, 24),
            policy_w.reshape(-1),
            int(horizon),
            float(gamma),
            float(shaping_weight),
        )

    def step_continuous_gpu(
        self,
        own_act: torch.Tensor,
        opp_act: torch.Tensor,
        shaping_weight: float = 0.0,
        next_seed: int = 1000,
    ):
        return self.ext.cuda_vec_step_continuous(
            self.handle,
            own_act.reshape(self.num_envs, 24),
            opp_act.reshape(self.num_envs, 24),
            float(shaping_weight),
            int(next_seed) & 0xFFFFFFFF,
        )

    # --- ThorNet-v7 (12x24 entities + 33/3/9/2 multimodal autoregressive actions) ---
    def get_obs_v7_gpu(self):
        return self.ext.cuda_vec_get_obs_v7(self.handle)

    def step_v7_selfplay_gpu(
        self,
        own_act: torch.Tensor,
        opp_act: torch.Tensor,
        shaping_weight: float = 0.0,
        next_seed: int = 1000,
    ):
        return self.ext.cuda_vec_step_v7_selfplay(
            self.handle,
            own_act.reshape(self.num_envs, 12),
            opp_act.reshape(self.num_envs, 12),
            float(shaping_weight),
            int(next_seed) & 0xFFFFFFFF,
        )

    def eval_pairs_v7_gpu(
        self,
        own_act_k: torch.Tensor,
        opp_act_m: torch.Tensor,
        shaping_weight: float = 0.0,
    ):
        N = self.num_envs
        K = int(own_act_k.shape[1])
        M = int(opp_act_m.shape[1])
        return self.ext.cuda_vec_eval_pairs_v7(
            self.handle,
            own_act_k.reshape(N, K, 12),
            opp_act_m.reshape(N, M, 12),
            float(shaping_weight),
        )

    def eval_pairs_v7_h2_gpu(
        self,
        own_t1: torch.Tensor,
        opp_t1: torch.Tensor,
        own_t2: torch.Tensor,
        opp_t2: torch.Tensor,
        shaping_weight: float = 0.0,
    ):
        N = self.num_envs
        P = int(own_t1.shape[1])
        return self.ext.cuda_vec_eval_pairs_v7_h2(
            self.handle,
            own_t1.reshape(N, P, 12),
            opp_t1.reshape(N, P, 12),
            own_t2.reshape(N, P, 12),
            opp_t2.reshape(N, P, 12),
            float(shaping_weight),
        )

    # --- ThorNet-v8 (12x24 entities WITH obstacle AABB half-extents + HL-Gauss) ---
    def get_obs_v8_gpu(self):
        return self.ext.cuda_vec_get_obs_v8(self.handle)

    def step_v8_selfplay_gpu(
        self,
        own_act: torch.Tensor,
        opp_act: torch.Tensor,
        shaping_weight: float = 0.0,
        next_seed: int = 1000,
    ):
        return self.ext.cuda_vec_step_v8_selfplay(
            self.handle,
            own_act.reshape(self.num_envs, 12),
            opp_act.reshape(self.num_envs, 12),
            float(shaping_weight),
            int(next_seed) & 0xFFFFFFFF,
        )

    def eval_pairs_v8_gpu(
        self,
        own_act_k: torch.Tensor,
        opp_act_m: torch.Tensor,
        shaping_weight: float = 0.0,
    ):
        N = self.num_envs
        K = int(own_act_k.shape[1])
        M = int(opp_act_m.shape[1])
        return self.ext.cuda_vec_eval_pairs_v8(
            self.handle,
            own_act_k.reshape(N, K, 12),
            opp_act_m.reshape(N, M, 12),
            float(shaping_weight),
        )

    def eval_pairs_v8_h2_gpu(
        self,
        own_t1: torch.Tensor,
        opp_t1: torch.Tensor,
        own_t2: torch.Tensor,
        opp_t2: torch.Tensor,
        shaping_weight: float = 0.0,
    ):
        N = self.num_envs
        P = int(own_t1.shape[1])
        return self.ext.cuda_vec_eval_pairs_v8_h2(
            self.handle,
            own_t1.reshape(N, P, 12),
            opp_t1.reshape(N, P, 12),
            own_t2.reshape(N, P, 12),
            opp_t2.reshape(N, P, 12),
            float(shaping_weight),
        )

    # --- ThorNet-v10 (12x28 entities: side, ship3, edge_dist, k>=1 cover fix) ---
    def get_obs_v10_gpu(self):
        return self.ext.cuda_vec_get_obs_v10(self.handle)

    def step_v10_selfplay_gpu(
        self,
        own_act: torch.Tensor,
        opp_act: torch.Tensor,
        shaping_weight: float = 0.0,
        next_seed: int = 1000,
    ):
        return self.ext.cuda_vec_step_v10_selfplay(
            self.handle,
            own_act.reshape(self.num_envs, 12),
            opp_act.reshape(self.num_envs, 12),
            float(shaping_weight),
            int(next_seed) & 0xFFFFFFFF,
        )

    def eval_pairs_v10_gpu(
        self,
        own_act_k: torch.Tensor,
        opp_act_m: torch.Tensor,
        shaping_weight: float = 0.0,
    ):
        N = self.num_envs
        K = int(own_act_k.shape[1])
        M = int(opp_act_m.shape[1])
        return self.ext.cuda_vec_eval_pairs_v10(
            self.handle,
            own_act_k.reshape(N, K, 12),
            opp_act_m.reshape(N, M, 12),
            float(shaping_weight),
        )

    def eval_pairs_v10_h2_gpu(
        self,
        own_t1: torch.Tensor,
        opp_t1: torch.Tensor,
        own_t2: torch.Tensor,
        opp_t2: torch.Tensor,
        shaping_weight: float = 0.0,
    ):
        N = self.num_envs
        P = int(own_t1.shape[1])
        return self.ext.cuda_vec_eval_pairs_v10_h2(
            self.handle,
            own_t1.reshape(N, P, 12),
            opp_t1.reshape(N, P, 12),
            own_t2.reshape(N, P, 12),
            opp_t2.reshape(N, P, 12),
            float(shaping_weight),
        )

    # --- Drop-in numpy-compatible wrappers ---
    def reset(self, opp_mode: int = 0, base_seed: int = 1) -> np.ndarray:
        return self.reset_gpu(opp_mode, base_seed).cpu().numpy()

    def get_opp_obs(self) -> np.ndarray:
        return self.get_opp_obs_gpu().cpu().numpy()

    def step(self, actions: np.ndarray, opp_mode: int = 0, next_seed: int = 1000):
        t_act = torch.from_numpy(np.ascontiguousarray(actions, dtype=np.int32)).cuda()
        obs, rew, done, win = self.step_gpu(t_act, opp_mode, next_seed)
        return obs.cpu().numpy(), rew.cpu().numpy(), done.cpu().numpy(), win.cpu().numpy()

    def step_selfplay(self, own_actions: np.ndarray, opp_actions: np.ndarray, next_seed: int = 1000):
        t_own = torch.from_numpy(np.ascontiguousarray(own_actions, dtype=np.int32)).cuda()
        t_opp = torch.from_numpy(np.ascontiguousarray(opp_actions, dtype=np.int32)).cuda()
        obs, rew, done, win = self.step_selfplay_gpu(t_own, t_opp, next_seed)
        return obs.cpu().numpy(), rew.cpu().numpy(), done.cpu().numpy(), win.cpu().numpy()

    def eval_pairs(self, own_actions_k: np.ndarray, opp_actions_m: np.ndarray):
        t_own = torch.from_numpy(np.ascontiguousarray(own_actions_k, dtype=np.int32)).cuda()
        t_opp = torch.from_numpy(np.ascontiguousarray(opp_actions_m, dtype=np.int32)).cuda()
        obs_own, obs_opp, rew, done = self.eval_pairs_gpu(t_own, t_opp)
        return obs_own.cpu().numpy(), obs_opp.cpu().numpy(), rew.cpu().numpy(), done.cpu().numpy()

    def eval_pairs_h2(self, own_t1: np.ndarray, opp_t1: np.ndarray, own_t2: np.ndarray, opp_t2: np.ndarray):
        t_o1 = torch.from_numpy(np.ascontiguousarray(own_t1, dtype=np.int32)).cuda()
        t_e1 = torch.from_numpy(np.ascontiguousarray(opp_t1, dtype=np.int32)).cuda()
        t_o2 = torch.from_numpy(np.ascontiguousarray(own_t2, dtype=np.int32)).cuda()
        t_e2 = torch.from_numpy(np.ascontiguousarray(opp_t2, dtype=np.int32)).cuda()
        obs_own2, obs_opp2, rew2, done2 = self.eval_pairs_h2_gpu(t_o1, t_e1, t_o2, t_e2)
        return obs_own2.cpu().numpy(), obs_opp2.cpu().numpy(), rew2.cpu().numpy(), done2.cpu().numpy()

    def close(self):
        if getattr(self, "handle", None):
            self.ext.cuda_vec_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
