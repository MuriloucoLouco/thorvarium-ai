import ctypes
import os
import platform
import numpy as np


def _default_lib_path() -> str:
    ext = ".dll" if platform.system() == "Windows" else ".so"
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "engine", "native", f"libthorvarium_py{ext}")
    )


class NativeVecThorvariumEnv:
    """
    Wrapper ctypes de altíssima velocidade para `libthorvarium_py.so/.dll` (C++17 + OpenMP).
    Suporta currículo contra bots (vec_step) e Self-Play real (vec_get_opp_obs + vec_step_selfplay).
    """

    def __init__(self, num_envs: int = 64, threads: int = 8, lib_path: str | None = None):
        path = lib_path or _default_lib_path()
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Biblioteca nativa não encontrada em {path}. Compile com: npm run build:py-native"
            )
        self.lib = ctypes.CDLL(path)
        self.lib.vec_create.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.vec_create.restype = ctypes.c_void_p
        self.lib.vec_destroy.argtypes = [ctypes.c_void_p]
        self.lib.vec_destroy.restype = None
        self.lib.vec_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        self.lib.vec_reset.restype = None
        self.lib.vec_get_opp_obs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self.lib.vec_get_opp_obs.restype = None
        self.lib.vec_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.vec_step.restype = None
        self.lib.vec_step_selfplay.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.vec_step_selfplay.restype = None

        self.num_envs = num_envs
        self.handle = self.lib.vec_create(num_envs, threads)
        self.obs = np.zeros((num_envs, 12, 16), dtype=np.float32)
        self.opp_obs = np.zeros((num_envs, 12, 16), dtype=np.float32)
        self.rew = np.zeros((num_envs,), dtype=np.float32)
        self.done = np.zeros((num_envs,), dtype=np.int32)
        self.win = np.zeros((num_envs,), dtype=np.int32)

    def reset(self, opp_mode: int = 0, base_seed: int = 1) -> np.ndarray:
        self.lib.vec_reset(
            self.handle,
            int(opp_mode),
            int(base_seed) & 0xFFFFFFFF,
            self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.obs.copy()

    def get_opp_obs(self) -> np.ndarray:
        self.lib.vec_get_opp_obs(
            self.handle,
            self.opp_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.opp_obs.copy()

    def step(self, actions: np.ndarray, opp_mode: int = 0, next_seed: int = 1000):
        act = np.ascontiguousarray(actions.reshape(self.num_envs, 12), dtype=np.int32)
        self.lib.vec_step(
            self.handle,
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(opp_mode),
            int(next_seed) & 0xFFFFFFFF,
            self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.win.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs.copy(), self.rew.copy(), self.done.copy(), self.win.copy()

    def step_selfplay(self, own_actions: np.ndarray, opp_actions: np.ndarray, next_seed: int = 1000):
        own_act = np.ascontiguousarray(own_actions.reshape(self.num_envs, 12), dtype=np.int32)
        opp_act = np.ascontiguousarray(opp_actions.reshape(self.num_envs, 12), dtype=np.int32)
        self.lib.vec_step_selfplay(
            self.handle,
            own_act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            opp_act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(next_seed) & 0xFFFFFFFF,
            self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.win.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs.copy(), self.rew.copy(), self.done.copy(), self.win.copy()

    def close(self):
        if getattr(self, "handle", None):
            self.lib.vec_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
