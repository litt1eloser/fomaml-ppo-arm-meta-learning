import random
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from textbeta_sb3 import TripleArmEnv,config

class SB3TripleArmEnv(gym.Env):
    """
    把现有 TripleArmEnv 包成 Gymnasium / SB3 可用环境。

    关键约定：
    - 观测: shape=(state_dim,), float32
    - 动作: shape=(9,), 范围 [-1, 1]
    - wrapper 内部再把动作缩放到你的 config.MAX_ACTION
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        task_config: Dict[str, Any],
        forced_obs_pos: Optional[list] = None,
        random_static_obstacle=False,
        obs_x_range=(0.45, 0.75),
        obs_y_range=(-0.25, 0.25),
    ):
        super().__init__()

        self.task_config = dict(task_config)
        self.forced_obs_pos = None if forced_obs_pos is None else np.array(forced_obs_pos, dtype=np.float32)

        # 直接复用你现有环境
        self.base_env = TripleArmEnv(self.task_config)

        # 用一次 reset 推断观测维度
        init_obs = self.base_env.reset().astype(np.float32)
        obs_dim = int(init_obs.shape[0])

        # SB3 连续动作环境：建议给一个标准化 Box，再在 wrapper 内缩放
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(9,), dtype=np.float32
        )

        self.forced_obs_pos = None if forced_obs_pos is None else np.array(forced_obs_pos, dtype=np.float32)
        self.random_static_obstacle = bool(random_static_obstacle)
        self.obs_x_range = tuple(obs_x_range)
        self.obs_y_range = tuple(obs_y_range)

    def _apply_obstacle(self) -> None:
        # 优先级：forced > random_static > 不覆盖
        if self.forced_obs_pos is not None:
            pos = self.forced_obs_pos.copy()

        elif self.random_static_obstacle:
            x = float(self.np_random.uniform(self.obs_x_range[0], self.obs_x_range[1]))
            y = float(self.np_random.uniform(self.obs_y_range[0], self.obs_y_range[1]))
            pos = np.array([x, y, 0.0], dtype=np.float32)

        else:
            return

        self.base_env.obs_pos = pos
        self.base_env.obs_pos[2] = 0.0
        self.base_env.obs_vel[:] = 0.0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        # 让你的 base_env 里的 random / np.random 也被同步
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        obs = self.base_env.reset().astype(np.float32)
        self._apply_obstacle()

        info = {
            "reward_mode": getattr(self.base_env, "reward_mode", "unknown"),
            "forced_obs_pos": None if self.forced_obs_pos is None else self.forced_obs_pos.tolist(),
            "random_static_obstacle": self.random_static_obstacle,
            "obs_pos": self.base_env.obs_pos.tolist(),
        }
        return obs, info

    def step(self, action):
        # SB3 输出 [-1, 1]，这里缩放到你的动作尺度
        action = np.asarray(action, dtype=np.float32).reshape(3, 3)
        action = action * float(config.MAX_ACTION)

        # 你的环境当前只跑 2D
        action[:, 2] = 0.0

        obs, reward, done, info = self.base_env.step(action)
        obs = obs.astype(np.float32)

        # 按 Gymnasium 语义拆成 terminated / truncated
        terminated = bool(info.get("terminated", False))
        truncated = bool(info.get("truncated", False))

        # 兜底：如果 base_env 返回 done=True，但没写清楚原因
        if done and (not terminated) and (not truncated):
            if bool(info.get("time_limit", False)):
                truncated = True
            else:
                terminated = True

        return obs, float(reward), terminated, truncated, info

    def render(self):
        return self.base_env.render()

    def close(self):
        self.base_env.close()