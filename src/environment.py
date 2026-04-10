"""
environment.py
Wrapper around panda-gym PandaPickAndPlace-v3 that provides a flat observation,
image rendering, and a uniform step/reset interface for ACT.
"""

import numpy as np
import gymnasium as gym
import panda_gym  # noqa: F401  (registers PandaPickAndPlace-v3)


class PickAndPlaceEnv:
    """
    Thin wrapper around PandaPickAndPlace-v3.

    Flat observation layout (25 dims from panda-gym v3):
        [0:3]   end-effector position
        [3:6]   end-effector velocity
        [6]     fingers width
        [7:10]  object position
        [10:13] object rotation (euler)
        [13:16] object linear velocity
        [16:19] object angular velocity
        [19:22] object position relative to end-effector
        [22:25] desired goal position          ← appended by this wrapper

    Action (4D continuous, clipped to [-1, 1]):
        [0:3]  end-effector displacement (x, y, z)
        [3]    gripper command  (+1 = open, -1 = close)
    """

    OBS_DIM    = 28   # 25 raw + 3 goal appended
    ACTION_DIM = 4

    def __init__(self, render_mode: str = "rgb_array",
                 max_episode_steps: int = 100,
                 image_size: tuple = (84, 84)):
        self.image_size     = image_size
        self.max_steps      = max_episode_steps
        self._step_count    = 0
        self._raw_obs       = None
        self._raw_goal      = None

        self._env = gym.make(
            "PandaPickAndPlace-v3",
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def obs_dim(self) -> int:
        return self.OBS_DIM

    @property
    def action_dim(self) -> int:
        return self.ACTION_DIM

    def reset(self, seed=None):
        raw, info = self._env.reset(seed=seed)
        self._raw_obs  = raw
        self._step_count = 0
        return self._process_obs(raw), info

    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0)
        raw, reward, terminated, truncated, info = self._env.step(action)
        self._raw_obs = raw
        self._step_count += 1
        done = terminated or truncated
        return self._process_obs(raw), reward, done, info

    def render(self) -> np.ndarray | None:
        """Returns an (H, W, 3) uint8 RGB frame, resized to image_size."""
        frame = self._env.render()
        if frame is None:
            return None
        import cv2
        frame = cv2.resize(frame, (self.image_size[1], self.image_size[0]))
        return frame  # uint8 RGB

    def get_ee_pos(self) -> np.ndarray:
        return self._raw_obs["observation"][:3].copy()

    def get_obj_pos(self) -> np.ndarray:
        return self._raw_obs["observation"][7:10].copy()

    def get_goal_pos(self) -> np.ndarray:
        return self._raw_obs["desired_goal"].copy()

    def get_fingers_width(self) -> float:
        return float(self._raw_obs["observation"][6])

    def is_success(self) -> bool:
        achieved = self._raw_obs["achieved_goal"]
        desired  = self._raw_obs["desired_goal"]
        dist = np.linalg.norm(achieved - desired)
        return dist < 0.05   # 5 cm threshold

    def close(self):
        self._env.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_obs(self, raw: dict) -> np.ndarray:
        """Concatenate flat observation + goal into a single vector."""
        obs  = raw["observation"].astype(np.float32)   # (25,)
        goal = raw["desired_goal"].astype(np.float32)  # (3,)
        return np.concatenate([obs, goal], axis=0)     # (28,)
