"""
expert_policy.py
Phase-based scripted expert that performs pick-and-place using
end-effector displacement actions (the native panda-gym action space).

Phases
------
0  HOVER_XY  – move end-effector above object in XY, stay high
1  DESCEND   – lower end-effector to object height
2  GRASP     – close gripper
3  LIFT      – lift the object
4  CARRY     – move over goal position
5  PLACE     – lower to goal height
6  RELEASE   – open gripper and move up
7  DONE      – no-op
"""

import numpy as np


class ExpertPolicy:
    # Gain for proportional position controller (tune if needed)
    GAIN      = 3.0
    # Minimum per-axis delta considered "arrived"
    XY_TOL    = 0.015
    Z_TOL     = 0.015
    # Fixed heights
    LIFT_Z    = 0.35   # height to lift object to (world frame)
    APPROACH_OFFSET = 0.06  # how far above the object to hover

    def __init__(self):
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.phase      = 0
        self.grasp_steps = 0
        self.release_steps = 0

    # ------------------------------------------------------------------
    def act(self, obs_flat: np.ndarray,
            ee_pos:  np.ndarray,
            obj_pos: np.ndarray,
            goal_pos: np.ndarray,
            fingers_width: float) -> np.ndarray:
        """
        Returns a 4D action: [dx, dy, dz, gripper].
        All dims clipped to [-1, 1] as required by panda-gym.
        """
        action = np.zeros(4, dtype=np.float32)

        # ---- Phase 0: move above object in XY --------------------------
        if self.phase == 0:
            target = np.array([obj_pos[0], obj_pos[1],
                               obj_pos[2] + self.APPROACH_OFFSET + 0.05])
            delta  = target - ee_pos
            action[:3] = np.clip(self.GAIN * delta, -1, 1)
            action[3]  = 1.0   # keep gripper open
            if np.linalg.norm(delta) < self.XY_TOL:
                self.phase = 1

        # ---- Phase 1: descend onto object ------------------------------
        elif self.phase == 1:
            target = np.array([obj_pos[0], obj_pos[1],
                               obj_pos[2] + 0.01])
            delta  = target - ee_pos
            action[:3] = np.clip(self.GAIN * delta, -1, 1)
            action[3]  = 1.0   # open
            if np.abs(delta[2]) < self.Z_TOL and \
               np.linalg.norm(delta[:2]) < self.XY_TOL:
                self.phase = 2

        # ---- Phase 2: close gripper (several steps) --------------------
        elif self.phase == 2:
            action[3]  = -1.0   # close
            self.grasp_steps += 1
            if self.grasp_steps >= 10:
                self.phase = 3

        # ---- Phase 3: lift object --------------------------------------
        elif self.phase == 3:
            target = np.array([obj_pos[0], obj_pos[1], self.LIFT_Z])
            delta  = target - ee_pos
            action[:3] = np.clip(self.GAIN * delta, -1, 1)
            action[3]  = -1.0  # keep closed
            if np.abs(delta[2]) < self.Z_TOL:
                self.phase = 4

        # ---- Phase 4: carry to above goal ------------------------------
        elif self.phase == 4:
            target = np.array([goal_pos[0], goal_pos[1], self.LIFT_Z])
            delta  = target - ee_pos
            action[:3] = np.clip(self.GAIN * delta, -1, 1)
            action[3]  = -1.0  # keep closed
            if np.linalg.norm(delta[:2]) < self.XY_TOL:
                self.phase = 5

        # ---- Phase 5: lower to goal height -----------------------------
        elif self.phase == 5:
            target = np.array([goal_pos[0], goal_pos[1],
                               goal_pos[2] + 0.02])
            delta  = target - ee_pos
            action[:3] = np.clip(self.GAIN * delta, -1, 1)
            action[3]  = -1.0
            if np.abs(delta[2]) < self.Z_TOL and \
               np.linalg.norm(delta[:2]) < self.XY_TOL:
                self.phase = 6

        # ---- Phase 6: release gripper ----------------------------------
        elif self.phase == 6:
            action[3] = 1.0    # open
            action[2] = 0.5    # move up slightly
            self.release_steps += 1
            if self.release_steps >= 8:
                self.phase = 7

        # ---- Phase 7: done – no-op ------------------------------------
        else:
            action = np.zeros(4, dtype=np.float32)

        return action

    @property
    def done(self) -> bool:
        return self.phase == 7
