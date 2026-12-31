"""The scripted IK controller for PickPlaceEnv: the baseline, and the teacher.

It uses only what the policy can see: the commanded angles and the camera's
estimate of the cube.
"""
import numpy as np

from envs.pick_place_env import STEP_SIZE
from ik import solve_ik

OPEN, CLOSED = 0.022, 0.0
HOVER, GRASP = 0.07, 0.017
# (where, height, gripper, steps to wait after arriving)
PLAN = [
    ("cube", HOVER, OPEN, 1),
    ("cube", 0.045, OPEN, 0),
    ("cube", GRASP, OPEN, 2),
    ("cube", GRASP, CLOSED, 2),
    ("cube", HOVER, CLOSED, 0),
    ("goal", HOVER, CLOSED, 2),
    ("goal", 0.045, CLOSED, 0),
    ("goal", GRASP + 0.003, CLOSED, 2),
    ("goal", GRASP + 0.003, OPEN, 1),
    ("goal", HOVER, OPEN, 0),
]


class IKExpert:
    def __init__(self, env):
        self.env = env.unwrapped
        self.reset()

    def reset(self):
        self.stage, self.wait, self.target = 0, 0, None
        self.cube = None

    def _plan(self):
        env = self.env
        where, z, grip, _ = PLAN[self.stage]
        if self.cube is None:
            self.cube = env.cube_pos[:2].copy()
            self.roll = env.cmd[4] + env.roll_error()
            if abs(self.roll) > 1.5:
                self.roll -= np.sign(self.roll) * np.pi / 2
        xy = self.cube if where == "cube" else env.goal
        q = solve_ik(env.nominal, np.array([*xy, z]))
        if q is None:
            q = env.cmd[:4]
        self.target = np.array([*q, self.roll, grip])

    def act(self):
        if self.target is None:
            self._plan()
        delta = self.target - self.env.cmd
        if np.all(np.abs(delta) < 0.1 * STEP_SIZE):
            self.wait += 1
            if self.wait > PLAN[self.stage][3] and self.stage < len(PLAN) - 1:
                self.stage, self.wait = self.stage + 1, 0
                self._plan()
                delta = self.target - self.env.cmd
        # one factor for all joints keeps the path straight in joint space
        action = delta / STEP_SIZE
        return (action / max(1.0, np.abs(action).max())).astype(np.float32)
