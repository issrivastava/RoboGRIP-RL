"""Gymnasium environment: move the grasp point to a random target."""
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces

XML = Path(__file__).resolve().parent.parent / "sim" / "arm.xml"
JOINTS = ["base_yaw", "shoulder", "elbow", "wrist_pitch"]
MAX_STEP = 0.05      # rad per control step (1 rad/s at 20 Hz)
SUBSTEPS = 25        # 25 x 2 ms = 50 ms per control step
SUCCESS_DIST = 0.015  # m


class ReachEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.viewer = None
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.fk = mujoco.MjData(self.model)  # "where should the hand be?"
        self.qadr = [self.model.joint(n).qposadr[0] for n in JOINTS]
        self.low = np.array([self.model.joint(n).range[0] for n in JOINTS])
        self.high = np.array([self.model.joint(n).range[1] for n in JOINTS])
        self.table = self.model.geom("table").id
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        # commanded angles, estimated hand position, target, difference
        self.observation_space = spaces.Box(-np.inf, np.inf, (13,), np.float32)

    def _hand_estimate(self):
        # The real servos give no feedback, so use only the commanded angles
        self.fk.qpos[self.qadr] = self.cmd
        mujoco.mj_kinematics(self.model, self.fk)
        return self.fk.site("grasp_point").xpos.copy()

    def _obs(self):
        hand = self._hand_estimate()
        scaled = 2 * (self.cmd - self.low) / (self.high - self.low) - 1
        return np.concatenate(
            [scaled, 5 * hand, 5 * self.goal, 10 * (self.goal - hand)]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        # park the cube out of the way for the reaching task
        adr = self.model.joint("cube_joint").qposadr[0]
        self.data.qpos[adr:adr + 2] = [-0.4, 0.0]

        home = self.data.ctrl[:4].copy()
        self.cmd = np.clip(home + rng.uniform(-0.2, 0.2, 4), self.low, self.high)
        self.data.qpos[self.qadr] = self.cmd
        self.data.ctrl[:4] = self.cmd
        mujoco.mj_forward(self.model, self.data)

        radius = rng.uniform(0.10, 0.17)
        angle = rng.uniform(-1.0, 1.0)
        self.goal = np.array([radius * np.cos(angle), radius * np.sin(angle),
                              rng.uniform(0.02, 0.07)])
        if self.render_mode == "human":
            self.render()
        return self._obs(), {}

    def _touching_table(self):
        cube = self.model.geom("cube").id
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if self.table in pair and cube not in pair:
                return True
        return False

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        wanted = self.cmd + MAX_STEP * action
        self.cmd = np.clip(wanted, self.low, self.high)
        hit_limit = bool(np.any(wanted != self.cmd))
        self.data.ctrl[:4] = self.cmd

        collided = False
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            collided |= self._touching_table()

        dist = float(np.linalg.norm(self.data.site("grasp_point").xpos - self.goal))
        success = dist < SUCCESS_DIST and not collided
        reward = (-5.0 * dist
                  + (1.0 if success else 0.0)
                  - 0.02 * float(np.square(action).sum())
                  - (1.0 if collided else 0.0)
                  - (0.1 if hit_limit else 0.0))

        if self.render_mode == "human":
            self.render()
        info = {"is_success": success, "distance": dist, "collision": collided}
        # the time limit is added by gym.wrappers.TimeLimit
        return self._obs(), reward, False, False, info

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        with self.viewer.lock():
            scene = self.viewer.user_scn
            mujoco.mjv_initGeom(
                scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.008, 0, 0]), self.goal, np.eye(3).flatten(),
                np.array([0.1, 0.9, 0.1, 0.8], dtype=np.float32))
            scene.ngeom = 1
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None