"""Gymnasium environment: grasp the cube, put it on the goal and let go.

With randomize=True every episode gets a slightly different robot, cube and
camera error, to prepare the policy for the real arm (domain randomization).
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces

XML = Path(__file__).resolve().parent.parent / "sim" / "arm.xml"
DT = 0.05
SUBSTEPS = 25
EPISODE_STEPS = 220  # 11 s
# largest change per step: the safety layer's speed limits times DT
STEP_SIZE = np.array([0.05, 0.05, 0.05, 0.05, 0.10, 0.0025])
SUCCESS_DIST = 0.02  # m


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}
    step_size = STEP_SIZE

    def __init__(self, randomize=True, render_mode=None):
        self.randomize = randomize
        self.render_mode = render_mode
        self.viewer = None
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.nominal = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.fk = mujoco.MjData(self.nominal)  # where the hand should be
        m = self.model
        self.low, self.high = m.actuator_ctrlrange.T.copy()
        self.qadr = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.finger = m.joint("finger_right").qposadr[0]
        self.cube_adr = m.joint("cube_joint").qposadr[0]
        self.cube_geom, self.cube_body = m.geom("cube").id, m.body("cube").id
        self.table = m.geom("table").id
        self.fingers = {m.geom("finger_l").id, m.geom("finger_r").id}
        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (25,), np.float32)

    # ---- randomization ----

    def _randomize(self):
        rng, m, n = self.np_random, self.model, self.nominal
        on = 1.0 if self.randomize else 0.0

        def vary(amount, size=None):
            return 1.0 + on * rng.uniform(-amount, amount, size)

        self.half = 0.015 * vary(0.1)
        m.geom_size[self.cube_geom] = self.half
        mass = 0.01 * (1.0 + on * rng.uniform(-0.5, 2.0))
        m.body_mass[self.cube_body] = mass
        m.body_inertia[self.cube_body] = mass * (2 * self.half) ** 2 / 6
        m.geom_friction[:, 0] = n.geom_friction[:, 0] * vary(0.3)
        arm = slice(0, 5)
        gain = vary(0.25, 5)
        m.actuator_gainprm[arm, 0] = n.actuator_gainprm[arm, 0] * gain
        m.actuator_biasprm[arm, 1] = n.actuator_biasprm[arm, 1] * gain
        m.actuator_forcerange[arm] = n.actuator_forcerange[arm] * vary(0.2)
        m.dof_damping[:5] = n.dof_damping[:5] * vary(0.3, 5)
        links = slice(1, self.cube_body)
        weight = vary(0.2)
        m.body_mass[links] = n.body_mass[links] * weight
        m.body_inertia[links] = n.body_inertia[links] * weight
        mujoco.mj_setConst(m, self.data)

        self.offset = on * np.append(rng.uniform(-0.015, 0.015, 5), 0.0)
        self.delay = int(on * rng.integers(0, 2))  # control steps
        self.xy_bias = on * rng.uniform(-0.004, 0.004, 2)
        self.yaw_bias = on * rng.uniform(-0.07, 0.07)
        self.jitter = on * 0.001

    # ---- observation ----

    def hand_estimate(self):
        """Position and pointing direction from the commanded angles only."""
        self.fk.qpos[self.qadr] = self.cmd
        self.fk.qpos[self.finger] = self.cmd[5]
        mujoco.mj_kinematics(self.nominal, self.fk)
        site = self.fk.site("grasp_point")
        return site.xpos.copy(), site.xmat.reshape(3, 3)[:, 2].copy()

    def cube_true(self):
        q = self.data.qpos[self.cube_adr:self.cube_adr + 7]
        yaw = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]),
                         1 - 2 * (q[5] ** 2 + q[6] ** 2))
        return q[:3].copy(), yaw

    def _see_cube(self):
        """What the camera would report."""
        pos, yaw = self.cube_true()
        pos[:2] += self.xy_bias
        pos += self.jitter * self.np_random.standard_normal(3)
        self.cube_pos, self.cube_yaw = pos, yaw + self.yaw_bias

    def roll_error(self):
        """Finger angle relative to the nearest cube face, -45 to 45 deg."""
        wanted = np.arctan2(self.cube_pos[1], self.cube_pos[0]) - self.cube_yaw
        return (wanted - self.cmd[4] + np.pi / 4) % (np.pi / 2) - np.pi / 4

    def _obs(self):
        hand, axis = self.hand_estimate()
        goal = np.array([*self.goal, 0.015])
        roll = 4 * self.roll_error()
        scaled = 2 * (self.cmd - self.low) / (self.high - self.low) - 1
        return np.concatenate([
            scaled, 5 * hand, axis, 10 * (self.cube_pos - hand),
            [np.cos(roll), np.sin(roll)], 5 * self.cube_pos,
            10 * (goal - self.cube_pos), 5 * self.goal,
        ]).astype(np.float32)

    # ---- episode ----

    def _random_point(self):
        r, a = self.np_random.uniform(0.10, 0.17), self.np_random.uniform(-1, 1)
        return np.array([r * np.cos(a), r * np.sin(a)])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self._randomize()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        cube, self.goal = self._random_point(), self._random_point()
        while np.linalg.norm(self.goal - cube) < 0.07:
            self.goal = self._random_point()
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        a = self.cube_adr
        self.data.qpos[a:a + 7] = [*cube, self.half,
                                   np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.cmd = self.nominal.key("home").ctrl.copy()
        self.cmd[:5] += rng.uniform(-0.1, 0.1, 5)
        self.queue = [self.cmd.copy()] * (self.delay + 1)
        self.data.ctrl[:] = self.cmd + self.offset
        self.data.qpos[self.qadr] = self.data.ctrl
        self.data.qpos[self.finger] = self.cmd[5]
        mujoco.mj_forward(self.model, self.data)
        self._see_cube()
        if self.render_mode == "human":
            self.render()
        return self._obs(), {}

    def _contacts(self):
        """(arm touches table, number of fingers touching the cube)"""
        table, touching = False, set()
        for g1, g2 in self.data.contact.geom[:self.data.ncon]:
            pair = {int(g1), int(g2)}
            if self.cube_geom in pair:
                touching |= pair & self.fingers
            elif self.table in pair:
                table = True
        return table, len(touching)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.cmd = np.clip(self.cmd + STEP_SIZE * action, self.low, self.high)
        self.queue.append(self.cmd.copy())
        self.data.ctrl[:] = self.queue.pop(0) if self.delay else self.queue[-1]
        self.queue = self.queue[-(self.delay + 1):]
        self.data.ctrl[:] += self.offset
        collided = False
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            collided |= self._contacts()[0]
        fingers = self._contacts()[1]
        self._see_cube()

        cube, _ = self.cube_true()
        hand = self.data.site("grasp_point").xpos
        reach = float(np.linalg.norm(hand - cube))
        error = float(np.linalg.norm(cube[:2] - self.goal))
        grasped = fingers == 2
        on_table = cube[2] < self.half + 0.004
        placed = error < SUCCESS_DIST and on_table and fingers == 0
        success = bool(placed and hand[2] > cube[2] + 0.03)

        if success:
            reward = 7.0
        elif placed:
            reward = 5.0 + min(1.0, max(0.0, hand[2] - cube[2]) / 0.03)
        elif grasped:
            reward = 2.0 + 2.0 * (1 - np.tanh(8 * error))
            reward += 0.5 if not on_table and error > SUCCESS_DIST else 0.0
        else:
            reward = 1 - np.tanh(8 * reach)
        reward -= 0.02 * float(np.square(action).sum()) + (1.0 if collided else 0.0)

        if self.render_mode == "human":
            self.render()
        info = {"is_success": success, "distance": error, "collision": collided,
                "grasped": grasped}
        return self._obs(), 0.2 * float(reward), False, False, info

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        with self.viewer.lock():
            scene = self.viewer.user_scn
            mujoco.mjv_initGeom(
                scene.geoms[0], mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.018, 0.001, 0]), np.array([*self.goal, 0.001]),
                np.eye(3).flatten(), np.array([0.2, 0.5, 1, 1], np.float32))
            scene.ngeom = 1
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
