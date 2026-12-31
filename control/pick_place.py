"""Scripted pick-and-place with inverse kinematics: the baseline controller.

python control/pick_place.py               watch it in the viewer
python control/pick_place.py --trials 100  measure it without graphics
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from ik import solve_ik

XML = Path(__file__).resolve().parent.parent / "sim" / "arm.xml"
OPEN, CLOSED = 0.022, 0.0
HOVER, GRASP = 0.07, 0.017  # grasp point heights above the table (m)


class PickPlace:
    def __init__(self, viewer=None):
        self.viewer = viewer
        self.data = mujoco.MjData(model)

    def move(self, goal, seconds):
        """Smoothly move the actuator targets to `goal`."""
        start = self.data.ctrl.copy()
        steps = int(seconds / model.opt.timestep)
        for i in range(steps):
            s = min(1.0, (i + 1) / (0.8 * steps))
            s = s * s * (3 - 2 * s)
            self.data.ctrl[:] = start + s * (goal - start)
            tick = time.time()
            mujoco.mj_step(model, self.data)
            if self.viewer:
                self.viewer.sync()
                time.sleep(max(0.0, model.opt.timestep - (time.time() - tick)))

    def target(self, xy, z, roll, grip):
        q = solve_ik(model, np.array([xy[0], xy[1], z]))
        if q is None:
            raise ValueError(f"unreachable point {xy}, z={z}")
        return np.array([*q, roll, grip])

    def run(self, cube_xy, cube_yaw, goal_xy):
        d = self.data
        mujoco.mj_resetDataKeyframe(model, d, model.key("home").id)
        adr = model.joint("cube_joint").qposadr[0]
        d.qpos[adr:adr + 7] = [*cube_xy, 0.015,
                               np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
        self.move(d.ctrl.copy(), 0.5)

        def roll_for(xy, yaw):
            # line the fingers up with a face of the cube
            r = np.arctan2(xy[1], xy[0]) - yaw
            return (r + np.pi / 4) % (np.pi / 2) - np.pi / 4

        r1 = roll_for(cube_xy, cube_yaw)
        r2 = roll_for(goal_xy, 0.0)
        self.move(self.target(cube_xy, HOVER, r1, OPEN), 1.2)
        for z in (0.045, GRASP):
            self.move(self.target(cube_xy, z, r1, OPEN), 0.6)
        self.move(self.target(cube_xy, GRASP, r1, CLOSED), 0.6)
        self.move(self.target(cube_xy, HOVER, r1, CLOSED), 0.8)
        self.move(self.target(goal_xy, HOVER, r2, CLOSED), 1.2)
        self.move(self.target(goal_xy, GRASP + 0.003, r2, CLOSED), 1.0)
        self.move(self.target(goal_xy, GRASP + 0.003, r2, OPEN), 0.5)
        self.move(self.target(goal_xy, HOVER, r2, OPEN), 0.8)

        cube = d.body("cube").xpos
        error = np.linalg.norm(cube[:2] - goal_xy)
        success = bool(error < 0.02 and cube[2] < 0.025)
        return success, error


def random_point(rng):
    radius = rng.uniform(0.10, 0.17)
    angle = rng.uniform(-1.0, 1.0)
    return np.array([radius * np.cos(angle), radius * np.sin(angle)])


def random_task(rng):
    cube = random_point(rng)
    goal = random_point(rng)
    while np.linalg.norm(goal - cube) < 0.07:
        goal = random_point(rng)
    return cube, rng.uniform(-np.pi / 4, np.pi / 4), goal


model = mujoco.MjModel.from_xml_path(str(XML))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.trials:
        results = [PickPlace().run(*random_task(rng)) for _ in range(args.trials)]
        wins = [e for ok, e in results if ok]
        print(f"Success rate: {len(wins)}/{args.trials}")
        if wins:
            print(f"Mean placing error (successful): {1000 * np.mean(wins):.1f} mm")
    else:
        demo = PickPlace()
        with mujoco.viewer.launch_passive(model, demo.data) as viewer:
            demo.viewer = viewer
            while viewer.is_running():
                ok, error = demo.run(*random_task(rng))
                print("success" if ok else "failed", f"{1000 * error:.1f} mm")