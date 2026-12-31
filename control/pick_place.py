"""Scripted pick-and-place with inverse kinematics: the baseline controller.

python control/pick_place.py               watch it in the viewer
python control/pick_place.py --trials 100  measure it without graphics
Add --safe to put the safety layer in between, and --person to also have a
simulated person reach towards the arm. See demo.py for a view of this.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ik import solve_ik
from safety.safety_layer import ESTOP, HUMAN_STOP, NO_SENSOR, SafetyLayer

XML = Path(__file__).resolve().parent.parent / "sim" / "arm.xml"
OPEN, CLOSED = 0.022, 0.0
HOVER, GRASP = 0.07, 0.017  # grasp point heights above the table (m)
CONTROL_DT = 0.02  # s between commands with the safety layer
LINK_RADIUS = 0.03  # m, arm thickness when measuring distance to a person


def simulated_hand(t):
    """A hand that reaches towards the arm and leaves again, every 14 s."""
    reach = np.clip(1.6 * np.sin(2 * np.pi * (t - 3) / 14), 0, 1)
    return np.array([1.0 - 0.6 * reach, 0.05, 0.15])


class PickPlace:
    def __init__(self, viewer=None, safe=False, human=None, on_step=None):
        """human(t): metres to the nearest person, None for no reading."""
        self.viewer = viewer
        self.data = mujoco.MjData(model)
        self.layer = SafetyLayer() if safe else None
        self.human = human or (lambda t: np.inf)
        self.on_step = on_step
        self.stage = ""
        self.goal_xy = np.zeros(2)
        self.stopped_time = 0.0

    def distance_to(self, point):
        gaps = np.linalg.norm(self.layer.arm_points() - point, axis=1)
        return max(0.0, gaps.min() - LINK_RADIUS)

    def safe_move(self, goal, seconds):
        """Like move(), but the plan waits whenever the layer holds the arm."""
        start = self.data.ctrl.copy()
        t, stuck = 0.0, 0.0
        while True:
            s = min(1.0, t / (0.8 * seconds))
            s = s * s * (3 - 2 * s)
            target = start + s * (goal - start)
            distance = self.human(self.data.time)
            if distance is not None:
                self.layer.update_human(distance)
            command, status = self.layer.filter(target, CONTROL_DT)
            self.data.ctrl[:] = command
            for _ in range(round(CONTROL_DT / model.opt.timestep)):
                mujoco.mj_step(model, self.data)
            if self.on_step:
                self.on_step(status)
            elif status == ESTOP:
                raise RuntimeError("emergency stop")

            if status in (ESTOP, HUMAN_STOP, NO_SENSOR):
                self.stopped_time += CONTROL_DT
            elif np.abs(command - target).max() < 1e-3:
                t, stuck = t + CONTROL_DT, 0.0
                if t >= seconds:
                    return
            else:
                stuck += CONTROL_DT
                if stuck > 10:
                    raise RuntimeError("the safety layer blocks this movement")

    def move(self, goal, seconds):
        """Smoothly move the actuator targets to `goal`."""
        if self.layer:
            return self.safe_move(goal, seconds)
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
        self.goal_xy = goal_xy
        if self.layer:
            self.layer.reset(d.ctrl)
        self.stage = "start"
        self.move(d.ctrl.copy(), 0.5)

        def roll_for(xy, yaw):
            # line the fingers up with a face of the cube
            r = np.arctan2(xy[1], xy[0]) - yaw
            return (r + np.pi / 4) % (np.pi / 2) - np.pi / 4

        r1 = roll_for(cube_xy, cube_yaw)
        r2 = roll_for(goal_xy, 0.0)
        self.stage = "reach for cube"
        self.move(self.target(cube_xy, HOVER, r1, OPEN), 1.2)
        for z in (0.045, GRASP):
            self.move(self.target(cube_xy, z, r1, OPEN), 0.6)
        self.stage = "grasp and lift"
        self.move(self.target(cube_xy, GRASP, r1, CLOSED), 0.6)
        self.move(self.target(cube_xy, HOVER, r1, CLOSED), 0.8)
        self.stage = "carry to goal"
        self.move(self.target(goal_xy, HOVER, r2, CLOSED), 1.2)
        self.move(self.target(goal_xy, GRASP + 0.003, r2, CLOSED), 1.0)
        self.stage = "release"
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
    parser.add_argument("--safe", action="store_true")
    parser.add_argument("--person", action="store_true")
    args = parser.parse_args()
    if args.person and not args.safe:
        parser.error("--person needs --safe")
    if args.safe and not args.trials:
        parser.error("--safe needs --trials; use demo.py to watch")
    rng = np.random.default_rng(args.seed)

    if args.trials:
        results, times, stops = [], [], []
        for _ in range(args.trials):
            arm = PickPlace(safe=args.safe)
            if args.person:
                offset = rng.uniform(0, 14)
                arm.human = lambda t: arm.distance_to(simulated_hand(t + offset))
            results.append(arm.run(*random_task(rng)))
            times.append(arm.data.time)
            stops.append(arm.stopped_time)
        wins = [e for ok, e in results if ok]
        print(f"Success rate: {len(wins)}/{args.trials}")
        if wins:
            print(f"Mean placing error (successful): {1000 * np.mean(wins):.1f} mm")
        print(f"Mean task time: {np.mean(times):.1f} s, "
              f"of which stopped: {np.mean(stops):.1f} s")
    else:
        demo = PickPlace()
        with mujoco.viewer.launch_passive(model, demo.data) as viewer:
            demo.viewer = viewer
            while viewer.is_running():
                ok, error = demo.run(*random_task(rng))
                print("success" if ok else "failed", f"{1000 * error:.1f} mm")