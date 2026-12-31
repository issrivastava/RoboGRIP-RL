"""Watch the arm work behind the safety layer.

python demo.py            a simulated person walks up to the arm
python demo.py --camera   you are the person, seen by your webcam
python demo.py --record demo.mp4 --seconds 25   save a video, no window

Keys: E emergency stop, R release it, Q quit.
Webcam images stay in memory; they are saved only if you add --record.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "control")]

import cv2
import mujoco
import numpy as np

import pick_place
from safety.safety_layer import (ESTOP, HUMAN_STOP, LIMITED, NO_SENSOR, OK,
                                 SLOWED)

WIDTH, HEIGHT, FPS = 640, 480, 25
GREEN, AMBER, RED = (80, 200, 80), (0, 180, 255), (60, 60, 240)  # BGR
LABELS = {
    OK: ("RUNNING", GREEN),
    LIMITED: ("RUNNING", GREEN),
    SLOWED: ("SLOWED: person nearby", AMBER),
    HUMAN_STOP: ("STOPPED: person too close", RED),
    NO_SENSOR: ("STOPPED: no camera reading", RED),
    ESTOP: ("EMERGENCY STOP: press R to release", RED),
}


class Quit(Exception):
    pass


def text(image, message, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(image, message, (13, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, message, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


class Demo:
    def __init__(self, args):
        self.args = args
        self.watcher = None
        if args.camera:
            from vision.human_detector import CameraWatcher
            self.watcher = CameraWatcher(args.index)
        self.arm = pick_place.PickPlace(safe=True, human=self.human,
                                        on_step=self.on_step)
        self.time = 0.0        # simulated seconds over all tasks
        self.distance = None
        self.hand = None
        self.result = "first task"
        self.renderer = mujoco.Renderer(pick_place.model, HEIGHT, WIDTH)
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = [0.22, 0, 0.08]
        self.view.distance, self.view.azimuth, self.view.elevation = 0.9, 125, -25
        self.video = None
        if args.record:
            self.video = cv2.VideoWriter(
                args.record, cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                (WIDTH * (2 if args.camera else 1), HEIGHT))
            if not self.video.isOpened():
                raise RuntimeError(f"cannot write {args.record}")
        self.next_tick = time.perf_counter()

    def human(self, _):
        if self.watcher:
            distance = self.watcher.new_distance()
        else:
            self.hand = pick_place.simulated_hand(self.time)
            distance = self.arm.distance_to(self.hand)
        if distance is not None:
            self.distance = distance
        return distance

    def add(self, kind, size, position, color):
        scene = self.renderer.scene
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.array(size, float),
                            np.array(position, float), np.eye(3).flatten(),
                            np.array(color, dtype=np.float32))
        scene.ngeom += 1
        return scene.geoms[scene.ngeom - 1]

    def draw(self, status):
        label, color = LABELS[status]
        self.renderer.update_scene(self.arm.data, self.view)
        rgba = [c / 255 for c in reversed(color)] + [1]
        self.add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.018, 0.001, 0],
                 [*self.arm.goal_xy, 0.001], [0.2, 0.5, 1, 1])
        if self.hand is not None:
            skin = [0.9, 0.7, 0.55, 1]
            self.add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], self.hand, skin)
            forearm = self.add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0],
                               [0, 0, 0], skin)
            mujoco.mjv_connector(forearm, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.025,
                                 self.hand, self.hand + [0.28, 0, 0.05])
            points = self.arm.layer.arm_points()
            nearest = points[np.argmin(np.linalg.norm(points - self.hand, axis=1))]
            line = self.add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0],
                            [0, 0, 0], rgba)
            mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.003,
                                 nearest, self.hand)
        image = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        text(image, label, 30, color, 0.75)
        if self.distance is not None:
            text(image, "Person: none seen" if np.isinf(self.distance)
                 else f"Person: {100 * self.distance:.0f} cm away", 58)
        text(image, f"Task: {self.arm.stage}   Last: {self.result}", HEIGHT - 16)
        if self.watcher:
            view = self.watcher.view
            if view is None:
                view = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
            view = cv2.resize(view, (WIDTH, HEIGHT))
            text(view, "Camera", 30)
            image = np.hstack([image, view])
        return image

    def on_step(self, status):
        """Called by PickPlace after every control step."""
        previous = self.time
        self.time += pick_place.CONTROL_DT
        if self.args.seconds and self.time > self.args.seconds:
            raise Quit
        if int(self.time * FPS) != int(previous * FPS):
            image = self.draw(status)
            if self.video:
                self.video.write(image)
            else:
                cv2.imshow("RoboGrip", image)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("e"):
                    self.arm.layer.estop()
                elif key == ord("r"):
                    self.arm.layer.clear_estop()
                elif key == ord("q") or cv2.getWindowProperty(
                        "RoboGrip", cv2.WND_PROP_VISIBLE) < 1:
                    raise Quit
        if self.watcher or not self.video:  # real time
            self.next_tick += pick_place.CONTROL_DT
            wait = self.next_tick - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.2:
                self.next_tick = time.perf_counter()

    def run(self):
        rng = np.random.default_rng(self.args.seed)
        try:
            while True:
                ok, error = self.arm.run(*pick_place.random_task(rng))
                self.result = (f"placed, {1000 * error:.0f} mm off" if ok
                               else "failed")
        except (Quit, KeyboardInterrupt):
            pass
        finally:
            if self.watcher:
                self.watcher.close()
            if self.video:
                self.video.release()
            self.renderer.close()
            if not self.video:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--index", type=int, default=0, help="which camera")
    parser.add_argument("--record", metavar="FILE")
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.record and not args.seconds:
        args.seconds = 25
    Demo(args).run()
