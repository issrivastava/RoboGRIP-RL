"""Independent safety layer: the last check before commands reach the motors.

It knows nothing about the policy. Every control step:

    layer.update_human(distance)          # metres, inf = nobody seen
    command, status = layer.filter(target, dt)

It can only slow, shorten or stop a movement. It is software, so the real arm
still needs a physical switch that cuts servo power.
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).resolve().parent.parent / "sim" / "arm.xml"

OK = "ok"
SLOWED = "slowed"          # a person is nearby
LIMITED = "limited"        # joint, speed or workspace limit applied
HUMAN_STOP = "human_stop"  # a person is too close; resumes when they leave
NO_SENSOR = "no_sensor"    # no recent human reading; resumes when it returns
ESTOP = "estop"            # latched until clear_estop()

# Pairs of parts that must stay apart
HAND = ("wrist", "palm", "finger_l", "finger_r")
PAIRS = (
    [(a, b) for a in ("forearm", *HAND) for b in ("table", "base", "turret")]
    + [(a, "upper_arm") for a in HAND]
    + [(a, "forearm") for a in HAND[1:]]
)


@dataclass
class SafetyConfig:
    # PLACEHOLDERS: tune the distances and speeds on the real arm
    max_speed: tuple = (1.0, 1.0, 1.0, 1.0, 2.0, 0.05)  # rad/s, gripper m/s
    # m, between the pairs above. Covers about 5 mm of gravity sag in the
    # simulation; grasping needs it below 0.007. Measure sag on the real arm.
    clearance: float = 0.006
    brake_time: float = 0.1       # s, larger brakes earlier near a limit
    max_radius: float = 0.26      # m, grasp point from the base axis
    max_height: float = 0.35      # m, grasp point above the table
    slow_distance: float = 0.60   # m, start slowing down
    stop_distance: float = 0.30   # m, stop
    resume_margin: float = 0.05   # m, extra distance needed to resume
    min_speed_scale: float = 0.2  # speed just outside stop_distance
    sensor_timeout: float = 0.3   # s without a human reading
    max_dt: float = 0.1           # s, a stalled loop cannot cause a big jump


class SafetyLayer:
    """Filters targets for the 6 actuators, in the order used in arm.xml."""

    def __init__(self, config=None):
        self.config = config or SafetyConfig()
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.speed = np.array(self.config.max_speed)
        self.qadr = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.finger = self.model.joint("finger_right").qposadr[0]
        self.pairs = [(self.model.geom(a).id, self.model.geom(b).id)
                      for a, b in PAIRS]
        self.estopped = False
        self.reset(self.model.key("home").ctrl)

    def reset(self, command):
        """Tell the layer where the arm is now. Does not clear an e-stop."""
        command = np.array(command, dtype=float)
        if command.shape != self.low.shape or not np.all(np.isfinite(command)):
            raise ValueError("reset needs 6 finite actuator positions")
        self.command = command
        self.human_distance = 0.0  # unknown counts as too close
        self.human_age = np.inf
        self.human_stopped = False

    def update_human(self, distance):
        """Nearest person to the arm in metres; inf if nobody is visible.

        Call only when the camera delivered a frame. Bad values count as 0.
        """
        valid = distance is not None and distance >= 0  # False for NaN
        self.human_distance = float(distance) if valid else 0.0
        self.human_age = 0.0

    def estop(self):
        self.estopped = True

    def clear_estop(self):
        """Call only after a person has checked the arm."""
        self.estopped = False

    def arm_points(self):
        """Points along the arm (m), to measure a person's distance from."""
        d = self.data
        d.qpos[self.qadr] = self.command
        d.qpos[self.finger] = self.command[5]
        mujoco.mj_kinematics(self.model, d)
        chain = [d.body(n).xpos for n in ("turret", "upper_arm", "forearm", "wrist")]
        chain.append(d.site("grasp_point").xpos)
        return np.array([a + f * (b - a) for a, b in zip(chain, chain[1:])
                         for f in np.linspace(0, 1, 5)])

    def slack(self, command):
        """Metres to the nearest workspace limit; negative means violated."""
        c, d = self.config, self.data
        d.qpos[self.qadr] = command
        d.qpos[self.finger] = command[5]
        mujoco.mj_kinematics(self.model, d)
        hand = d.site("grasp_point").xpos
        slack = min(c.max_radius - np.hypot(hand[0], hand[1]),
                    c.max_height - hand[2])
        for a, b in self.pairs:
            gap = mujoco.mj_geomDistance(self.model, d, a, b, 0.1, None)
            slack = min(slack, gap - c.clearance)
        return slack

    def _human_scale(self):
        """Allowed fraction of full speed, and the reason."""
        c = self.config
        if self.human_age > c.sensor_timeout:
            return 0.0, NO_SENSOR
        limit = c.stop_distance + (c.resume_margin if self.human_stopped else 0.0)
        self.human_stopped = self.human_distance < limit
        if self.human_stopped:
            return 0.0, HUMAN_STOP
        if self.human_distance >= c.slow_distance:
            return 1.0, OK
        x = ((self.human_distance - c.stop_distance)
             / (c.slow_distance - c.stop_distance))
        return c.min_speed_scale + x * (1 - c.min_speed_scale), SLOWED

    def filter(self, target, dt):
        """Return (safe command, status) for the requested target."""
        try:
            target = np.asarray(target, dtype=float)
            valid = target.shape == self.low.shape and np.all(np.isfinite(target))
        except (TypeError, ValueError):
            valid = False
        if not valid or not np.isfinite(dt) or dt < 0:
            self.estop()  # the controller is broken
        else:
            self.human_age += dt
        if self.estopped:
            return self.command.copy(), ESTOP

        scale, status = self._human_scale()
        if scale == 0.0:
            return self.command.copy(), status

        # Same factor for all joints, so the direction of motion is kept
        step = np.clip(target, self.low, self.high) - self.command
        allowed = self.speed * scale * min(dt, self.config.max_dt)
        step *= min(1.0, np.min(allowed / np.maximum(np.abs(step), 1e-12)))

        # Shorten the step until it is inside the workspace. The arm has
        # momentum, so each step may use up only part of the remaining slack:
        # this brakes smoothly instead of stopping dead at the limit. If
        # already outside, allow only steps that do not make it worse.
        slack = self.slack(self.command)
        brake = np.exp(-min(dt, self.config.max_dt) / self.config.brake_time)
        floor = slack * brake if slack > 0 else slack
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0):
            new = self.command + fraction * step
            if fraction == 0.0 or self.slack(new) >= floor:
                break
        self.command = new
        if status == OK and not np.allclose(new, target, atol=1e-6):
            status = LIMITED
        return new.copy(), status
