"""IK teacher without memory: the right move from any situation.

IKExpert follows a fixed list of stages, which a policy cannot see. This one
decides only from the current commanded angles and the camera's cube estimate,
so a policy can copy it, and it can correct a policy that has gone wrong.
"""
import numpy as np

from envs.pick_place_env import STEP_SIZE
from ik import solve_ik

OPEN, CLOSED = 0.022, 0.0
HOVER, CLEAR, GRASP = 0.07, 0.045, 0.017


class ReactiveExpert:
    def __init__(self, env):
        self.env = env.unwrapped

    def reset(self):
        pass

    def _decide(self):
        """Wanted grasp point position, roll change and gripper opening."""
        env = self.env
        hand, _ = env.hand_estimate()
        cube, goal, grip = env.cube_pos, env.goal, env.cmd[5]
        to_cube = np.linalg.norm(cube[:2] - hand[:2])
        to_goal = np.linalg.norm(cube[:2] - goal)
        around = to_cube < 0.025 and abs(cube[2] - hand[2]) < 0.03
        bottom = hand[2] < GRASP + 0.004
        low = cube[2] < 0.021 or bottom

        # placed: let go, then move up
        if low and (to_goal < 0.006 or (grip > 0.002 and to_goal < 0.017)):
            if grip < 0.018 and around:
                return hand, 0.0, OPEN
            return np.array([*hand[:2], HOVER]), 0.0, OPEN

        # holding the cube: up, across, down
        if around and (grip < 0.002 or cube[2] > 0.028):
            aim = goal - (cube[:2] - hand[:2])  # bring the cube to the goal
            if to_goal < 0.006:
                return np.array([*aim, GRASP + 0.002]), 0.0, CLOSED
            if to_goal < 0.02:  # small correction at the current height
                return np.array([*aim, hand[2]]), 0.0, CLOSED
            return self._over(hand, aim), 0.0, CLOSED

        # not holding it: above, down, close
        roll = env.roll_error()
        if abs(env.cmd[4] + roll) > 1.5:
            roll -= np.sign(roll) * np.pi / 2
        if bottom and to_cube < 0.02 and grip < 0.021:
            return hand, 0.0, CLOSED  # already closing: finish it
        if to_cube < (0.006 if hand[2] > CLEAR else 0.01) and abs(roll) < 0.15:
            if bottom:
                return np.array([*cube[:2], GRASP]), roll, CLOSED
            height = GRASP if grip > 0.021 or hand[2] < 0.03 else hand[2]
            return np.array([*cube[:2], height]), roll, OPEN
        return self._over(hand, cube[:2]), roll, OPEN

    @staticmethod
    def _over(hand, xy):
        """Travel to a point above xy; the higher the hand, the more sideways."""
        part = np.clip((hand[2] - 0.04) / 0.02, 0, 1)
        return np.array([*(hand[:2] + part * (xy - hand[:2])), HOVER])

    def act(self):
        env = self.env
        point, roll, grip = self._decide()
        hand, _ = env.hand_estimate()
        # aim a short way ahead, so the hand moves in a straight line
        ahead = point - hand
        point = hand + ahead * min(1.0, 0.03 / max(np.linalg.norm(ahead), 1e-6))
        radius = np.linalg.norm(point[:2])
        point[:2] *= np.clip(radius, 0.09, 0.185) / max(radius, 1e-6)
        q = solve_ik(env.nominal, point)
        if q is None:
            q = env.nominal.key("home").ctrl[:4]
        action = (np.array([*q, env.cmd[4] + roll, grip]) - env.cmd) / STEP_SIZE
        action[:5] /= max(1.0, np.abs(action[:5]).max())
        return np.clip(action, -1, 1).astype(np.float32)
