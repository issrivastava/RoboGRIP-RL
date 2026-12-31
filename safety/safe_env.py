"""Put the safety layer between a policy and an environment."""
import gymnasium as gym
import numpy as np

from envs.reach_env import MAX_STEP, SUBSTEPS
from safety.safety_layer import SafetyLayer


class SafeEnv(gym.Wrapper):
    """`human(t)` gives the distance to the nearest person at time t (s),
    or None when the camera delivers nothing."""

    def __init__(self, env, human=lambda t: np.inf, config=None):
        super().__init__(env)
        self.human = human
        self.layer = SafetyLayer(config)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        env = self.unwrapped
        self.joints = len(env.cmd)  # 4 for reaching, 6 for pick-and-place
        self.step_size = getattr(env, "step_size", MAX_STEP)
        command = env.data.ctrl.copy()
        command[:self.joints] = env.cmd
        self.layer.reset(command)
        return result

    def step(self, action):
        env = self.unwrapped
        distance = self.human(env.data.time)
        if distance is not None:
            self.layer.update_human(distance)
        target = self.layer.command.copy()
        target[:self.joints] = env.cmd + self.step_size * np.clip(action, -1.0, 1.0)
        command, status = self.layer.filter(
            target, SUBSTEPS * env.model.opt.timestep)
        obs, reward, terminated, truncated, info = self.env.step(
            (command[:self.joints] - env.cmd) / self.step_size)
        info["safety"] = status
        return obs, reward, terminated, truncated, info
