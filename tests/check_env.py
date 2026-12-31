import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.env_checker import check_env

from envs.reach_env import ReachEnv

check_env(ReachEnv())
print("Environment check passed")

render = "--view" in sys.argv
env = TimeLimit(ReachEnv("human" if render else None), max_episode_steps=100)
for episode in range(3):
    env.reset(seed=episode)
    total, done = 0.0, False
    while not done:
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total += reward
        done = terminated or truncated
        if render:
            time.sleep(0.05)
    print(f"Random episode {episode + 1}: reward {total:.1f}, "
          f"final distance {100 * info['distance']:.1f} cm")
env.close()