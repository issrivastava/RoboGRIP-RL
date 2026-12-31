"""Compare a trained policy with the IK baseline on the same targets.

python train/evaluate.py --ik
python train/evaluate.py --model runs/reach_sac_seed0/best_model.zip
Add --view to watch, --safe to put the safety layer in between.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "control"))

import numpy as np
from stable_baselines3 import PPO, SAC

from envs.reach_env import MAX_STEP, ReachEnv
from ik import solve_ik
from safety.safe_env import SafeEnv

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--ik", action="store_true")
group.add_argument("--model")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--view", action="store_true")
parser.add_argument("--safe", action="store_true")
args = parser.parse_args()

if args.model:
    loader = PPO if "ppo" in args.model.lower() else SAC
    policy = loader.load(args.model, device="cpu")

env = ReachEnv("human" if args.view else None)
if args.safe:
    env = SafeEnv(env)
arm = env.unwrapped
successes, collisions, errors, times, latencies = 0, 0, [], [], []

for episode in range(args.episodes):
    obs, _ = env.reset(seed=10_000 + episode)
    if args.ik:
        q = solve_ik(arm.model, arm.goal)
        if q is None:
            raise RuntimeError(f"IK cannot reach {arm.goal}")
    collided, reached_at = False, None
    for step in range(100):
        tick = time.perf_counter()
        if args.ik:
            action = np.clip((q - arm.cmd) / MAX_STEP, -1, 1)
        else:
            action, _ = policy.predict(obs, deterministic=True)
        latencies.append(time.perf_counter() - tick)
        obs, _, _, _, info = env.step(action)
        collided |= info["collision"]
        if info["is_success"] and reached_at is None:
            reached_at = (step + 1) * 0.05
        if args.view:
            time.sleep(0.05)
    successes += info["is_success"]
    collisions += collided
    errors.append(info["distance"])
    if reached_at is not None:
        times.append(reached_at)
env.close()

print(f"Success rate:      {100 * successes / args.episodes:.1f} %")
print(f"Collision rate:    {100 * collisions / args.episodes:.1f} %")
print(f"Final error:       {1000 * np.mean(errors):.1f} mm")
if times:
    print(f"Time to target:    {np.mean(times):.2f} s")
print(f"Control latency:   {1000 * np.mean(latencies):.3f} ms")