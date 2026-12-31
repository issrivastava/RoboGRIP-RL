"""Compare pick-and-place controllers on the same random episodes.

python train/evaluate_pick_place.py --ik
python train/evaluate_pick_place.py --teacher   (IK without memory)
python train/evaluate_pick_place.py --model runs/pick_place_seed0/best_model.zip
Options: --nominal (no randomization), --safe (safety layer), --view (watch)
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "control")]

import numpy as np

from envs.pick_place_env import DT, EPISODE_STEPS, PickPlaceEnv
from ik_expert import IKExpert
from reactive_expert import ReactiveExpert
from safety.safe_env import SafeEnv


def evaluate(env, act, episodes, first_seed=10_000, start=None, view=False):
    """act(obs) -> action. Returns one row per episode."""
    rows = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=first_seed + episode)
        if start:
            start()
        collided, grasped, done_at = False, False, np.nan
        for step in range(EPISODE_STEPS):
            obs, _, _, _, info = env.step(act(obs))
            collided |= info["collision"]
            grasped |= info["grasped"]
            if info["is_success"] and np.isnan(done_at):
                done_at = (step + 1) * DT
            if view:
                time.sleep(DT)
        rows.append((info["is_success"], grasped, collided,
                     info["distance"], done_at))
    return np.array(rows, dtype=float)


def report(rows):
    ok = rows[:, 0] == 1
    n = len(rows)
    print(f"Success rate:      {100 * ok.mean():.1f} % of {n} "
          f"(+/- {196 * np.sqrt(ok.mean() * (1 - ok.mean()) / n):.1f})")
    print(f"Grasped the cube:  {100 * rows[:, 1].mean():.1f} %")
    print(f"Table hits:        {100 * rows[:, 2].mean():.1f} %")
    if ok.any():
        print(f"Placing error:     {1000 * rows[ok, 3].mean():.1f} mm")
        print(f"Completion time:   {np.nanmean(rows[ok, 4]):.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ik", action="store_true")
    group.add_argument("--teacher", action="store_true")
    group.add_argument("--model")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--safe", action="store_true")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()

    env = PickPlaceEnv(randomize=not args.nominal,
                       render_mode="human" if args.view else None)
    if args.safe:
        env = SafeEnv(env)
    if args.ik or args.teacher:
        expert = IKExpert(env) if args.ik else ReactiveExpert(env)
        rows = evaluate(env, lambda obs: expert.act(), args.episodes, args.seed,
                        expert.reset, args.view)
    else:
        import torch
        from stable_baselines3 import PPO, SAC
        torch.set_num_threads(1)
        loader = PPO if "ppo" in args.model.lower() else SAC
        policy = loader.load(args.model, device="cpu")
        rows = evaluate(env, lambda obs: policy.predict(obs, deterministic=True)[0],
                        args.episodes, args.seed, None, args.view)
    env.close()
    report(rows)
