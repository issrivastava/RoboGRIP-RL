"""Train the reaching policy.

python train/train.py --algo sac
python train/train.py --algo ppo
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from envs.reach_env import ReachEnv


def make_env():
    return TimeLimit(ReachEnv(), max_episode_steps=100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # small networks: CPU is fine
    args = parser.parse_args()

    torch.set_num_threads(4)
    name = f"reach_{args.algo}_seed{args.seed}"
    out = ROOT / "runs" / name
    n_envs = 8 if args.algo == "ppo" else 1
    steps = args.steps or (1_000_000 if args.algo == "ppo" else 100_000)

    env = make_vec_env(make_env, n_envs=n_envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if n_envs > 1 else DummyVecEnv,
                       monitor_kwargs={"info_keywords": ("is_success",)})
    eval_env = make_vec_env(make_env, n_envs=1, seed=args.seed + 500,
                            monitor_kwargs={"info_keywords": ("is_success",)})

    common = dict(policy="MlpPolicy", env=env, gamma=0.95, seed=args.seed,
                  device=args.device, verbose=1,
                  tensorboard_log=str(ROOT / "runs" / "tb"))
    if args.algo == "sac":
        model = SAC(learning_rate=1e-3, **common)
    else:
        model = PPO(learning_rate=3e-4, n_steps=256, batch_size=256, **common)

    # every 5000 steps: test on 20 episodes and keep the best model
    evaluator = EvalCallback(eval_env, best_model_save_path=str(out),
                             log_path=str(out), n_eval_episodes=20,
                             eval_freq=max(1, 5000 // n_envs))
    try:
        model.learn(total_timesteps=steps, callback=evaluator, tb_log_name=name)
    except KeyboardInterrupt:
        print("Stopped early")
    model.save(out / "last_model")
    print(f"Saved to {out}")


if __name__ == "__main__":  # required on Windows for parallel environments
    main()