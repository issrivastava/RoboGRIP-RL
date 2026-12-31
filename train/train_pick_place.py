"""Improve the imitation policy for pick-and-place with SAC or PPO.

python train/imitate.py                        first: the starting policy
python train/train_pick_place.py --algo sac
python train/train_pick_place.py --algo ppo
Add --safe to train with the safety layer switched on, as on the real arm.

Both start from exactly the same policy and first train only their critic,
because an untrained critic would destroy a good policy.
SAC also keeps half of every batch from the imitation data.
Writes best_model.zip, last_model.zip and progress.csv to the run folder.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "control"), str(ROOT / "train")]

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from envs.pick_place_env import EPISODE_STEPS, PickPlaceEnv
from evaluate_pick_place import evaluate
from imitate import LOG_STD, NET
from ppo_policy import TanhPolicy
from safety.safe_env import SafeEnv


def make_env(safe=False):
    env = SafeEnv(PickPlaceEnv()) if safe else PickPlaceEnv()
    return TimeLimit(env, max_episode_steps=EPISODE_STEPS)


class DemoSAC(SAC):
    """SAC with demonstrations in every batch and an imitation loss."""

    demos = None
    warmup = 20_000  # critic-only updates before the policy may change
    imitation = 5.0  # strength of the pull towards the teacher
    updates = 0

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["demos", "_sample_action"]

    def sample_demos(self, n):
        i = torch.randint(len(self.demos[0]), (n,), device=self.device)
        return [column[i] for column in self.demos]

    def train(self, gradient_steps, batch_size=256):
        self.policy.set_training_mode(True)
        half = batch_size // 2
        for _ in range(gradient_steps):
            self.updates += 1
            new = self.replay_buffer.sample(half)
            obs_d, act_d, best_d, rew_d, next_d = self.sample_demos(half)
            obs = torch.cat([new.observations, obs_d])
            act = torch.cat([new.actions, act_d])
            rew = torch.cat([new.rewards, rew_d.view(-1, 1)])
            after = torch.cat([new.next_observations, next_d])
            # episodes only end by the time limit, so always bootstrap

            alpha = self.log_ent_coef.detach().exp()
            with torch.no_grad():
                next_act, next_logp = self.actor.action_log_prob(after)
                q_next = torch.cat(self.critic_target(after, next_act), 1)
                q_next = q_next.min(1, keepdim=True).values
                target = rew + self.gamma * (q_next - alpha * next_logp.view(-1, 1))
            critic_loss = sum(F.mse_loss(q, target) for q in self.critic(obs, act))
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()
            polyak_update(self.critic.parameters(),
                          self.critic_target.parameters(), self.tau)
            if self.updates <= self.warmup:
                continue

            pi, logp = self.actor.action_log_prob(obs)
            logp = logp.view(-1, 1)
            q = torch.cat(self.critic(obs, pi), 1).min(1, keepdim=True).values
            mean, _, _ = self.actor.get_action_dist_params(obs_d)
            actor_loss = ((alpha * logp - q).mean() / q.abs().mean().detach()
                          + self.imitation * F.smooth_l1_loss(
                              torch.tanh(mean), best_d, beta=0.1))
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            ent_loss = -(self.log_ent_coef
                         * (logp.detach() + self.target_entropy)).mean()
            self.ent_coef_optimizer.zero_grad()
            ent_loss.backward()
            self.ent_coef_optimizer.step()
        self._n_updates += gradient_steps


class Progress(BaseCallback):
    """Tests the policy regularly and keeps the best one."""

    def __init__(self, out, every, episodes, safe):
        super().__init__()
        self.out, self.every, self.episodes = out, every, episodes
        self.env = SafeEnv(PickPlaceEnv()) if safe else PickPlaceEnv()
        self.best = -1.0
        self.next_test = every
        self.start = time.time()
        with open(out / "progress.csv", "w", newline="") as file:
            csv.writer(file).writerow(
                ["steps", "success", "table_hits", "error_mm", "seconds"])

    def test(self, model, steps):
        rows = evaluate(
            self.env, lambda obs: model.predict(obs, deterministic=True)[0],
            self.episodes, first_seed=50_000)
        ok = rows[:, 0] == 1
        seconds = rows[ok, 4].mean() if ok.any() else np.nan
        line = [steps, ok.mean(), rows[:, 2].mean(), 1000 * rows[:, 3].mean(), seconds]
        with open(self.out / "progress.csv", "a", newline="") as file:
            csv.writer(file).writerow([round(float(x), 3) for x in line])
        print(f"{steps:>8} steps: success {100 * line[1]:.0f} %, table hits "
              f"{100 * line[2]:.0f} %, time to finish {seconds:.2f} s "
              f"[{(time.time() - self.start) / 60:.1f} min]", flush=True)
        # successes without touching the table; 1 s faster is worth 2 %
        score = np.mean(ok & (rows[:, 2] == 0)) - 0.02 * np.nan_to_num(seconds)
        if score > self.best:
            self.best = score
            model.save(self.out / "best_model")

    def _on_step(self):
        if self.num_timesteps >= self.next_test:
            self.next_test += self.every
            self.test(self.model, self.num_timesteps)
        return True


class PolicyWarmup(BaseCallback):
    """Keeps the PPO policy fixed until its critic has learned something."""

    def __init__(self, steps):
        super().__init__()
        self.steps, self.frozen = steps, False

    def _on_training_start(self):
        self._freeze(True)

    def _freeze(self, frozen):
        self.frozen = frozen
        for parameter in self.model.policy.policy_parameters():
            parameter.requires_grad_(not frozen)

    def _on_step(self):
        if self.frozen and self.num_timesteps >= self.steps:
            self._freeze(False)
        return True


def make_sac(env, start, folder, args):
    model = DemoSAC(
        "MlpPolicy", env, policy_kwargs={"net_arch": NET}, learning_rate=1e-4,
        gamma=0.98, batch_size=512, buffer_size=300_000, learning_starts=2000,
        train_freq=1, gradient_steps=2, ent_coef="auto_0.001",
        target_entropy=-12.0, seed=args.seed, device=args.device)
    model.actor.load_state_dict(start.actor.state_dict())
    for group in model.critic.optimizer.param_groups:
        group["lr"] = 3e-4
    model.demos = [c.to(model.device) for c in torch.load(folder / "dataset.pt")]
    # SB3 acts randomly until learning_starts; use the imitation policy instead
    model._sample_action = lambda learning_starts, noise=None, n_envs=1: (
        SAC._sample_action(model, 0, noise, n_envs))
    return model


def make_ppo(env, start, args):
    model = PPO(
        TanhPolicy, VecNormalize(env, norm_obs=False, gamma=0.99),
        policy_kwargs={"net_arch": {"pi": NET, "vf": NET},
                       "activation_fn": torch.nn.ReLU},
        learning_rate=1e-4, gamma=0.99, n_steps=440, batch_size=880, n_epochs=5,
        clip_range=0.1, target_kl=0.02, seed=args.seed, device=args.device)
    model.policy.copy_sac_actor(start.actor, LOG_STD)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sac", "ppo"], required=True)
    parser.add_argument("--safe", action="store_true")
    parser.add_argument("--start", default="runs/imitation_seed0",
                        help="folder written by imitate.py")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--tests", type=int, default=15)
    parser.add_argument("--test-episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    folder = ROOT / args.start
    start = SAC.load(folder / "imitation_model", device="cpu")
    steps = args.steps or (150_000 if args.algo == "sac" else 2_000_000)
    out = ROOT / "runs" / (args.name or 
                           f"pick_place_{args.algo}{'_safe' * args.safe}"
                           f"_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(make_env, n_envs=4 if args.algo == "sac" else 8,
                       seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs={"safe": args.safe})
    progress = Progress(out, steps // args.tests, args.test_episodes, args.safe)
    if args.algo == "sac":
        model, callback = make_sac(env, start, folder, args), progress
    else:
        model = make_ppo(env, start, args)
        callback = CallbackList([PolicyWarmup(steps // 10), progress])
    progress.test(model, 0)
    try:
        model.learn(steps, callback=callback)
    except KeyboardInterrupt:
        print("Stopped early")
    model.save(out / "last_model")
    env.close()
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":  # required on Windows for parallel environments
    main()
