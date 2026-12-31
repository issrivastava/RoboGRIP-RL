"""Train pick-and-place: imitate the IK controller, then improve with SAC.

python train/train_pick_place.py

1. The IK controller performs the task many times, sometimes disturbed.
2. The policy learns to copy it (behaviour cloning)       -> bc_model.zip
3. SAC improves the policy by trial and error. Half of every training batch
   comes from the demonstrations, and copying them slowly loses importance.
                                             -> best_model.zip, last_model.zip
Progress is written to progress.csv in the run folder.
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
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs.pick_place_env import EPISODE_STEPS, PickPlaceEnv
from evaluate_pick_place import evaluate
from ik_expert import IKExpert

LOG_STD = -2.0  # exploration noise right after imitation


def make_env():
    return TimeLimit(PickPlaceEnv(), max_episode_steps=EPISODE_STEPS)


def collect_demos(episodes, seed):
    """Tuples (obs, action done, expert action, reward, next obs)."""
    env, rows = PickPlaceEnv(), []
    expert = IKExpert(env)
    rng = np.random.default_rng(seed)
    wins = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=1_000_000 * (seed + 1) + episode)
        expert.reset()
        noise = np.zeros(6)
        for step in range(EPISODE_STEPS):
            best = expert.act()
            if episode % 2 and step % 10 == 0:
                # push the arm off course so that recovering is shown too
                noise[:5] = rng.normal(0, 0.5, 5) * (rng.random() < 0.4)
            done = np.clip(best + noise, -1, 1).astype(np.float32)
            after, reward, _, _, info = env.step(done)
            rows.append((obs, done, best, np.float32(reward), after))
            obs = after
        wins += info["is_success"]
    print(f"Demonstrations: {episodes}, successful: {wins}", flush=True)
    return [torch.as_tensor(np.stack(c)) for c in zip(*rows)]


class DemoSAC(SAC):
    """SAC with demonstrations in every batch and an imitation loss."""

    demos = None
    warmup = 5000         # critic-only updates before the policy may change
    imitation = (2.0, 0.1)  # weight at the start and at the end
    updates = 0

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["demos", "_sample_action"]

    def sample_demos(self, n):
        i = torch.randint(len(self.demos[0]), (n,), device=self.device)
        return [column[i] for column in self.demos]

    def clone(self, updates, batch_size=512):
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)
        for _ in range(updates):
            obs, _, best, _, _ = self.sample_demos(batch_size)
            mean, log_std, _ = self.actor.get_action_dist_params(obs)
            loss = (F.mse_loss(torch.tanh(mean), best)
                    + 0.01 * F.mse_loss(log_std, torch.full_like(log_std, LOG_STD)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"Imitation loss: {loss.item():.4f}", flush=True)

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
            start, end = self.imitation
            weight = end + (start - end) * self._current_progress_remaining
            actor_loss = ((alpha * logp - q).mean() / q.abs().mean().detach()
                          + weight * F.mse_loss(torch.tanh(mean), best_d))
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

    def __init__(self, out, every, episodes):
        super().__init__()
        self.out, self.every, self.episodes = out, every, episodes
        self.env = PickPlaceEnv()
        self.best = (-1.0, 0.0)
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
        # most successes without touching the table, then the fastest
        clean = np.mean(ok & (rows[:, 2] == 0))
        score = (clean, -seconds if ok.any() else -np.inf)
        if score > self.best:
            self.best = score
            model.save(self.out / "best_model")

    def _on_step(self):
        if self.num_timesteps >= self.next_test:
            self.next_test += self.every
            self.test(self.model, self.num_timesteps)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--demos", type=int, default=200)
    parser.add_argument("--clone-updates", type=int, default=15_000)
    parser.add_argument("--test-every", type=int, default=10_000)
    parser.add_argument("--test-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    out = ROOT / "runs" / (args.name or f"pick_place_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(make_env, n_envs=4, seed=args.seed, vec_env_cls=SubprocVecEnv)
    model = DemoSAC(
        "MlpPolicy", env, learning_rate=3e-4, gamma=0.97, batch_size=256,
        buffer_size=300_000, learning_starts=2000, train_freq=1, gradient_steps=2,
        ent_coef="auto_0.01", target_entropy=-12.0, seed=args.seed,
        device=args.device)
    tick = time.time()
    model.demos = [c.to(model.device) for c in collect_demos(args.demos, args.seed)]
    print(f"  took {time.time() - tick:.0f} s", flush=True)
    tick = time.time()
    model.clone(args.clone_updates)
    print(f"  took {time.time() - tick:.0f} s", flush=True)
    model.save(out / "bc_model")

    progress = Progress(out, args.test_every, args.test_episodes)
    progress.test(model, 0)
    # SB3 acts randomly until learning_starts; use the cloned policy instead
    model._sample_action = lambda learning_starts, noise=None, n_envs=1: (
        SAC._sample_action(model, 0, noise, n_envs))
    try:
        model.learn(args.steps, callback=progress)
    except KeyboardInterrupt:
        print("Stopped early")
    del model._sample_action
    model.save(out / "last_model")
    env.close()
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":  # required on Windows for parallel environments
    main()
