"""Learn pick-and-place by imitation (DAgger), the starting point for RL.

python train/imitate.py

Round 0: the teacher performs the task, sometimes disturbed.
Later rounds: the policy performs it, and the teacher says at every step what
it would have done. The policy is trained on everything collected so far.

Writes imitation_model.zip (a SAC model) and dataset.pt to the run folder.
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "control"), str(ROOT / "train")]

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC

from envs.pick_place_env import EPISODE_STEPS, PickPlaceEnv
from evaluate_pick_place import evaluate
from reactive_expert import ReactiveExpert

LOG_STD = -2.0  # small exploration noise for the RL stage
NET = [256, 256, 256]


def forward(layers, obs):
    """The policy network in numpy, for the worker processes."""
    x = obs
    for w, b in layers[:-1]:
        x = np.maximum(w @ x + b, 0)
    w, b = layers[-1]
    return np.tanh(w @ x + b)


def actor_layers(actor):
    modules = [m for m in actor.latent_pi if isinstance(m, torch.nn.Linear)]
    return [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy())
            for m in (*modules, actor.mu)]


def collect(job):
    """Play one episode. Returns (obs, action done, teacher action, reward,
    next obs) for every step, and whether it ended in success."""
    seed, layers = job
    env = PickPlaceEnv()
    teacher = ReactiveExpert(env)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    rows, noise = [], np.zeros(6)
    disturbed = rng.random() < 0.5
    for step in range(EPISODE_STEPS):
        best = teacher.act()
        action = best if layers is None else forward(layers, obs)
        if disturbed and step % 10 == 0:
            noise[:5] = rng.normal(0, 0.4, 5) * (rng.random() < 0.3)
        action = np.clip(action + noise, -1, 1).astype(np.float32)
        after, reward, _, _, info = env.step(action)
        rows.append((obs, action, best, np.float32(reward), after))
        obs = after
    return [np.stack(c) for c in zip(*rows)], info["is_success"]


def fit(network, parameters, data, updates, lr=1e-3, batch_size=1024):
    """Make network(obs) match the teacher's actions."""
    optimizer = torch.optim.Adam(parameters, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)
    obs, best = data[0], data[2]
    for _ in range(updates):
        i = torch.randint(len(obs), (batch_size,))
        loss = network(obs[i], best[i])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return loss.item()


def sac_loss(actor):
    def loss(obs, best):
        mean, log_std, _ = actor.get_action_dist_params(obs)
        return (F.smooth_l1_loss(torch.tanh(mean), best, beta=0.1)
                + 0.01 * F.mse_loss(log_std, torch.full_like(log_std, LOG_STD)))
    return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=100, help="per round")
    parser.add_argument("--updates", type=int, default=4000, help="per round")
    parser.add_argument("--final-updates", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(6)
    out = ROOT / "runs" / f"imitation_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    env = PickPlaceEnv()
    model = SAC("MlpPolicy", env, policy_kwargs={"net_arch": NET}, buffer_size=1,
                seed=args.seed, device="cpu")
    actor = model.actor
    start, chunks = time.time(), []

    def test(label, episodes=50):
        rows = evaluate(
            env, lambda obs: model.predict(obs, deterministic=True)[0],
            episodes, first_seed=50_000)
        print(f"{label}: success {100 * rows[:, 0].mean():.0f} %, table hits "
              f"{100 * rows[:, 2].mean():.0f} % "
              f"[{(time.time() - start) / 60:.1f} min]", flush=True)

    with mp.Pool(args.workers) as pool:
        for r in range(args.rounds):
            layers = actor_layers(actor) if r else None
            first = 1_000_000 * (args.seed + 1) + r * args.episodes
            results = pool.map(collect, [(first + i, layers)
                                         for i in range(args.episodes)])
            chunks += [rows for rows, _ in results]
            data = [torch.as_tensor(np.concatenate(c)) for c in zip(*chunks)]
            loss = fit(sac_loss(actor), actor.parameters(), data, args.updates)
            driver = "policy" if r else "teacher"
            wins = np.mean([ok for _, ok in results])
            print(f"round {r}: {driver} drove, success {100 * wins:.0f} %, "
                  f"{len(data[0])} examples, loss {loss:.4f}", flush=True)
            if r % 2:
                test("  test", 30)
            model.save(out / "imitation_model")
    fit(sac_loss(actor), actor.parameters(), data, args.final_updates, lr=5e-4)
    model.save(out / "imitation_model")
    torch.save(data, out / "dataset.pt")
    test("final", 100)


if __name__ == "__main__":  # required on Windows for worker processes
    main()
