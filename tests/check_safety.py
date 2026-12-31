"""Check the safety layer: python tests/check_safety.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from envs.reach_env import ReachEnv
from safety.safe_env import SafeEnv
from safety.safety_layer import (ESTOP, HUMAN_STOP, LIMITED, NO_SENSOR, OK,
                                 SLOWED, SafetyLayer)

DT = 0.05
HOME = SafetyLayer().command
AWAY = HOME + [0.5, 0, 0, 0, 0, 0]


def ready(distance=np.inf):
    layer = SafetyLayer()
    layer.update_human(distance)
    return layer


def moved(layer):
    return not np.array_equal(layer.command, HOME)


def check_sensor():
    layer = SafetyLayer()
    assert layer.filter(AWAY, DT)[1] == NO_SENSOR and not moved(layer)
    layer.update_human(np.inf)
    statuses = [layer.filter(AWAY, DT)[1] for _ in range(8)]
    assert statuses[0] == LIMITED and statuses[-1] == NO_SENSOR
    for bad in (np.nan, -1.0, None):
        layer = ready(bad)
        assert layer.filter(AWAY, DT)[1] == HUMAN_STOP and not moved(layer)


def check_human():
    steps = []
    for distance in (1.0, 0.45, 0.31):
        layer = ready(distance)
        command, status = layer.filter(AWAY, DT)
        assert status == (LIMITED if distance == 1.0 else SLOWED)
        steps.append(command[0] - HOME[0])
    assert np.isclose(steps[0], 0.05) and steps[0] > steps[1] > steps[2] > 0
    layer = ready(0.29)
    assert layer.filter(AWAY, DT)[1] == HUMAN_STOP and not moved(layer)
    layer.update_human(0.32)  # not far enough away to resume
    assert layer.filter(AWAY, DT)[1] == HUMAN_STOP
    layer.update_human(0.36)
    assert layer.filter(AWAY, DT)[1] == SLOWED and moved(layer)


def check_estop():
    layer = ready()
    layer.estop()
    layer.reset(HOME)
    layer.update_human(np.inf)
    assert layer.filter(AWAY, DT)[1] == ESTOP and not moved(layer)
    layer.clear_estop()
    assert layer.filter(HOME, DT)[1] == OK
    for bad in (AWAY * np.nan, AWAY[:4], None, "x"):
        layer = ready()
        assert layer.filter(bad, DT)[1] == ESTOP and not moved(layer)
        assert layer.filter(AWAY, DT)[1] == ESTOP  # stays latched


def check_limits():
    """Random targets, far outside the limits, with irregular timing."""
    rng = np.random.default_rng(0)
    layer = ready()
    for _ in range(10_000):
        before, dt = layer.command, rng.choice([0.002, 0.05, 1.0])
        layer.update_human(np.inf)
        command, _ = layer.filter(rng.uniform(-4, 4, 6), dt)
        assert np.all(command >= layer.low) and np.all(command <= layer.high)
        assert np.all(np.abs(command - before)
                      <= layer.speed * min(dt, 0.1) + 1e-9)
        assert layer.slack(command) >= -1e-9


def hostile(env, episodes=100):
    """A bad policy: full speed in random directions. Counts table hits."""
    rng = np.random.default_rng(0)
    hits = 0
    for episode in range(episodes):
        env.reset(seed=episode)
        hit = False
        for step in range(100):
            if step % 20 == 0:
                action = rng.choice([-1.0, 1.0], 4)
            hit |= env.step(action)[4]["collision"]
        hits += hit
    return hits


def check_hostile():
    without, with_layer = hostile(ReachEnv()), hostile(SafeEnv(ReachEnv()))
    print(f"  episodes hitting the table: {without}/100 without the layer, "
          f"{with_layer}/100 with it")
    assert without > 0 and with_layer == 0


def check_stopping():
    """The simulated arm itself, not just the command, must stop."""
    env = SafeEnv(ReachEnv(), human=lambda t: np.inf if t < 0.99 else 0.1)
    env.reset(seed=0)
    for _ in range(20):
        env.step(np.array([1.0, 0, 0, 0]))
    speeds = []
    for _ in range(20):
        info = env.step(np.array([1.0, 0, 0, 0]))[4]
        assert info["safety"] == HUMAN_STOP
        speeds.append(np.abs(env.unwrapped.data.qvel[:4]).max())
    settled = next(i for i in range(20) if max(speeds[i:]) < 0.02)
    print(f"  arm at rest within {50 * (settled + 1)} ms of a human stop")
    assert settled < 10


def check_speed():
    layer, times = ready(), []
    for i in range(2000):
        layer.update_human(np.inf)
        tick = time.perf_counter()
        layer.filter(AWAY if i % 40 < 20 else HOME, DT)
        times.append(1000 * (time.perf_counter() - tick))
    print(f"  added latency: {np.mean(times):.3f} ms mean, "
          f"{np.percentile(times, 99):.3f} ms p99")
    assert np.percentile(times, 99) < 5


failed = False
for check in (check_sensor, check_human, check_estop, check_limits,
              check_hostile, check_stopping, check_speed):
    try:
        check()
        print("PASS", check.__name__)
    except (AssertionError, StopIteration) as error:
        failed = True
        print("FAIL", check.__name__, "line", error.__traceback__.tb_next.tb_lineno)
sys.exit(failed)
