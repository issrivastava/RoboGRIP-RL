"""Pick-and-place must survive a long safety stop while carrying the cube."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "control")]

import numpy as np

from pick_place import PickPlace, random_task

rng = np.random.default_rng(0)
for trial in range(5):
    arm = PickPlace(safe=True)
    began = []

    def human(t):
        if arm.stage == "carry to goal":
            began.append(t)
            if 0.4 < t - began[0] < 20.4:
                return 0.1
        return np.inf

    arm.human = human
    ok, error = arm.run(*random_task(rng))
    assert arm.stopped_time > 19, "the arm did not stop"
    assert ok, f"cube lost, {1000 * error:.0f} mm from the goal"
print("PASS cube is held through a 20 s stop and then placed, 5/5")
