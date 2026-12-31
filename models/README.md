# Trained policies

## pick_place_ppo_safe.zip

Pick-and-place, trained by imitation and then PPO with the safety layer on
(`train/imitate.py`, then `train/train_pick_place.py --algo ppo --safe`, seed 0,
best version at about 667,000 steps).

Same 200 randomized episodes, safety layer on, simulation only:

| Controller  | Success | Table hits | Time  | Placing error |
|-------------|---------|------------|-------|---------------|
| IK          | 100 %   | 0 %        | 5.2 s | 3.3 mm        |
| This policy | 100 %   | 0 %        | 3.9 s | 6.9 mm        |

One training run only. The arm dimensions in `sim/arm.xml` are placeholders, so
retrain after measuring the real arm.

    python train/evaluate_pick_place.py --model models/pick_place_ppo_safe.zip --safe --view --episodes 5
