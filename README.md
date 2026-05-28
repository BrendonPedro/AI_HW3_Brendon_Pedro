# Reinforcement Learning Assignment (Gymnasium + PyTorch)

CPU-friendly implementation for:
- Task 1: Acrobot (`Acrobot-v1`) using DQN
- Task 2: CartPole (`CartPole-v1`) using DQN

## Install Dependencies

```bash
pip install gymnasium
pip install torch numpy matplotlib pyyaml tqdm
```

## Verify Acrobot Environment Before Training

```python
import gymnasium as gym
env = gym.make("Acrobot-v1")
obs, info = env.reset()
print(obs.shape)        # (6,)
print(env.action_space)
env.close()
```

## Run Experiments

Run only CartPole experiments:
```bash
python run_cartpole.py
```

Run only Acrobot experiments:
```bash
python run_acrobot.py
```

Run both task suites and build plots:
```bash
python run_all.py
```

Generate/rebuild figures from existing logs only:
```bash
python plot_results.py
```

## Outputs

- JSON logs: `outputs/logs/*.json`
- PNG figures: `outputs/figures/*.png`
- Auto-generated report summary: `report/RESULTS_SUMMARY.md`
- CPU note for report: `report/COMPUTE_CONSTRAINT_NOTE.md`

Each JSON log includes:
- config used
- episode rewards/lengths
- epsilon history
- best reward + best episode
- total episodes
- training time in seconds

## Environment Note

Acrobot is included in base Gymnasium and requires no extra environment-specific packages.
