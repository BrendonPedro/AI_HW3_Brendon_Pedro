# RESULTS SUMMARY

This file is auto-generated from JSON logs in `outputs/logs/`.

| Run | Environment | Episodes | Best Reward | Best Episode | Final Epsilon | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| acrobot_baseline | Acrobot-v1 | 1000 | -110.000 | 483 | 0.0500 | 526.34 |
| acrobot_small_network | Acrobot-v1 | 1000 | -77.000 | 969 | 0.0500 | 332.33 |
| cartpole_baseline | CartPole-v1 | 1000 | 500.000 | 726 | 0.0100 | 192.64 |
| cartpole_low_gamma | CartPole-v1 | 1000 | 435.000 | 280 | 0.0100 | 128.40 |
| cartpole_slow_exploration | CartPole-v1 | 1000 | 237.000 | 632 | 0.3677 | 58.34 |

## Best Runs by Task

- **Cartpole**: `cartpole_baseline` (best reward 500.000 at episode 726, final epsilon 0.0100, time 192.64s)
- **Acrobot**: `acrobot_small_network` (best reward -77.000 at episode 969, final epsilon 0.0500, time 332.33s)
