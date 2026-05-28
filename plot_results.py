"""Generate all assignment figures from saved JSON logs."""

from __future__ import annotations

from pathlib import Path

from src.utils import ensure_output_dirs, save_comparison_curve, save_epsilon_curve, save_learning_curve


ROOT_DIR = Path(__file__).resolve().parent
LOGS_DIR = ROOT_DIR / 'outputs' / 'logs'
FIG_DIR = ROOT_DIR / 'outputs' / 'figures'


def existing_logs(*names: str) -> list[Path]:
    """Return only log files that currently exist on disk."""
    return [LOGS_DIR / f'{name}.json' for name in names if (LOGS_DIR / f'{name}.json').exists()]


def main() -> None:
    """Generate per-task and comparison figures required by the assignment."""
    ensure_output_dirs()

    cartpole_baseline = LOGS_DIR / 'cartpole_baseline.json'
    if cartpole_baseline.exists():
        from src.utils import load_json_log

        data = load_json_log(cartpole_baseline)
        save_learning_curve(
            data['episode_rewards'],
            'CartPole Learning Curve',
            FIG_DIR / 'cartpole_learning_curve.png',
            smooth_window=20,
        )
        save_epsilon_curve(data['epsilon_history'], 'CartPole Epsilon Decay', FIG_DIR / 'cartpole_epsilon_curve.png')

    cartpole_logs = existing_logs('cartpole_baseline', 'cartpole_low_gamma', 'cartpole_slow_exploration')
    if len(cartpole_logs) >= 2:
        labels = [path.stem.replace('cartpole_', '').replace('_', ' ').title() for path in cartpole_logs]
        save_comparison_curve(
            cartpole_logs,
            labels,
            'CartPole Experiment Comparison',
            FIG_DIR / 'cartpole_comparison.png',
            smooth_window=20,
        )

    acrobot_baseline = LOGS_DIR / 'acrobot_baseline.json'
    if acrobot_baseline.exists():
        from src.utils import load_json_log

        data = load_json_log(acrobot_baseline)
        save_learning_curve(
            data['episode_rewards'],
            'Acrobot Learning Curve',
            FIG_DIR / 'acrobot_learning_curve.png',
            smooth_window=20,
        )

    acrobot_logs = existing_logs('acrobot_baseline', 'acrobot_small_network')
    if len(acrobot_logs) >= 2:
        labels = [path.stem.replace('acrobot_', '').replace('_', ' ').title() for path in acrobot_logs]
        save_comparison_curve(
            acrobot_logs,
            labels,
            'Acrobot Comparison',
            FIG_DIR / 'acrobot_comparison.png',
            smooth_window=20,
        )

    print('Figures generated under outputs/figures/')


if __name__ == '__main__':
    main()
