"""Run all CartPole experiments and generate summary artifacts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from src.cartpole_train import train_cartpole
from src.utils import generate_results_summary, load_config, write_compute_constraint_note


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / 'configs' / 'cartpole_config.yaml'


def write_temp_config(base: dict, filename: str, updates: dict) -> Path:
    """Create a temporary YAML config for one experiment variant."""
    import yaml

    cfg = deepcopy(base)
    cfg.update(updates)
    tmp_path = ROOT_DIR / 'configs' / filename
    with tmp_path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return tmp_path


def main() -> None:
    """Run baseline and variant CartPole experiments required by report."""
    base = load_config(CONFIG_PATH)

    train_cartpole(CONFIG_PATH, 'cartpole_baseline')

    low_gamma_path = write_temp_config(base, 'cartpole_low_gamma_tmp.yaml', {'gamma': 0.5})
    train_cartpole(low_gamma_path, 'cartpole_low_gamma')

    slow_eps_path = write_temp_config(base, 'cartpole_slow_exploration_tmp.yaml', {'epsilon_decay': 0.999})
    train_cartpole(slow_eps_path, 'cartpole_slow_exploration')

    generate_results_summary()
    write_compute_constraint_note()
    print('CartPole experiments complete.')


if __name__ == '__main__':
    main()
