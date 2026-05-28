"""Run all Acrobot experiments and generate summary artifacts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from src.acrobot_train import train_acrobot
from src.utils import generate_results_summary, load_config, write_compute_constraint_note


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / 'configs' / 'acrobot_config.yaml'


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
    """Run baseline and small-network Acrobot experiments required by report."""
    base = load_config(CONFIG_PATH)

    train_acrobot(CONFIG_PATH, 'acrobot_baseline')

    small_net_path = write_temp_config(base, 'acrobot_small_network_tmp.yaml', {'hidden_layers': [64, 32]})
    train_acrobot(small_net_path, 'acrobot_small_network')

    generate_results_summary()
    write_compute_constraint_note()
    print('Acrobot experiments complete.')


if __name__ == '__main__':
    main()
