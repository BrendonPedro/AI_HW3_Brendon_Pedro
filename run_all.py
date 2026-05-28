"""Run CartPole and Acrobot experiment suites sequentially."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from plot_results import main as plot_main
from src.utils import generate_results_summary, write_compute_constraint_note


ROOT_DIR = Path(__file__).resolve().parent


def run_script(script_name: str) -> None:
    """Execute one Python script and fail fast on non-zero return code."""
    cmd = [sys.executable, str(ROOT_DIR / script_name)]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f'{script_name} failed with exit code {result.returncode}')


def main() -> None:
    """Run both task suites then build figures and markdown report artifacts."""
    run_script('run_cartpole.py')
    run_script('run_acrobot.py')
    plot_main()
    generate_results_summary()
    write_compute_constraint_note()
    print('All experiments finished.')


if __name__ == '__main__':
    main()
