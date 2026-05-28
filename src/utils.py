"""Utility helpers for config loading, logging, plotting, and summary generation."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path) -> dict:
    """Load YAML configuration file into a Python dictionary."""
    with Path(config_path).open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_output_dirs() -> None:
    """Create all output and report directories if they do not exist."""
    for path in [ROOT_DIR / 'outputs' / 'logs', ROOT_DIR / 'outputs' / 'figures', ROOT_DIR / 'report']:
        path.mkdir(parents=True, exist_ok=True)


def moving_average(values: List[float], window: int) -> np.ndarray:
    """Compute moving average curve used for smoothing reward plots."""
    if not values:
        return np.array([])
    arr = np.array(values, dtype=np.float32)
    out = np.zeros_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = np.mean(arr[start : i + 1])
    return out


def save_json_log(log_data: dict, filename: str) -> Path:
    """Persist training metrics and config to outputs/logs as JSON."""
    ensure_output_dirs()
    path = ROOT_DIR / 'outputs' / 'logs' / filename
    with path.open('w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2)
    return path


def load_json_log(path: Path) -> dict:
    """Load one JSON log file from disk."""
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def save_learning_curve(episode_rewards: List[float], title: str, output_path: Path, smooth_window: int = 20) -> None:
    """Save reward curve plot with optional moving-average smoothing."""
    rewards = np.array(episode_rewards, dtype=np.float32)
    smooth = moving_average(episode_rewards, smooth_window)

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label='Episode Reward', alpha=0.4)
    plt.plot(smooth, label=f'Moving Average ({smooth_window})', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_epsilon_curve(epsilon_history: List[float], title: str, output_path: Path) -> None:
    """Save epsilon history figure for exploration analysis."""
    plt.figure(figsize=(10, 5))
    plt.plot(epsilon_history)
    plt.xlabel('Episode')
    plt.ylabel('Epsilon')
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_comparison_curve(log_paths: List[Path], labels: List[str], title: str, output_path: Path, smooth_window: int = 20) -> None:
    """Save comparison plot across multiple runs using smoothed rewards."""
    plt.figure(figsize=(10, 5))
    for path, label in zip(log_paths, labels):
        log_data = load_json_log(path)
        smooth = moving_average(log_data['episode_rewards'], smooth_window)
        plt.plot(smooth, label=label)

    plt.xlabel('Episode')
    plt.ylabel('Smoothed Reward')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def build_log_payload(config: dict, rewards: List[float], lengths: List[int], eps_history: List[float], start_time: float) -> dict:
    """Build standardized training log payload expected by the assignment."""
    best_reward = float(np.max(rewards)) if rewards else float('-inf')
    best_episode = int(np.argmax(rewards) + 1) if rewards else -1
    return {
        'config': config,
        'episode_rewards': rewards,
        'episode_lengths': lengths,
        'epsilon_history': eps_history,
        'best_reward': best_reward,
        'best_episode': best_episode,
        'total_episodes': len(rewards),
        'training_time_seconds': round(time.time() - start_time, 3),
    }


def generate_results_summary() -> Path:
    """Generate report/RESULTS_SUMMARY.md from all available JSON logs."""
    ensure_output_dirs()
    logs_dir = ROOT_DIR / 'outputs' / 'logs'
    report_path = ROOT_DIR / 'report' / 'RESULTS_SUMMARY.md'

    log_files = sorted(logs_dir.glob('*.json'))
    rows = []
    for file_path in log_files:
        data = load_json_log(file_path)
        final_eps = data['epsilon_history'][-1] if data['epsilon_history'] else None
        rows.append(
            {
                'name': file_path.stem,
                'best_reward': data['best_reward'],
                'best_episode': data['best_episode'],
                'final_epsilon': final_eps,
                'time_s': data['training_time_seconds'],
                'episodes': data['total_episodes'],
                'env': data['config'].get('env_id', 'unknown'),
            }
        )

    lines = [
        '# RESULTS SUMMARY',
        '',
        'This file is auto-generated from JSON logs in `outputs/logs/`.',
        '',
    ]

    if not rows:
        lines.extend(['No training logs found yet.', ''])
    else:
        lines.extend(
            [
                '| Run | Environment | Episodes | Best Reward | Best Episode | Final Epsilon | Time (s) |',
                '|---|---|---:|---:|---:|---:|---:|',
            ]
        )
        for row in rows:
            final_eps = f"{row['final_epsilon']:.4f}" if row['final_epsilon'] is not None else 'N/A'
            lines.append(
                f"| {row['name']} | {row['env']} | {row['episodes']} | {row['best_reward']:.3f} | "
                f"{row['best_episode']} | {final_eps} | {row['time_s']:.2f} |"
            )
        lines.append('')

        grouped: Dict[str, dict] = {}
        for row in rows:
            key = 'acrobot' if 'acrobot' in row['name'].lower() else 'cartpole' if 'cartpole' in row['name'].lower() else 'other'
            if key not in grouped or row['best_reward'] > grouped[key]['best_reward']:
                grouped[key] = row

        lines.append('## Best Runs by Task')
        lines.append('')
        for key in ['cartpole', 'acrobot', 'other']:
            if key in grouped:
                row = grouped[key]
                final_eps = f"{row['final_epsilon']:.4f}" if row['final_epsilon'] is not None else 'N/A'
                lines.append(
                    f"- **{key.capitalize()}**: `{row['name']}` (best reward {row['best_reward']:.3f} at episode {row['best_episode']}, "
                    f"final epsilon {final_eps}, time {row['time_s']:.2f}s)"
                )
        lines.append('')

    with report_path.open('w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return report_path


def write_compute_constraint_note() -> Path:
    """Write CPU-constraint explanation for direct report use."""
    note_path = ROOT_DIR / 'report' / 'COMPUTE_CONSTRAINT_NOTE.md'
    note = (
        '# Compute Constraint Note\n\n'
        'All experiments were run on CPU-only hardware, so the training schedule was chosen to fit within a few hours '
        'while still producing interpretable learning curves. For this reason, CartPole used 1000 episodes and Acrobot '
        'used 1000 episodes, which are smaller than long-run deep RL settings commonly used for larger deep RL benchmarks. '
        'Despite the reduced budget, the expected trends remain observable: CartPole should show clear improvement and '
        'stabilization under suitable hyperparameters, while Acrobot typically improves more slowly and remains far from '
        'expert-level play at this scale. These constraints are practical for coursework reproducibility and fair CPU-only comparison.\n'
    )
    with note_path.open('w', encoding='utf-8') as f:
        f.write(note)
    return note_path
