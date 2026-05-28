"""Acrobot training entry using DQN and assignment-required logging."""

from __future__ import annotations

import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm import trange

from src.dqn_agent import DQNAgent
from src.utils import build_log_payload, load_config, save_json_log, set_seed


def train_acrobot(config_path: str | Path, run_name: str) -> Path:
    """Train DQN on Acrobot and save one JSON log file."""
    config = load_config(config_path)
    set_seed(int(config['seed']))
    device = torch.device('cpu')

    try:
        env = gym.make(config['env_id'], render_mode=None)
    except Exception as exc:
        raise RuntimeError(
            'Failed to create Acrobot environment. Ensure gymnasium is installed: '
            'python -m pip install gymnasium'
        ) from exc

    obs, _info = env.reset(seed=int(config['seed']))

    state_dim = int(np.array(obs).shape[0])
    action_dim = int(env.action_space.n)
    agent = DQNAgent(state_dim, action_dim, config, device)

    rewards = []
    lengths = []
    epsilon_history = []
    start_time = time.time()

    for ep in trange(int(config['episodes']), desc=f'Acrobot[{run_name}]'):
        state, _info = env.reset(seed=int(config['seed']) + ep)
        state = np.asarray(state, dtype=np.float32)
        done = False
        ep_reward = 0.0
        ep_len = 0

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _info = env.step(action)
            done = bool(terminated or truncated)
            next_state_arr = np.asarray(next_state, dtype=np.float32)

            agent.store_transition(state, int(action), float(reward), next_state_arr, done)
            agent.train_step()

            state = next_state_arr
            ep_reward += float(reward)
            ep_len += 1

        if (ep + 1) % int(config['target_update_every_episodes']) == 0:
            agent.update_target_network()

        agent.decay_epsilon()
        rewards.append(ep_reward)
        lengths.append(ep_len)
        epsilon_history.append(float(agent.epsilon))

        if (ep + 1) % 50 == 0:
            recent = float(np.mean(rewards[-50:]))
            print(
                f"[Acrobot][{run_name}] Episode {ep + 1}/{config['episodes']} | "
                f"Reward={ep_reward:.2f} | Epsilon={agent.epsilon:.4f} | Avg50={recent:.2f}"
            )

    env.close()

    payload = build_log_payload(config, rewards, lengths, epsilon_history, start_time)
    return save_json_log(payload, f'{run_name}.json')
