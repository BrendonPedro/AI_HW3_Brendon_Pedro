"""DQN agent implementation shared across tasks."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """A simple multilayer perceptron that estimates Q-values for each action."""

    def __init__(self, state_dim: int, action_dim: int, hidden_layers: List[int]) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        input_dim = state_dim
        for hidden_dim in hidden_layers:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, action_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass to get Q-values for all actions."""
        return self.model(x)


@dataclass
class Transition:
    """One replay entry containing experience from a single environment step."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size FIFO buffer for random minibatch sampling."""

    def __init__(self, capacity: int) -> None:
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        """Store one transition in the replay memory."""
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a random minibatch for one DQN update."""
        batch = random.sample(self.buffer, batch_size)
        states = np.stack([item.state for item in batch])
        actions = np.array([item.action for item in batch], dtype=np.int64)
        rewards = np.array([item.reward for item in batch], dtype=np.float32)
        next_states = np.stack([item.next_state for item in batch])
        dones = np.array([item.done for item in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Return current number of transitions available for sampling."""
        return len(self.buffer)


class DQNAgent:
    """DQN agent with target network, replay buffer, and epsilon-greedy policy."""

    def __init__(self, state_dim: int, action_dim: int, config: dict, device: torch.device) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = float(config['gamma'])
        self.batch_size = int(config['batch_size'])
        self.device = device

        self.epsilon = float(config['epsilon_start'])
        self.epsilon_end = float(config['epsilon_end'])
        self.epsilon_decay = float(config['epsilon_decay'])

        hidden_layers = list(config['hidden_layers'])
        self.q_network = QNetwork(state_dim, action_dim, hidden_layers).to(device)
        self.target_network = QNetwork(state_dim, action_dim, hidden_layers).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=float(config['learning_rate']))
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = ReplayBuffer(capacity=int(config['replay_buffer_size']))

    def select_action(self, state: np.ndarray) -> int:
        """Pick an action using epsilon-greedy exploration."""
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each episode and clamp to configured minimum."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def store_transition(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        """Save transition to replay memory for later sampling."""
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_step(self) -> float:
        """Run one DQN gradient update if enough replay samples exist."""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.q_network(states_t).gather(1, actions_t)
        with torch.no_grad():
            max_next_q = self.target_network(next_states_t).max(dim=1, keepdim=True)[0]
            target_q = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def update_target_network(self) -> None:
        """Synchronize target network weights with online network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
