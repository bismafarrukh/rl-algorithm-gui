"""
rl_core.py
==========
The Reinforcement Learning engine behind the MountainCar GUI.

This module contains NO GUI code so it can be imported, tested, and reused on
its own. It re-implements the three algorithms from the lab notebooks on the
`MountainCar-v0` environment:

    * Q-Learning  (tabular, state discretised into a 20 x 20 grid)
    * REINFORCE   (policy-gradient, 2 -> 128 -> 128 -> 3 network)
    * A2C         (actor-critic, shared body with an actor head + critic head)

Each agent exposes the same small interface so the GUI can treat them
identically:

    agent.train_episode(env)  -> EpisodeResult   (one episode of learning)
    agent.act_greedy(state)   -> int             (best action, no exploration)
    agent.save(path) / Agent.load(path)

Torch is only needed for REINFORCE and A2C. Q-Learning needs only NumPy, so the
app still works (with Q-Learning) on machines without PyTorch installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

try:  # Torch is optional: only REINFORCE / A2C need it.
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only when torch is missing
    TORCH_AVAILABLE = False


ENV_ID = "MountainCar-v0"
GOAL_POSITION = 0.5          # car reaches the flag when position >= 0.5
MAX_STEPS = 200              # MountainCar-v0 truncates at 200 steps
N_ACTIONS = 3                # 0 push left, 1 no push, 2 push right
ACTION_NAMES = {0: "Push left", 1: "No push", 2: "Push right"}


@dataclass
class EpisodeResult:
    """Everything the GUI needs to know about one finished episode."""
    reward: float                       # original (un-shaped) MountainCar reward
    steps: int
    success: bool                       # did the car reach the flag?
    positions: List[float] = field(default_factory=list)  # car x-position per step
    info: str = ""                      # short status string (e.g. epsilon value)


# --------------------------------------------------------------------------- #
#  Reward shaping (used during training only, exactly as in the notebooks)
# --------------------------------------------------------------------------- #
def shaped_reward(next_state, original_reward: float, terminated: bool,
                  position_scale: float = 5.0) -> float:
    """Add hints so the neural-net agents learn faster.

    Matches the notebooks: bonus for speed (momentum), bonus for being further
    right, and a big bonus for reaching the flag. Q-Learning does NOT use this;
    it learns from the raw -1-per-step reward like the original lab.
    """
    position, velocity = float(next_state[0]), float(next_state[1])
    reward = original_reward
    reward += 10.0 * abs(velocity)                 # encourage momentum
    reward += position_scale * (position + 0.5)    # encourage moving right
    if terminated or position >= GOAL_POSITION:
        reward += 100.0                            # flag bonus
    return reward


# =========================================================================== #
#  1) Q-LEARNING  (tabular)
# =========================================================================== #
class QLearningAgent:
    name = "Q-Learning"
    needs_torch = False

    def __init__(self, observation_space, num_bins=(20, 20),
                 learning_rate=0.1, discount_factor=0.99,
                 epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01,
                 seed=42):
        self.num_bins = np.array(num_bins)
        self.state_low = observation_space.low
        self.state_high = observation_space.high
        self.bin_width = (self.state_high - self.state_low) / self.num_bins

        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        rng = np.random.default_rng(seed)
        shape = (self.num_bins[0], self.num_bins[1], N_ACTIONS)
        self.q_table = rng.uniform(low=-2, high=0, size=shape)
        self._episode = 0

    def discretize(self, state):
        idx = ((state - self.state_low) / self.bin_width).astype(int)
        idx = np.clip(idx, 0, self.num_bins - 1)
        return tuple(idx)

    def act_greedy(self, state) -> int:
        return int(np.argmax(self.q_table[self.discretize(state)]))

    def train_episode(self, env) -> EpisodeResult:
        state, _ = env.reset(seed=42 + self._episode)
        ds = self.discretize(state)
        positions = [float(state[0])]
        total_reward = 0.0
        steps = 0
        success = False

        for step in range(MAX_STEPS):
            if np.random.random() < self.epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(self.q_table[ds]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            nds = self.discretize(next_state)

            current_q = self.q_table[ds + (action,)]
            target_q = 0.0 if terminated else reward + self.gamma * np.max(self.q_table[nds])
            self.q_table[ds + (action,)] = current_q + self.lr * (target_q - current_q)

            ds = nds
            total_reward += reward
            steps += 1
            positions.append(float(next_state[0]))
            if terminated:
                success = True
            if terminated or truncated:
                break

        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self._episode += 1
        return EpisodeResult(total_reward, steps, success, positions,
                             info=f"epsilon={self.epsilon:.3f}")

    def save(self, path):
        np.save(path, self.q_table)

    def load(self, path):
        self.q_table = np.load(path)


# =========================================================================== #
#  Torch networks + agents (REINFORCE and A2C)
# =========================================================================== #
if TORCH_AVAILABLE:

    class PolicyNetwork(nn.Module):
        def __init__(self, state_dim=2, action_dim=N_ACTIONS):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(state_dim, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
                nn.Linear(128, action_dim),
            )

        def forward(self, x):
            return self.model(x)

    class ActorCriticNetwork(nn.Module):
        def __init__(self, state_dim=2, action_dim=N_ACTIONS):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(state_dim, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
            )
            self.actor = nn.Linear(128, action_dim)
            self.critic = nn.Linear(128, 1)

        def forward(self, x):
            h = self.shared(x)
            return self.actor(h), self.critic(h)

    def _discounted_returns(rewards, gamma):
        out, g = [], 0.0
        for r in reversed(rewards):
            g = r + gamma * g
            out.insert(0, g)
        t = torch.tensor(out, dtype=torch.float32)
        if len(t) > 1:
            t = (t - t.mean()) / (t.std() + 1e-8)
        return t

    class ReinforceAgent:
        name = "REINFORCE"
        needs_torch = True

        def __init__(self, gamma=0.99, learning_rate=7e-4, entropy_beta=0.01, seed=42):
            self.gamma = gamma
            self.entropy_beta = entropy_beta
            self.policy = PolicyNetwork()
            self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
            self._episode = 0

        def _probs(self, state):
            t = torch.tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
            return torch.softmax(self.policy(t), dim=-1)

        def act_greedy(self, state) -> int:
            with torch.no_grad():
                return int(torch.argmax(self._probs(state), dim=-1).item())

        def train_episode(self, env) -> EpisodeResult:
            state, _ = env.reset(seed=42 + self._episode)
            log_probs, entropies, shaped, positions = [], [], [], [float(state[0])]
            total_reward = 0.0
            steps = 0
            success = False
            done = False

            while not done:
                probs = self._probs(state)
                dist = Categorical(probs)
                action = dist.sample()
                next_state, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated

                log_probs.append(dist.log_prob(action).squeeze())
                entropies.append(dist.entropy().squeeze())
                shaped.append(shaped_reward(next_state, reward, terminated))

                state = next_state
                total_reward += reward
                steps += 1
                positions.append(float(next_state[0]))
                if terminated:
                    success = True

            returns = _discounted_returns(shaped, self.gamma)
            log_probs_t = torch.stack(log_probs)
            entropies_t = torch.stack(entropies)
            loss = -(log_probs_t * returns).sum() - self.entropy_beta * entropies_t.sum()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()

            self._episode += 1
            return EpisodeResult(total_reward, steps, success, positions)

        def save(self, path):
            torch.save(self.policy.state_dict(), path)

        def load(self, path):
            self.policy.load_state_dict(torch.load(path, map_location="cpu"))
            self.policy.eval()

    class A2CAgent:
        name = "A2C"
        needs_torch = True

        def __init__(self, gamma=0.99, learning_rate=5e-4, entropy_beta=0.01, seed=42):
            self.gamma = gamma
            self.entropy_beta = entropy_beta
            self.model = ActorCriticNetwork()
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
            self._episode = 0

        def act_greedy(self, state) -> int:
            t = torch.tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = self.model(t)
                return int(torch.argmax(torch.softmax(logits, dim=-1), dim=-1).item())

        def train_episode(self, env) -> EpisodeResult:
            state, _ = env.reset(seed=42 + self._episode)
            positions = [float(state[0])]
            total_reward = 0.0
            steps = 0
            success = False
            done = False

            while not done:
                t = torch.tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
                logits, value = self.model(t)
                dist = Categorical(torch.softmax(logits, dim=-1))
                action = dist.sample()
                log_prob = dist.log_prob(action)
                entropy = dist.entropy()

                next_state, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                train_r = shaped_reward(next_state, reward, terminated,
                                        position_scale=2.0)  # A2C notebook uses 2.0

                nt = torch.tensor(np.asarray(next_state), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    _, next_value = self.model(nt)
                target = torch.tensor([[train_r]], dtype=torch.float32)
                if not terminated:
                    target = target + self.gamma * next_value
                advantage = target - value

                actor_loss = -log_prob * advantage.detach().squeeze()
                critic_loss = advantage.pow(2).mean()
                loss = actor_loss + 0.5 * critic_loss - self.entropy_beta * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                state = next_state
                total_reward += reward
                steps += 1
                positions.append(float(next_state[0]))
                if terminated:
                    success = True

            self._episode += 1
            return EpisodeResult(total_reward, steps, success, positions)

        def save(self, path):
            torch.save(self.model.state_dict(), path)

        def load(self, path):
            self.model.load_state_dict(torch.load(path, map_location="cpu"))
            self.model.eval()


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #
ALGORITHMS = ["Q-Learning", "REINFORCE", "A2C"]


def make_agent(name: str, observation_space):
    if name == "Q-Learning":
        return QLearningAgent(observation_space)
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            f"{name} needs PyTorch. Install it with:  pip install torch")
    if name == "REINFORCE":
        return ReinforceAgent()
    if name == "A2C":
        return A2CAgent()
    raise ValueError(f"Unknown algorithm: {name}")


def hill_height(x):
    """Ground height of MountainCar at position x (same curve gym renders)."""
    return np.sin(3.0 * x) * 0.45 + 0.55
