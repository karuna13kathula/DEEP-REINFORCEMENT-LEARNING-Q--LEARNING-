"""
Deep Reinforcement Learning: Deep Q-Learning (DQN)
====================================================

A from-scratch implementation of Deep Q-Learning with:
  - A small neural network Q-function approximator (PyTorch)
  - Experience replay buffer (breaks correlation between consecutive samples)
  - A separate target network (stabilizes the TD target)
  - Epsilon-greedy exploration with decay
  - Gradient clipping + Huber loss for training stability

Trained by default on Gymnasium's CartPole-v1, but works on any
environment with a discrete action space and a flat (Box) observation
space — just change ENV_NAME.

Usage:
    python dqn.py --train                 # train from scratch, save model + plot
    python dqn.py --play --episodes 5      # watch the trained agent (needs a display)
"""

import argparse
import os
import random
from collections import deque, namedtuple

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "dqn_model.pt")
PLOT_PATH = os.path.join(BASE_DIR, "training_rewards.png")

ENV_NAME = "CartPole-v1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))


# --------------------------------------------------------------------------- #
# Q-Network
# --------------------------------------------------------------------------- #
class QNetwork(nn.Module):
    """Simple MLP mapping state -> Q-value for each discrete action."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# Replay Buffer
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    """Fixed-size cyclic buffer storing past transitions for random sampling."""

    def __init__(self, capacity: int = 50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int) -> Transition:
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


# --------------------------------------------------------------------------- #
# DQN Agent
# --------------------------------------------------------------------------- #
class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 10_000,
        target_update_every: int = 500,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size

        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_update_every = target_update_every

        self.policy_net = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_net = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)

        self.steps_done = 0

    def epsilon(self) -> float:
        """Linear decay from eps_start to eps_end over eps_decay_steps."""
        frac = min(1.0, self.steps_done / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        eps = 0.0 if greedy else self.epsilon()
        if random.random() < eps:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            q_values = self.policy_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def optimize(self):
        """Sample a batch and take one gradient step on the Bellman TD error."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)

        states = torch.as_tensor(np.array(batch.state), dtype=torch.float32, device=DEVICE)
        actions = torch.as_tensor(batch.action, dtype=torch.int64, device=DEVICE).unsqueeze(1)
        rewards = torch.as_tensor(batch.reward, dtype=torch.float32, device=DEVICE).unsqueeze(1)
        next_states = torch.as_tensor(np.array(batch.next_state), dtype=torch.float32, device=DEVICE)
        dones = torch.as_tensor(batch.done, dtype=torch.float32, device=DEVICE).unsqueeze(1)

        # Q(s, a) for the actions actually taken
        q_values = self.policy_net(states).gather(1, actions)

        # Bellman target using the target network (Double DQN style action
        # selection would use policy_net here; vanilla DQN uses target_net
        # for both selection and evaluation, which is what we do below).
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            td_target = rewards + self.gamma * next_q_values * (1 - dones)

        loss = F.smooth_l1_loss(q_values, td_target)  # Huber loss, robust to outliers

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.steps_done += 1
        if self.steps_done % self.target_update_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def save(self, path: str = MODEL_PATH):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str = MODEL_PATH):
        self.policy_net.load_state_dict(torch.load(path, map_location=DEVICE))
        self.target_net.load_state_dict(self.policy_net.state_dict())


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def train(num_episodes: int = 400, solved_reward: float = 475.0, log_every: int = 20):
    env = gym.make(ENV_NAME)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim, action_dim)

    episode_rewards = []
    recent_rewards = deque(maxlen=100)

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, float(done))
            agent.optimize()

            state = next_state
            episode_reward += reward

        episode_rewards.append(episode_reward)
        recent_rewards.append(episode_reward)
        avg_recent = np.mean(recent_rewards)

        if episode % log_every == 0:
            print(
                f"Episode {episode:4d} | reward {episode_reward:6.1f} | "
                f"avg(100) {avg_recent:6.1f} | epsilon {agent.epsilon():.3f}"
            )

        if avg_recent >= solved_reward and len(recent_rewards) == recent_rewards.maxlen:
            print(f"\nSolved in {episode} episodes! Average reward: {avg_recent:.1f}")
            break

    env.close()
    agent.save()
    print(f"Saved trained model to {MODEL_PATH}")

    plot_rewards(episode_rewards)
    return agent, episode_rewards


def plot_rewards(rewards, window: int = 20):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rewards, alpha=0.3, color="#4C72B0", label="Episode reward")
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            range(window - 1, len(rewards)), moving_avg,
            color="#DD8452", linewidth=2, label=f"{window}-episode moving avg",
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title(f"DQN Training on {ENV_NAME}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved training curve to {PLOT_PATH}")


# --------------------------------------------------------------------------- #
# Play with a trained agent
# --------------------------------------------------------------------------- #
def play(num_episodes: int = 5, render: bool = True):
    env = gym.make(ENV_NAME, render_mode="human" if render else None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim, action_dim)
    agent.load()

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        print(f"Episode {episode}: reward = {total_reward:.1f}")

    env.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Deep Q-Learning (DQN) agent")
    parser.add_argument("--train", action="store_true", help="Train the agent from scratch")
    parser.add_argument("--play", action="store_true", help="Run a trained agent")
    parser.add_argument("--episodes", type=int, default=400, help="Number of training/play episodes")
    args = parser.parse_args()

    if args.play:
        play(num_episodes=args.episodes if args.episodes <= 20 else 5)
    else:
        train(num_episodes=args.episodes)


if __name__ == "__main__":
    main()
