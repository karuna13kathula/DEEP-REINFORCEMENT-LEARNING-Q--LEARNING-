# Deep Q-Learning (DQN) Agent

A from-scratch Deep Reinforcement Learning implementation using PyTorch,
trained on Gymnasium's `CartPole-v1` (balance a pole on a moving cart).

## How DQN works (what's implemented here)

1. **Q-Network** — a small MLP that takes a state and outputs one Q-value
   per possible action (`state -> [Q(s,a1), Q(s,a2), ...]`).
2. **Epsilon-greedy exploration** — with probability ε the agent picks a
   random action (explore), otherwise it picks `argmax Q(s,a)` (exploit).
   ε decays linearly from 1.0 to 0.05 over training.
3. **Experience replay** — every `(state, action, reward, next_state, done)`
   transition is stored in a buffer. Training samples random mini-batches
   from this buffer instead of consecutive frames, which breaks harmful
   correlations and stabilizes learning.
4. **Target network** — a second, slow-moving copy of the Q-network is used
   to compute the TD target `r + γ * max_a' Q_target(s', a')`. It's synced
   to the main network every `target_update_every` steps. Without this,
   bootstrapping off a constantly-shifting network tends to diverge.
5. **Loss** — Huber loss (`smooth_l1_loss`) between predicted Q(s,a) and the
   TD target, with gradient clipping for stability.

## Setup
```bash
pip install torch gymnasium matplotlib numpy
```

## Run
```bash
# Train from scratch (saves dqn_model.pt + training_rewards.png)
python dqn.py --train --episodes 400

# Watch the trained agent play (requires a display; skip on headless servers)
python dqn.py --play --episodes 5
```

## Notes on tuning
- **CartPole-v1** is considered "solved" at an average reward of 475 over
  100 consecutive episodes. With default hyperparameters this typically
  takes a few hundred episodes — increase `--episodes` if it hasn't
  converged yet, or shorten `eps_decay_steps` in `DQNAgent.__init__` to
  explore less.
- To use a different Gym environment, change `ENV_NAME` at the top of
  `dqn.py`. Any environment with a `Box` observation space and a
  `Discrete` action space works out of the box (e.g. `LunarLander-v3`,
  `MountainCar-v0`).
- `DEVICE` auto-selects GPU (`cuda`) if available, otherwise CPU.

## Files
- `dqn.py` — full implementation: `QNetwork`, `ReplayBuffer`, `DQNAgent`,
  training loop, plotting, and a play/demo mode
- `dqn_model.pt` — saved network weights (created after training)
- `training_rewards.png` — reward-per-episode curve with moving average
  (created after training)
