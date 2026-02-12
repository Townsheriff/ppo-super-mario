# RL Super Mario Bros

Train an agent to play Super Mario Bros using Proximal Policy Optimization (PPO) or Deep Q-Network (DQN).

https://github.com/Townsheriff/ppo-super-mario/raw/master/videos/episode_1.mp4

## Setup

```bash
uv sync
cp env.example .env
```

Configure `.env` with your MLflow credentials (optional).

## Train

### PPO Training
```bash
uv run python train_mario.py

# Options
uv run python train_mario.py --sync        # Sync training (slower)
uv run python train_mario.py --no-mlflow   # Disable MLflow
uv run python train_mario.py --steps 1000000
```

### DQN Training (Alternative Approach)
```bash
uv run python train_mario_dqn.py

# Options
uv run python train_mario_dqn.py --double-dqn          # Use Double DQN (default)
uv run python train_mario_dqn.py --no-double-dqn       # Use standard DQN
uv run python train_mario_dqn.py --prioritized-replay  # Use prioritized experience replay
uv run python train_mario_dqn.py --steps 1000000       # Training steps
uv run python train_mario_dqn.py --learning-rate 1e-4  # Learning rate
uv run python train_mario_dqn.py --buffer-size 200000  # Replay buffer size
```

## Play

### PPO Checkpoints
```bash
uv run python play_checkpoint.py --ckpt ppo_mario_ckpt_step_901160.pt

# Record video
uv run python play_checkpoint.py --ckpt ppo_mario_ckpt_step_901160.pt --record videos/
```

### DQN Checkpoints
```bash
uv run python play_dqn_checkpoint.py --ckpt dqn_mario_ckpt_step_500000.pt

# Record video
uv run python play_dqn_checkpoint.py --ckpt dqn_mario_ckpt_step_500000.pt --record videos/

# Play with exploration
uv run python play_dqn_checkpoint.py --ckpt dqn_mario_ckpt_step_500000.pt --epsilon 0.1
```

## MLflow Metrics

### Evaluation Metrics (per rollout)

| Metric | Description |
|--------|-------------|
| `eval/best_score` | Maximum episode return achieved in this rollout |
| `eval/avg_score` | Mean episode return across all completed episodes |
| `eval/worst_score` | Minimum episode return in this rollout |
| `eval/score_variance` | Variance of episode returns (indicates consistency) |
| `eval/global_best_score` | Best score achieved across the entire training run |

### PPO Training Metrics

| Metric | Description |
|--------|-------------|
| `ppo/policy_loss` | Clipped surrogate objective loss |
| `ppo/value_loss` | MSE between predicted and actual returns |
| `ppo/entropy_loss` | Entropy of the policy distribution |
| `ppo/approx_kl` | Approximate KL divergence between old and new policy |
| `ppo/clip_fraction` | Fraction of samples where the ratio was clipped |
| `ppo/grad_norm` | L2 norm of gradients before clipping |
| `ppo/explained_variance` | How well the value function predicts returns (1.0 = perfect) |

### DQN Training Metrics

| Metric | Description |
|--------|-------------|
| `dqn/loss` | Mean squared error between predicted and target Q-values |
| `dqn/epsilon` | Current exploration rate (epsilon-greedy) |
| `dqn/buffer_size` | Current size of the replay buffer |

## Algorithm Comparison

### PPO (Proximal Policy Optimization)
- **Type**: Policy gradient method
- **Advantages**: Stable training, good sample efficiency, handles continuous action spaces
- **Best for**: Complex environments with continuous control

### DQN (Deep Q-Network)
- **Type**: Value-based method
- **Advantages**: Sample efficient, proven performance on discrete actions
- **Features**: 
  - Double DQN for reduced overestimation bias
  - Prioritized experience replay for better learning
  - Target network for stable training
- **Best for**: Discrete action spaces like Super Mario Bros
