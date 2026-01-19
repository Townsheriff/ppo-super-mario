# PPO Super Mario Bros

Train an agent to play Super Mario Bros using Proximal Policy Optimization (PPO).

## Setup

```bash
uv sync
cp env.example .env
```

Configure `.env` with your MLflow credentials.

## Training

```bash
# Async training with MLflow (default)
uv run python train_mario.py

# Sync training
uv run python train_mario.py --sync

# Disable MLflow
uv run python train_mario.py --no-mlflow

# Custom experiment name
uv run python train_mario.py --experiment my-experiment --run-name run-1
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
| `ppo/policy_loss` | Clipped surrogate objective loss. Lower values indicate the policy update is improving expected returns. |
| `ppo/value_loss` | MSE between predicted and actual returns. Lower values mean better value estimation. |
| `ppo/entropy_loss` | Entropy of the policy distribution. Higher values encourage exploration. |
| `ppo/approx_kl` | Approximate KL divergence between old and new policy. Used for early stopping to prevent destructive updates. |
| `ppo/clip_fraction` | Fraction of samples where the ratio was clipped. High values indicate the policy is changing rapidly. |
| `ppo/grad_norm` | L2 norm of gradients before clipping. Monitors training stability. |
| `ppo/explained_variance` | How well the value function predicts returns (1.0 = perfect, 0.0 = baseline). |

### Time Metrics

| Metric | Description |
|--------|-------------|
| `time/wallclock_seconds` | Total training time elapsed |
| `time/sps` | Steps per second (throughput) |

## Play Trained Agent

```bash
uv run python play_checkpoint.py --checkpoint ppo_mario_ckpt_step_901222.pt
```

