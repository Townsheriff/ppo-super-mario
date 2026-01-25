# PPO Super Mario Bros

Train an agent to play Super Mario Bros using Proximal Policy Optimization (PPO).

https://github.com/Townsheriff/ppo-super-mario/raw/master/videos/episode_1.mp4

## Setup

```bash
uv sync
cp env.example .env
```

Configure `.env` with your MLflow credentials (optional).

## Train

```bash
uv run python train_mario.py

# Options
uv run python train_mario.py --sync        # Sync training (slower)
uv run python train_mario.py --no-mlflow   # Disable MLflow
uv run python train_mario.py --steps 1000000
```

## Play

```bash
uv run python play_checkpoint.py --ckpt ppo_mario_ckpt_step_901160.pt

# Record video
uv run python play_checkpoint.py --ckpt ppo_mario_ckpt_step_901160.pt --record videos/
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
