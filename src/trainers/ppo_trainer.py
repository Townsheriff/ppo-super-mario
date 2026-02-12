from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
import torch.nn as nn

from src.actor_critic import ActorCriticCNN
from src.advantage_modulator import (
  AdamHyperParams,
  AdvantageModulator,
  AMHyperParams,
  DynAGHyperParams,
  OptimizerHyperParams,
  default_am_hp,
  default_optimizer_hp,
)
from src.benchmark import TIMER
from src.gym_env import make_vec_env
from src.mlflow.tracker import (
  EvalMetrics,
  PPOExperimentTracker,
  PPOMetrics,
  compute_explained_variance,
  compute_grad_norm,
)
from src.optimizers.sgd import DynAG
from src.rollout_buffer import RolloutBuffer
from src.trainers.amppo_mixin import AMPPOMixin

if TYPE_CHECKING:
  from jaxtyping import Float, Int64
  from torch import Tensor


@dataclass
class PPOHyperParams:
  total_timesteps: int = 1_000_000
  n_envs: int = 24  # Number of parallel environments (8 is PPO paper default for Atari)
  rollout_steps: int = 2048  # Steps per env per rollout (total batch = n_envs * rollout_steps)
  gamma: float = 0.99
  gae_lambda: float = 0.95
  clip_coef: float = 0.2
  ent_coef: float = 0
  vf_coef: float = 0.5
  max_grad_norm: float = 0.5
  lr: float = 2.5e-4
  update_epochs: int = 10
  minibatch_size: int = 256
  target_kl: float = 0.02
  value_clip: bool = True
  anneal_lr: bool = True
  checkpoint_freq: int = 100_000
  render: bool = False
  game: str = "mario"
  seed: int = 0
  adv_eps: float = 1e-8
  tppo_beta: float = 1.0
  am: AMHyperParams = field(default_factory=default_am_hp)
  optimizer: OptimizerHyperParams = field(default_factory=default_optimizer_hp)


class PPOTrainer:
  def __init__(self, hp: PPOHyperParams, tracker: Optional[PPOExperimentTracker] = None):
    self.hp = hp
    self.tracker = tracker

    # Will be initialized in setup
    self.device: torch.device = None  # type: ignore[assignment]
    self.env = None
    self.model: ActorCriticCNN = None  # type: ignore[assignment]
    self.optimizer: torch.optim.Optimizer = None  # type: ignore[assignment]
    self.buffer: RolloutBuffer = None  # type: ignore[assignment]

    # Training state
    self.global_step = 0
    self.start_time = 0.0
    self.obs: Float[Tensor, "n_envs 4 84 84"] = None  # type: ignore[assignment]

    # Per-environment episode tracking
    self.episode_returns: np.ndarray = None  # type: ignore[assignment]
    self.episode_lens: np.ndarray = None  # type: ignore[assignment]
    self.episode_count = 0

  def _setup_seed(self) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(self.hp.seed)
    torch.manual_seed(self.hp.seed)

  def _setup_device(self) -> torch.device:
    """Select the best available device (MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
      return torch.device("mps")
    elif torch.cuda.is_available():
      return torch.device("cuda")
    return torch.device("cpu")

  def _setup_model(self, n_actions: int) -> ActorCriticCNN:
    """Initialize and optimize the actor-critic model."""
    model = ActorCriticCNN(n_actions).to(self.device)

    # Memory format optimization for GPU
    if self.device.type in ("mps", "cuda"):
      model = model.to(memory_format=torch.channels_last)

    model = torch.compile(model)
    return model

  def _setup_optimizer(self) -> torch.optim.Optimizer:
    """Create optimizer based on hyperparameter settings."""
    opt = self.hp.optimizer

    if isinstance(opt, DynAGHyperParams):
      return DynAG(
        self.model.parameters(),
        lr=self.hp.lr,
        momentum=opt.momentum,
        weight_decay=opt.weight_decay,
        k_val=opt.k_val,
        hyper=dict(
          tau=opt.tau,
          p_star=opt.p_star,
          beta=opt.beta,
          eta=opt.eta,
          rho=opt.rho,
          eps=opt.eps,
          alpha_min=opt.alpha_min,
          alpha_max=opt.alpha_max,
        ),
        shrink=dict(
          lambda_rms=opt.lambda_rms,
          s_min=opt.s_min,
          gamma=opt.gamma,
          ema_beta=opt.ema_beta,
          warmup_steps=opt.warmup_steps,
        ),
      )

    if isinstance(opt, AdamHyperParams):
      return torch.optim.Adam(
        self.model.parameters(),
        lr=self.hp.lr,
        eps=opt.eps,
      )

    raise ValueError(f"Unknown optimizer: {opt}")

  def _setup_environment(self):
    """Initialize the Mario environment."""
    return make_vec_env(n_envs=self.hp.n_envs, render=self.hp.render, game=self.hp.game)

  def _setup_buffer(self, obs_shape: tuple) -> RolloutBuffer:
    """Create the rollout buffer for storing experiences."""
    return RolloutBuffer(
      steps=self.hp.rollout_steps,
      n_envs=self.hp.n_envs,
      obs_shape=obs_shape,
      device=self.device,
    )

  def _obs_to_tensor(self, obs_np: np.ndarray) -> Float[Tensor, "n_envs 4 84 84"]:
    """Convert numpy observation to normalized tensor on device."""
    return torch.from_numpy(obs_np).to(device=self.device, dtype=torch.float32) / 255.0

  def _setup_core(self) -> None:
    self._setup_seed()
    self.device = self._setup_device()
    self.env = self._setup_environment()

    n_actions = self.env.single_action_space.n

    self.model = self._setup_model(n_actions)
    self.optimizer = self._setup_optimizer()

    # Initial environment reset
    obs_np, _ = self.env.reset()
    self.obs = self._obs_to_tensor(obs_np)  # (n_envs, 4, 84, 84)

    # Initialize per-environment tracking arrays
    self.episode_returns = np.zeros(self.hp.n_envs, dtype=np.float32)
    self.episode_lens = np.zeros(self.hp.n_envs, dtype=np.int32)
    self.start_time = time.time()

  def setup(self) -> None:
    self._setup_core()
    single_obs_shape = self.obs.shape[1:]
    self.buffer = self._setup_buffer(single_obs_shape)

  # -------------------------------------------------------------------------
  # Environment Interaction
  # -------------------------------------------------------------------------

  def _infos_to_list(self, infos_dict: dict) -> list:
    """Convert vectorized env info dict to list of dicts."""
    # Vectorized envs return {"key": [val1, val2, ...], ...}
    # Convert to [{key: val1}, {key: val2}, ...]
    info_list = [{} for _ in range(self.hp.n_envs)]
    for key, values in infos_dict.items():
      # Handle special keys that contain nested info dicts
      if key in ("final_info", "final_observation", "_final_info", "_final_observation"):
        for i, val in enumerate(values):
          if val is not None:
            info_list[i][key] = val
      else:
        for i, val in enumerate(values):
          info_list[i][key] = val
    return info_list

  @TIMER.measure("PPOTrainer._step_envs", warmup=True)
  def _step_envs(self, actions: np.ndarray):
    """Step all environments with given actions (vectorized)."""
    next_obs_np, ext_rewards, terminateds, truncateds, infos_dict = self.env.step(actions)
    ext_rewards = ext_rewards.astype(np.float32)
    dones = terminateds | truncateds
    infos = self._infos_to_list(infos_dict)

    # Update episode tracking
    self.episode_returns += ext_rewards
    self.episode_lens += 1

    return next_obs_np, ext_rewards, dones, infos

  def _handle_episode_ends(self, dones: np.ndarray, infos: list, buffer: RolloutBuffer | None = None) -> None:
    """Handle episode endings for environments that are done (vectorized)."""
    buf = buffer or self.buffer
    for i in range(self.hp.n_envs):
      if dones[i]:
        self.episode_count += 1

        if buf is not None:
          buf.record_episode(float(self.episode_returns[i]), int(self.episode_lens[i]))

        # Vectorized envs auto-reset; FrameStack wrapper handles frame stack reset
        self.episode_returns[i] = 0.0
        self.episode_lens[i] = 0

  def _log_batch_stats(self) -> None:
    """Print batch-level episode statistics."""
    self._log_batch_stats_for(self.buffer)

  def _log_batch_stats_for(self, buffer: RolloutBuffer | None) -> None:
    """Print batch-level episode statistics for a specific buffer."""
    if buffer is None:
      return
    stats = buffer.get_batch_stats()
    if stats is None:
      return

    print(
      f"[batch stats] episodes={stats['n_episodes']:.0f} | "
      f"return: max={stats['return_max']:.2f} min={stats['return_min']:.2f} avg={stats['return_avg']:.2f} | "
      f"len: max={stats['len_max']:.0f} min={stats['len_min']:.0f} avg={stats['len_avg']:.1f}"
    )

  def get_eval_metrics(self, buffer: Optional[RolloutBuffer] = None) -> Optional[EvalMetrics]:
    """Compute evaluation metrics from episode returns in buffer."""
    buf = buffer or self.buffer
    if buf is None or not buf.episode_returns:
      return None

    returns = np.array(buf.episode_returns)
    return EvalMetrics(
      best_score=float(np.max(returns)),
      avg_score=float(np.mean(returns)),
      worst_score=float(np.min(returns)),
      score_variance=float(np.var(returns)),
      n_episodes=len(returns),
    )

  @TIMER.measure("PPOTrainer.collect_rollout", warmup=True)
  def collect_rollout(self) -> None:
    """Collect a full rollout of experiences into the buffer (vectorized)."""
    self.model.eval()
    self.buffer.reset()

    for _ in range(self.hp.rollout_steps):
      self.global_step += 1

      # Get actions from policy for all envs
      with torch.no_grad():
        actions, logps, values = self.model.act(self.obs)
      actions_np = actions.cpu().numpy()

      # Step all environments
      next_obs_np, rewards, dones, infos = self._step_envs(actions_np)

      # Store transitions for all envs
      self.buffer.add(
        obs=self.obs,
        action=actions,
        logp=logps,
        reward=torch.tensor(rewards, device=self.device, dtype=torch.float32),
        done=torch.tensor(dones, device=self.device, dtype=torch.float32),
        value=values,
      )

      # Handle episode endings (reset tracking variables)
      if dones.any():
        self._handle_episode_ends(dones, infos)

      # Update observations for all envs
      self.obs = self._obs_to_tensor(next_obs_np)

      if self.global_step >= self.hp.total_timesteps:
        break

  @TIMER.measure("PPOTrainer.compute_advantages", warmup=True)
  def compute_advantages(self) -> None:
    """Compute GAE advantages and normalize them (vectorized)."""
    # Bootstrap value estimate for all envs
    self.model.eval()
    with torch.no_grad():
      _, last_values = self.model.forward(self.obs)

    # Compute GAE
    self.buffer.compute_gae(
      last_value=last_values,
      gamma=self.hp.gamma,
      lam=self.hp.gae_lambda,
    )

    # Normalize advantages across all (steps * n_envs) experiences
    adv_mean = self.buffer.advantages.mean()
    adv_std = self.buffer.advantages.std(unbiased=False).clamp_min(1e-8)
    self.buffer.advantages = (self.buffer.advantages - adv_mean) / adv_std

  def _compute_policy_loss(
    self,
    advantages: Float[Tensor, "mb"],
    ratio: Float[Tensor, "mb"],
  ) -> Float[Tensor, ""]:
    eps = self.hp.clip_coef
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
    return torch.max(pg_loss1, pg_loss2).mean()

  def _compute_value_loss(
    self,
    new_values: Float[Tensor, "mb"],
    old_values: Float[Tensor, "mb"],
    returns: Float[Tensor, "mb"],
  ) -> Float[Tensor, ""]:
    """Compute value loss with optional clipping."""
    if self.hp.value_clip:
      v_clipped = old_values + torch.clamp(
        new_values - old_values, -self.hp.clip_coef, self.hp.clip_coef
      )
      v_loss1 = (new_values - returns).pow(2)
      v_loss2 = (v_clipped - returns).pow(2)
      return 0.5 * torch.max(v_loss1, v_loss2).mean()
    return 0.5 * (new_values - returns).pow(2).mean()

  def _update_minibatch(
    self,
    mb_obs: Float[Tensor, "mb 4 84 84"],
    mb_actions: Int64[Tensor, "mb"],
    mb_old_logp: Float[Tensor, "mb"],
    mb_advantages: Float[Tensor, "mb"],
    mb_returns: Float[Tensor, "mb"],
    mb_old_values: Float[Tensor, "mb"],
  ) -> dict[str, float]:
    """Perform one gradient update on a minibatch. Returns metrics dict."""
    if self.device.type in ("mps", "cuda"):
      mb_obs = mb_obs.contiguous(memory_format=torch.channels_last)

    # Forward pass
    new_logp, entropy, new_values = self.model.evaluate_actions(mb_obs, mb_actions)

    # Compute probability ratio
    log_ratio = new_logp - mb_old_logp
    ratio = log_ratio.exp()

    # Compute losses
    policy_loss = self._compute_policy_loss(mb_advantages, ratio)
    value_loss = self._compute_value_loss(new_values, mb_old_values, mb_returns)
    entropy_loss = entropy.mean()

    # Combined loss
    loss = policy_loss + self.hp.vf_coef * value_loss - self.hp.ent_coef * entropy_loss

    # Gradient step
    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()

    grad_norm = compute_grad_norm(self.model.parameters())

    nn.utils.clip_grad_norm_(self.model.parameters(), self.hp.max_grad_norm)
    self.optimizer.step()

    # Compute approximate KL for early stopping
    with torch.no_grad():
      approx_kl = (mb_old_logp - new_logp).mean().clamp_min(0.0)
      clip_fraction = ((ratio - 1.0).abs() > self.hp.clip_coef).float().mean()

    return {
      "policy_loss": float(policy_loss.item()),
      "value_loss": float(value_loss.item()),
      "entropy_loss": float(entropy_loss.item()),
      "approx_kl": float(approx_kl.item()),
      "clip_fraction": float(clip_fraction.item()),
      "grad_norm": grad_norm,
    }

  @TIMER.measure("PPOTrainer.update_policy", warmup=5)
  def update_policy(self, buffer: Optional[RolloutBuffer] = None) -> PPOMetrics:
    """Run PPO update epochs with early stopping on KL divergence."""
    self.model.train()
    buf = buffer or self.buffer

    all_metrics: list[dict[str, float]] = []

    for _ in range(self.hp.update_epochs):
      epoch_kls = []

      for batch in buf.get_batches(self.hp.minibatch_size):
        mb_obs, mb_act, mb_logp, mb_adv, mb_ret, mb_val = batch
        metrics = self._update_minibatch(mb_obs, mb_act, mb_logp, mb_adv, mb_ret, mb_val)
        all_metrics.append(metrics)
        epoch_kls.append(metrics["approx_kl"])
    
      # Check if the average KL divergence for this epoch exceeds the threshold for early stopping.
      mean_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
      if mean_kl > self.hp.target_kl:
        break

    explained_var = compute_explained_variance(buf.values, buf.returns)
    current_lr = self.optimizer.param_groups[0]["lr"]

    return PPOMetrics(
      policy_loss=float(np.mean([m["policy_loss"] for m in all_metrics])),
      value_loss=float(np.mean([m["value_loss"] for m in all_metrics])),
      entropy_loss=float(np.mean([m["entropy_loss"] for m in all_metrics])),
      approx_kl=float(np.mean([m["approx_kl"] for m in all_metrics])),
      clip_fraction=float(np.mean([m["clip_fraction"] for m in all_metrics])),
      grad_norm=float(np.mean([m["grad_norm"] for m in all_metrics])),
      explained_variance=explained_var,
      learning_rate=current_lr,
    )

  # -------------------------------------------------------------------------
  # Checkpointing
  # -------------------------------------------------------------------------

  def save_checkpoint(self, path: str | None = None) -> None:
    """Save model and optimizer state."""
    if path is None:
      path = f"ppo_mario_ckpt_step_{self.global_step}.pt"
    checkpoint = {
      "model": self.model.state_dict(),
      "optimizer": self.optimizer.state_dict(),
      "global_step": self.global_step,
      "device": self.device.type,
    }
    torch.save(checkpoint, path)
    print(f"Saved checkpoint at step {self.global_step} ({path})")

  def save_final_policy(self, path: str | None = None) -> None:
    """Save final trained policy weights."""
    if path is None:
      path = f"ppo_mario_policy_final_step_{self.global_step}.pt"
    torch.save(self.model.state_dict(), path)
    print(f"Training complete. Saved: {path}")

  def _should_checkpoint(self) -> bool:
    """Check if we crossed a checkpoint boundary during the last rollout."""
    prev_step = self.global_step - self.hp.rollout_steps
    return prev_step // self.hp.checkpoint_freq < self.global_step // self.hp.checkpoint_freq

  def _update_learning_rate(self) -> None:
    """Linearly anneal learning rate from initial value to 0."""
    if not self.hp.anneal_lr:
      return

    progress = self.global_step / self.hp.total_timesteps
    new_lr = self.hp.lr * (1.0 - progress)

    for param_group in self.optimizer.param_groups:
      param_group["lr"] = new_lr

  # -------------------------------------------------------------------------
  # Main Training Loop
  # -------------------------------------------------------------------------

  def train(self) -> None:
    batch_size = self.hp.rollout_steps * self.hp.n_envs
    print(f"Training with {self.hp.n_envs} parallel environments, batch_size={batch_size}")

    if self.tracker:
      self.tracker.log_hyperparams(self.hp)
      self.tracker.log_model_summary(self.model)
      self.tracker.set_tag("trainer", "sync")

    while self.global_step < self.hp.total_timesteps:
      print(f"Global Step {self.global_step + 1}/{self.hp.total_timesteps}")

      # Collect experiences
      self.collect_rollout()
      self._log_batch_stats()

      # Update learning rate
      self._update_learning_rate()

      # Prepare for update
      self.compute_advantages()

      ppo_metrics = self.update_policy()
      eval_metrics = self.get_eval_metrics()

      if self.tracker:
        self.tracker.log_ppo_metrics(ppo_metrics, step=self.global_step)

        if eval_metrics:
          self.tracker.log_eval_metrics(eval_metrics, step=self.global_step)

      if self._should_checkpoint():
        self.save_checkpoint()

    self.env.close()
    self.save_final_policy()


class TPPOMixin:
  hp: PPOHyperParams

  def _compute_policy_loss(
    self,
    advantages: Float[Tensor, "mb"],
    ratio: Float[Tensor, "mb"],
  ) -> Float[Tensor, ""]:
    eps = self.hp.clip_coef
    beta = self.hp.tppo_beta
    abs_adv = advantages.abs()

    in_region = (ratio - 1.0).abs() <= eps
    above_region = ratio > (1.0 + eps)

    obj_in = ratio * advantages
    obj_above = (1.0 + eps) * advantages - beta * (ratio - (1.0 + eps)) * abs_adv
    obj_below = (1.0 - eps) * advantages - beta * ((1.0 - eps) - ratio) * abs_adv

    objective = torch.where(in_region, obj_in, torch.where(above_region, obj_above, obj_below))
    return -objective.mean()


class TPPOTrainer(TPPOMixin, PPOTrainer):
  pass


class AMPPOTrainer(AMPPOMixin, PPOTrainer):
  def setup(self) -> None:
    super().setup()
    self._setup_am_modulator()


class AMTPPOTrainer(AMPPOMixin, TPPOMixin, PPOTrainer):
  def setup(self) -> None:
    super().setup()
    self._setup_am_modulator()

