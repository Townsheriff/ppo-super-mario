from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import mlflow
import numpy as np
import torch
import torch.nn as nn

from .config import MLflowConfig

if TYPE_CHECKING:
  from src.trainers.ppo_trainer import PPOHyperParams


@dataclass
class PPOMetrics:
  policy_loss: float
  value_loss: float
  entropy_loss: float
  approx_kl: float
  clip_fraction: float
  grad_norm: float
  explained_variance: float


@dataclass
class EvalMetrics:
  best_score: float
  avg_score: float
  worst_score: float
  score_variance: float
  n_episodes: int


@dataclass
class SamplingMetrics:
  n_samples: int
  n_transitions: int
  sampling_ratio: float
  n_episodes: int
  episode_len_min: int
  episode_len_max: int
  episode_len_avg: float


class PPOExperimentTracker:
  def __init__(self, config: MLflowConfig):
    self.config = config
    self.run = None
    self.start_time: float = 0.0
    self.best_score: Optional[float] = None

  def __enter__(self):
    if self.config.tracking_uri:
      mlflow.set_tracking_uri(self.config.tracking_uri)

    mlflow.set_experiment(self.config.experiment_name)
    self.run = mlflow.start_run(run_name=self.config.run_name)
    self.start_time = time.time()

    if self.config.log_system_metrics:
      mlflow.enable_system_metrics_logging()

    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    if self.run:
      mlflow.end_run()
    return False

  def log_hyperparams(self, hp: PPOHyperParams) -> None:
    params = {
      "total_timesteps": hp.total_timesteps,
      "n_envs": hp.n_envs,
      "rollout_steps": hp.rollout_steps,
      "gamma": hp.gamma,
      "gae_lambda": hp.gae_lambda,
      "clip_coef": hp.clip_coef,
      "ent_coef": hp.ent_coef,
      "vf_coef": hp.vf_coef,
      "max_grad_norm": hp.max_grad_norm,
      "lr": hp.lr,
      "update_epochs": hp.update_epochs,
      "minibatch_size": hp.minibatch_size,
      "target_kl": hp.target_kl,
      "value_clip": hp.value_clip,
      "seed": hp.seed,
      "survival_sampling": hp.survival_sampling,
    }
    mlflow.log_params(params)

  def log_model_summary(self, model: nn.Module) -> None:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mlflow.log_params({
      "total_parameters": total_params,
      "trainable_parameters": trainable_params,
    })

  def _wallclock_seconds(self) -> float:
    return time.time() - self.start_time

  def log_ppo_metrics(self, metrics: PPOMetrics, step: int) -> None:
    wallclock = self._wallclock_seconds()

    mlflow.log_metrics({
      "ppo/policy_loss": metrics.policy_loss,
      "ppo/value_loss": metrics.value_loss,
      "ppo/entropy_loss": metrics.entropy_loss,
      "ppo/approx_kl": metrics.approx_kl,
      "ppo/clip_fraction": metrics.clip_fraction,
      "ppo/grad_norm": metrics.grad_norm,
      "ppo/explained_variance": metrics.explained_variance,
      "time/wallclock_seconds": wallclock,
      "time/sps": step / max(wallclock, 1e-6),
    }, step=step)

  def log_eval_metrics(self, metrics: EvalMetrics, step: int) -> None:
    is_best = self.best_score is None or metrics.best_score > self.best_score
    if is_best:
      self.best_score = metrics.best_score

    mlflow.log_metrics({
      "eval/best_score": metrics.best_score,
      "eval/avg_score": metrics.avg_score,
      "eval/worst_score": metrics.worst_score,
      "eval/score_variance": metrics.score_variance,
      "eval/n_episodes": metrics.n_episodes,
      "eval/global_best_score": self.best_score,
    }, step=step)

  def log_sampling_metrics(self, metrics: SamplingMetrics, step: int) -> None:
    mlflow.log_metrics({
      "sampling/n_samples": metrics.n_samples,
      "sampling/n_transitions": metrics.n_transitions,
      "sampling/sampling_ratio": metrics.sampling_ratio,
      "sampling/n_episodes": metrics.n_episodes,
      "sampling/episode_len_min": metrics.episode_len_min,
      "sampling/episode_len_max": metrics.episode_len_max,
      "sampling/episode_len_avg": metrics.episode_len_avg,
    }, step=step)

  def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
    mlflow.log_metric(key, value, step=step)

  def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
    mlflow.log_metrics(metrics, step=step)

  def set_tag(self, key: str, value: Any) -> None:
    mlflow.set_tag(key, value)

  @property
  def run_id(self) -> Optional[str]:
    return self.run.info.run_id if self.run else None

  @property
  def run_url(self) -> Optional[str]:
    if not self.run:
      return None
    tracking_uri = mlflow.get_tracking_uri()
    experiment_id = self.run.info.experiment_id
    run_id = self.run.info.run_id
    return f"{tracking_uri}/#/experiments/{experiment_id}/runs/{run_id}"


def compute_explained_variance(
  values: torch.Tensor,
  returns: torch.Tensor,
) -> float:
  values_flat = values.flatten().detach().cpu().numpy()
  returns_flat = returns.flatten().detach().cpu().numpy()

  var_returns = np.var(returns_flat)
  if var_returns < 1e-8:
    return 0.0

  return float(1.0 - np.var(returns_flat - values_flat) / var_returns)


def compute_grad_norm(parameters) -> float:
  total_norm = 0.0
  for p in parameters:
    if p.grad is not None:
      total_norm += p.grad.data.norm(2).item() ** 2
  return float(total_norm ** 0.5)

