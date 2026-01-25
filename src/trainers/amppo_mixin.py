from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn

from src.actor_critic import ActorCriticCNN
from src.advantage_modulator import AdvantageModulator
from src.mlflow.tracker import (
  PPOExperimentTracker,
  compute_grad_norm,
)
from src.rollout_buffer import RolloutBuffer

if TYPE_CHECKING:
  from jaxtyping import Float, Int64
  from torch import Tensor

  from src.trainers.ppo_trainer import PPOHyperParams



class AMPPOMixin:
  hp: PPOHyperParams
  device: torch.device
  buffer: RolloutBuffer
  model: ActorCriticCNN
  optimizer: torch.optim.Adam
  tracker: Optional[PPOExperimentTracker]
  global_step: int

  am_modulator: AdvantageModulator

  def _setup_am_modulator(self) -> None:
    self.am_modulator = AdvantageModulator(self.hp.am, self.device)

  def compute_advantages(self) -> None:
    self.model.eval()
    with torch.no_grad():
      _, last_values = self.model.forward(self.obs) 
      
    self.buffer.compute_gae(
      last_value=last_values,
      gamma=self.hp.gamma,
      lam=self.hp.gae_lambda,
    )

    raw_adv_flat = self.buffer.advantages.flatten()
    am_metrics = self.am_modulator.update_ema_states(raw_adv_flat)

    if self.tracker:
      self.tracker.log_metrics(am_metrics, step=self.global_step)


  def _update_minibatch(
    self,
    mb_obs: Float[Tensor, "mb 4 84 84"],
    mb_actions: Int64[Tensor, "mb"],
    mb_old_logp: Float[Tensor, "mb"],
    mb_advantages: Float[Tensor, "mb"],
    mb_returns: Float[Tensor, "mb"],
    mb_old_values: Float[Tensor, "mb"],
  ) -> dict[str, float]:
    if self.device.type in ("mps", "cuda"):
      mb_obs = mb_obs.contiguous(memory_format=torch.channels_last)

    mb_adv_mod = self.am_modulator.modulate_minibatch(mb_advantages)
    mb_returns_mod = mb_adv_mod + mb_old_values

    if self.hp.am.norm_final_adv:
      adv_mean = mb_adv_mod.mean()
      adv_std = mb_adv_mod.std(unbiased=False).clamp_min(1e-8)
      mb_adv_policy = (mb_adv_mod - adv_mean) / adv_std
    else:
      mb_adv_policy = mb_adv_mod
      
    new_logp, entropy, new_values = self.model.evaluate_actions(mb_obs, mb_actions)

    log_ratio = new_logp - mb_old_logp
    ratio = log_ratio.exp()

    policy_loss = self._compute_policy_loss(mb_adv_policy, ratio)
    value_loss = self._compute_value_loss(new_values, mb_old_values, mb_returns_mod)
    entropy_loss = entropy.mean()

    loss = policy_loss + self.hp.vf_coef * value_loss - self.hp.ent_coef * entropy_loss

    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()

    grad_norm = compute_grad_norm(self.model.parameters())

    nn.utils.clip_grad_norm_(self.model.parameters(), self.hp.max_grad_norm)
    self.optimizer.step()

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
    
    

class AsyncAMPPOMixin(AMPPOMixin):

  def _compute_advantages_for(self, buffer: RolloutBuffer) -> None:
    self.model.eval()

    with torch.no_grad():
      _, last_values = self.model.forward(buffer.last_obs)

    buffer.compute_gae(
      last_value=last_values,
      gamma=self.hp.gamma,
      lam=self.hp.gae_lambda,
    )
    
    raw_adv_flat = buffer.advantages.flatten()
    am_metrics = self.am_modulator.update_ema_states(raw_adv_flat)

    with self._step_lock:
      step = self.global_step

    if self.tracker:
      self.tracker.log_metrics(am_metrics, step=step)
