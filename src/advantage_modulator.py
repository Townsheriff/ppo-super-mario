from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from jaxtyping import Float
  from torch import Tensor


@dataclass
class AMHyperParams:
  enabled: bool = False
  kappa_shared: float = 2.0
  tau: float = 1.25
  p_star: float = 0.10
  eta: float = 0.3
  rho_alpha: float = 0.1
  rho_sat: float = 0.98
  alpha_min: float = 1e-12
  alpha_max: float = 1e12
  eps: float = 1e-5
  alpha_init: float = 1.0
  s_prev_init: float = 0.10
  norm_final_adv: bool = True


def default_am_hp() -> AMHyperParams:
  return AMHyperParams()


@dataclass
class AdamHyperParams:
  name: str = "adam"
  eps: float = 1e-5


@dataclass
class DynAGHyperParams:
  name: str = "dynag"
  momentum: float = 0.9
  weight_decay: float = 1e-4
  k_val: float = 1.5
  tau: float = 1.5
  p_star: float = 0.10
  beta: float = 1 / 3
  eta: float = 0.3
  rho: float = 0.1
  eps: float = 1e-5
  alpha_min: float = 1e-12
  alpha_max: float = 1e12
  lambda_rms: float = 0.3
  s_min: float = 0.1
  gamma: float = 1.0
  ema_beta: float = 0.98
  warmup_steps: int = 500


OptimizerHyperParams = AdamHyperParams | DynAGHyperParams


def default_optimizer_hp() -> OptimizerHyperParams:
  return AdamHyperParams()


class AdvantageModulator:
  def __init__(self, hp: AMHyperParams, device: torch.device):
    self.hp = hp
    self.device = device

    self.alpha_ema = hp.alpha_init
    self.s_prev_ema = hp.s_prev_init

    self.frozen_alpha: float = hp.alpha_init
    self.frozen_s_prev: float = hp.s_prev_init

  def update_ema_states(self, raw_advantages: Float[Tensor, "total"]) -> dict[str, float]:
    hp = self.hp
    eps = hp.eps

    n_batch = raw_advantages.norm(p=2)
    sigma_batch = raw_advantages.std(unbiased=False) + eps

    if n_batch < eps:
      self.frozen_alpha = self.alpha_ema
      self.frozen_s_prev = self.s_prev_ema
      return self._get_metrics()

    alpha_target = hp.kappa_shared * (n_batch + eps) / sigma_batch * (
      hp.p_star / (self.s_prev_ema + eps)
    ) ** hp.eta

    alpha_new = (1.0 - hp.rho_alpha) * self.alpha_ema + hp.rho_alpha * float(alpha_target)
    self.alpha_ema = max(hp.alpha_min, min(hp.alpha_max, alpha_new))

    a_tilde = raw_advantages / (n_batch + eps)
    z_batch = self.alpha_ema * a_tilde

    s_curr = (z_batch.abs() > hp.tau).float().mean()
    self.s_prev_ema = (1.0 - hp.rho_sat) * self.s_prev_ema + hp.rho_sat * float(s_curr)

    self.frozen_alpha = self.alpha_ema
    self.frozen_s_prev = self.s_prev_ema

    return self._get_metrics()

  def modulate_minibatch(self, raw_adv: Float[Tensor, "mb"]) -> Float[Tensor, "mb"]:
    hp = self.hp
    eps = hp.eps

    n_mb = raw_adv.norm(p=2)
    if n_mb < eps:
      return raw_adv

    a_tilde = raw_adv / (n_mb + eps)
    z_mb = self.frozen_alpha * a_tilde
    m_gate = hp.kappa_shared * torch.tanh(z_mb)

    return raw_adv.abs() * m_gate

  def _get_metrics(self) -> dict[str, float]:
    return {
      "am/alpha_ema": self.alpha_ema,
      "am/s_prev_ema": self.s_prev_ema,
    }

