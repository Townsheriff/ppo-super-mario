from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from einops import rearrange

if TYPE_CHECKING:
  from jaxtyping import Float, Int64
  from torch import Tensor


class RolloutBuffer:
  def __init__(self, steps: int, n_envs: int, obs_shape: tuple, device: torch.device):
    self.steps = steps
    self.n_envs = n_envs
    self.obs_shape = obs_shape
    self.device = device
    self.total_size = steps * n_envs

    self.obs: Float[Tensor, "steps n_envs *obs_shape"] = torch.zeros(
      (steps, n_envs, *obs_shape), device=device
    )
    self.actions: Int64[Tensor, "steps n_envs"] = torch.zeros(
      (steps, n_envs), device=device, dtype=torch.long
    )
    self.logp: Float[Tensor, "steps n_envs"] = torch.zeros((steps, n_envs), device=device)
    self.rewards: Float[Tensor, "steps n_envs"] = torch.zeros((steps, n_envs), device=device)
    self.dones: Float[Tensor, "steps n_envs"] = torch.zeros((steps, n_envs), device=device)
    self.values: Float[Tensor, "steps n_envs"] = torch.zeros((steps, n_envs), device=device)

    self.advantages: Float[Tensor, "steps n_envs"] = torch.zeros((steps, n_envs), device=device)
    self.returns: Float[Tensor, "steps n_envs"] = torch.zeros((steps, n_envs), device=device)

    self.last_obs: Float[Tensor, "n_envs *obs_shape"] = torch.zeros(
      (n_envs, *obs_shape), device=device
    )

    self.ptr = 0

    self.episode_returns: list[float] = []
    self.episode_lens: list[int] = []

  def add(
    self,
    obs: Float[Tensor, "n_envs *obs_shape"],
    action: Int64[Tensor, "n_envs"],
    logp: Float[Tensor, "n_envs"],
    reward: Float[Tensor, "n_envs"],
    done: Float[Tensor, "n_envs"],
    value: Float[Tensor, "n_envs"],
  ) -> None:
    """Add a batch of transitions for all environments."""
    i = self.ptr
    self.obs[i] = obs
    self.actions[i] = action
    self.logp[i] = logp
    self.rewards[i] = reward
    self.dones[i] = done
    self.values[i] = value
    self.ptr += 1

  def compute_gae(
    self,
    last_value: Float[Tensor, "n_envs"],
    gamma: float,
    lam: float,
  ) -> None:
    """Compute GAE for all environments in parallel."""
    adv: Float[Tensor, "n_envs"] = torch.zeros(self.n_envs, device=self.device)

    for t in reversed(range(self.steps)):
      nonterminal = 1.0 - self.dones[t]  # (n_envs,)
      next_value = last_value if t == self.steps - 1 else self.values[t + 1]
      delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
      adv = delta + gamma * lam * nonterminal * adv
      self.advantages[t] = adv

    self.returns = self.advantages + self.values

  def get_batches(
    self, minibatch_size: int
  ) -> Iterator[
    tuple[
      Float[Tensor, "mb *obs_shape"],
      Int64[Tensor, "mb"],
      Float[Tensor, "mb"],
      Float[Tensor, "mb"],
      Float[Tensor, "mb"],
      Float[Tensor, "mb"],
    ]
  ]:
    """Yield minibatches by flattening (steps, n_envs) into single dimension."""
    # Flatten to (steps * n_envs, ...)
    obs_flat = rearrange(self.obs, "s e ... -> (s e) ...")
    actions_flat = rearrange(self.actions, "s e -> (s e)")
    logp_flat = rearrange(self.logp, "s e -> (s e)")
    advantages_flat = rearrange(self.advantages, "s e -> (s e)")
    returns_flat = rearrange(self.returns, "s e -> (s e)")
    values_flat = rearrange(self.values, "s e -> (s e)")

    idx = torch.randperm(self.total_size, device=self.device)

    for start in range(0, self.total_size, minibatch_size):
      mb = idx[start : start + minibatch_size]
      yield (
        obs_flat[mb],
        actions_flat[mb],
        logp_flat[mb],
        advantages_flat[mb],
        returns_flat[mb],
        values_flat[mb],
      )

  def set_last_obs(self, obs: Float[Tensor, "n_envs *obs_shape"]) -> None:
    self.last_obs.copy_(obs)

  def record_episode(self, ep_return: float, ep_len: int) -> None:
    self.episode_returns.append(ep_return)
    self.episode_lens.append(ep_len)

  def get_batch_stats(self) -> dict[str, float] | None:
    if not self.episode_returns:
      return None
    returns = self.episode_returns
    lens = self.episode_lens
    return {
      "n_episodes": len(returns),
      "return_max": max(returns),
      "return_min": min(returns),
      "return_avg": sum(returns) / len(returns),
      "len_max": max(lens),
      "len_min": min(lens),
      "len_avg": sum(lens) / len(lens),
    }

  def reset(self) -> None:
    self.ptr = 0
    self.episode_returns.clear()
    self.episode_lens.clear()
