from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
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

    # Track current step within episode for each env (persists across rollouts)
    self.env_step_counters: np.ndarray = np.zeros(n_envs, dtype=np.int32)
    # Step offset at start of rollout (for handling rollovers)
    self.rollover_offsets: np.ndarray = np.zeros(n_envs, dtype=np.int32)

    self.ptr = 0

    self.episode_returns: list[float] = []
    self.episode_lens: list[int] = []

    # Sampled data for batching (populated by init_random_rollout or init_sampled_rollout)
    self._sampled_obs: Float[Tensor, "n *obs_shape"] = None  # type: ignore
    self._sampled_actions: Int64[Tensor, "n"] = None  # type: ignore
    self._sampled_logp: Float[Tensor, "n"] = None  # type: ignore
    self._sampled_advantages: Float[Tensor, "n"] = None  # type: ignore
    self._sampled_returns: Float[Tensor, "n"] = None  # type: ignore
    self._sampled_values: Float[Tensor, "n"] = None  # type: ignore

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

    # Update step counters: increment, then reset to 0 if done
    done_np = done.cpu().numpy() if isinstance(done, torch.Tensor) else done
    self.env_step_counters = (self.env_step_counters + 1) * (1 - done_np).astype(np.int32)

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

  def init_random_rollout(self) -> None:
    """Initialize sampled data using all transitions (random shuffling)."""
    self._sampled_obs = rearrange(self.obs, "s e ... -> (s e) ...")
    self._sampled_actions = rearrange(self.actions, "s e -> (s e)")
    self._sampled_logp = rearrange(self.logp, "s e -> (s e)")
    self._sampled_advantages = rearrange(self.advantages, "s e -> (s e)")
    self._sampled_returns = rearrange(self.returns, "s e -> (s e)")
    self._sampled_values = rearrange(self.values, "s e -> (s e)")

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
    """Yield minibatches from sampled data (call init_random_rollout or init_sampled_rollout first)."""
    n = self._sampled_obs.shape[0]
    idx = torch.randperm(n, device=self.device)

    for start in range(0, n, minibatch_size):
      mb = idx[start : start + minibatch_size]
      yield (
        self._sampled_obs[mb],
        self._sampled_actions[mb],
        self._sampled_logp[mb],
        self._sampled_advantages[mb],
        self._sampled_returns[mb],
        self._sampled_values[mb],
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

  def _build_survival_curve(self, episode_lengths: list[int]) -> np.ndarray:
    sorted_lens = sorted(episode_lengths)
    max_len = sorted_lens[-1]
    R = np.zeros(max_len, dtype=np.int32)

    n = len(sorted_lens)
    i = 0
    prev_len = 0
    while i < n:
      ep_len = sorted_lens[i]
      count = n - i
      R[prev_len:ep_len] = count
      while i < n and sorted_lens[i] == ep_len:
        i += 1
      prev_len = ep_len

    return R

  def _step_keep_probabilities(self, reach_counts: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    R = reach_counts.astype(float)
    return np.clip(R[-1] / (R + eps), 0.0, 1.0)

  def init_sampled_rollout(self) -> None:
    """Initialize sampled data using survival-based probability sampling."""
    dones_np = self.dones.cpu().numpy()

    # First pass: collect episode lengths by scanning dones
    self._episode_lengths: list[int] = []
    episode_info: list[tuple[int, int, int, int]] = []  # (env, buf_start, buf_end, ep_len)

    for env in range(self.n_envs):
      ep_start_buf = 0
      ep_start_step = self.rollover_offsets[env]

      for t in range(self.steps):
        is_done = dones_np[t, env] == 1.0
        is_last = t == self.steps - 1

        if is_done or is_last:
          steps_in_buf = t - ep_start_buf + 1
          ep_len = ep_start_step + steps_in_buf
          self._episode_lengths.append(ep_len)
          episode_info.append((env, ep_start_buf, t + 1, ep_len))

          ep_start_buf = t + 1
          ep_start_step = 0 if is_done else ep_len

    # Build survival curve from collected episode lengths
    R = self._build_survival_curve(self._episode_lengths)

    sampled_obs = []
    sampled_actions = []
    sampled_logp = []
    sampled_advantages = []
    sampled_returns = []
    sampled_values = []

    # Second pass: sample based on survival probabilities
    ep_start_step = 0
    for env, buf_start, buf_end, ep_len in episode_info:
      steps_in_buf = buf_end - buf_start

      # Slice survival curve for this episode
      R_segment = R[ep_start_step:ep_len].copy()

      # Adjust: remove count of episodes that go beyond this one
      longer_count = R[ep_len] if ep_len < len(R) else 0
      R_segment -= longer_count
      R_segment = np.maximum(R_segment, 1)

      keep_prob = self._step_keep_probabilities(R_segment)

      # Sample steps based on keep probability
      mask = np.random.random(steps_in_buf) < keep_prob[:steps_in_buf]
      buf_indices = np.arange(buf_start, buf_end)[mask]

      for buf_t in buf_indices:
        sampled_obs.append(self.obs[buf_t, env])
        sampled_actions.append(self.actions[buf_t, env])
        sampled_logp.append(self.logp[buf_t, env])
        sampled_advantages.append(self.advantages[buf_t, env])
        sampled_returns.append(self.returns[buf_t, env])
        sampled_values.append(self.values[buf_t, env])

    self._sampled_obs = torch.stack(sampled_obs)
    self._sampled_actions = torch.stack(sampled_actions)
    self._sampled_logp = torch.stack(sampled_logp)
    self._sampled_advantages = torch.stack(sampled_advantages)
    self._sampled_returns = torch.stack(sampled_returns)
    self._sampled_values = torch.stack(sampled_values)

  def get_sampling_metrics(self) -> dict[str, float]:
    n_samples = self._sampled_obs.shape[0] if self._sampled_obs is not None else 0
    n_transitions = self.steps * self.n_envs
    ep_lens = self._episode_lengths if hasattr(self, '_episode_lengths') else []

    return {
      "n_samples": n_samples,
      "n_transitions": n_transitions,
      "sampling_ratio": n_samples / n_transitions if n_transitions > 0 else 0.0,
      "n_episodes": len(ep_lens),
      "episode_len_min": min(ep_lens) if ep_lens else 0,
      "episode_len_max": max(ep_lens) if ep_lens else 0,
      "episode_len_avg": sum(ep_lens) / len(ep_lens) if ep_lens else 0.0,
    }

  def reset(self) -> None:
    # Save step offsets for rollover episodes before resetting
    self.rollover_offsets = self.env_step_counters.copy()
    self.ptr = 0
    self.episode_returns.clear()
    self.episode_lens.clear()
