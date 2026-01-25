from __future__ import annotations

import queue
import threading
from typing import Optional

import torch

from src.mlflow.tracker import PPOExperimentTracker
from src.rollout_buffer import RolloutBuffer
from src.trainers.ppo_trainer import (
  PPOHyperParams,
  PPOTrainer,
  TPPOMixin,
)
from src.trainers.amppo_mixin import AsyncAMPPOMixin


class AsyncPPOTrainer(PPOTrainer):

  def __init__(self, hp: PPOHyperParams, tracker: Optional[PPOExperimentTracker] = None):
    super().__init__(hp, tracker)

    self._buffers: list[RolloutBuffer] = []
    self._ready_queue: queue.Queue[RolloutBuffer] = queue.Queue(maxsize=1)
    self._free_queue: queue.Queue[RolloutBuffer] = queue.Queue(maxsize=1)

    self._stop_event = threading.Event()
    self._collector_thread: threading.Thread | None = None
    self._step_lock = threading.Lock()

  def setup(self) -> None:
    self._setup_core()
    obs_shape = self.obs.shape[1:]
    self._buffers = [self._setup_buffer(obs_shape) for _ in range(2)]
    self._free_queue.put(self._buffers[1])

  def _collect_rollout_into(self, buffer: RolloutBuffer) -> None:
    self.model.eval()
    buffer.reset()

    for _ in range(self.hp.rollout_steps):
      with self._step_lock:
        self.global_step += 1
        current_step = self.global_step

      with torch.no_grad():
        actions, logps, values = self.model.act(self.obs)

      actions_np = actions.cpu().numpy()

      next_obs_np, rewards, dones, infos = self._step_envs(actions_np)

      buffer.add(
        obs=self.obs,
        action=actions,
        logp=logps,
        reward=torch.tensor(rewards, device=self.device, dtype=torch.float32),
        done=torch.tensor(dones, device=self.device, dtype=torch.float32),
        value=values,
      )

      if dones.any():
        self._handle_episode_ends(dones, infos, buffer)

      self.obs = self._obs_to_tensor(next_obs_np)

      if current_step >= self.hp.total_timesteps:
        break

    buffer.set_last_obs(self.obs)

  def _collector_loop(self) -> None:
    current_buffer = self._buffers[0]

    while not self._stop_event.is_set():
      self._collect_rollout_into(current_buffer)
      self._ready_queue.put(current_buffer)

      with self._step_lock:
        if self.global_step >= self.hp.total_timesteps:
          break

      current_buffer = self._free_queue.get()

  def _compute_advantages_for(self, buffer: RolloutBuffer) -> None:
    self.model.eval()
    
    with torch.no_grad():
      _, last_values = self.model.forward(buffer.last_obs)

    buffer.compute_gae(
      last_value=last_values,
      gamma=self.hp.gamma,
      lam=self.hp.gae_lambda,
    )

    adv_mean = buffer.advantages.mean()
    adv_std = buffer.advantages.std(unbiased=False).clamp_min(self.hp.adv_eps)
    
    buffer.advantages = (buffer.advantages - adv_mean) / adv_std

  def _update_policy_from(self, buffer: RolloutBuffer):
    return self.update_policy(buffer)

  def _start_collector(self) -> None:
    self._stop_event.clear()
    self._collector_thread = threading.Thread(target=self._collector_loop, daemon=True)
    self._collector_thread.start()

  def _stop_collector(self) -> None:
    self._stop_event.set()
    if self._collector_thread is not None:
      self._collector_thread.join(timeout=5.0)
      self._collector_thread = None

  def train(self) -> None:
    batch_size = self.hp.rollout_steps * self.hp.n_envs
    print(f"[Async] Training with {self.hp.n_envs} parallel envs, batch_size={batch_size}")

    if self.tracker:
      self.tracker.log_hyperparams(self.hp)
      self.tracker.log_model_summary(self.model)
      self.tracker.set_tag("trainer", "async")

    self._start_collector()

    try:
      while True:
        with self._step_lock:
          if self.global_step >= self.hp.total_timesteps:
            break

        try:
          buffer = self._ready_queue.get(timeout=30.0)
        except queue.Empty:
          print("[Async] Warning: Timeout waiting for rollout buffer")
          continue

        with self._step_lock:
          current_step = self.global_step

        print(f"[Async] Training on rollout at step {current_step}/{self.hp.total_timesteps}")
        self._log_batch_stats_for(buffer)

        self._update_learning_rate()
        self._compute_advantages_for(buffer)

        ppo_metrics = self._update_policy_from(buffer)
        eval_metrics = self.get_eval_metrics(buffer)

        if self.tracker:
          self.tracker.log_ppo_metrics(ppo_metrics, step=current_step)
          if eval_metrics:
            self.tracker.log_eval_metrics(eval_metrics, step=current_step)

        with self._step_lock:
          done = self.global_step >= self.hp.total_timesteps

        if not done:
          self._free_queue.put(buffer)

        if self._should_checkpoint():
          self.save_checkpoint()

    finally:
      self._stop_collector()

    self.env.close()
    self.save_final_policy()


class AsyncTPPOTrainer(TPPOMixin, AsyncPPOTrainer):
  pass



class AsyncAMPPOTrainer(AsyncAMPPOMixin, AsyncPPOTrainer):
  def setup(self) -> None:
    super().setup()
    self._setup_am_modulator()


class AsyncAMTPPOTrainer(AsyncAMPPOMixin, TPPOMixin, AsyncPPOTrainer):
  def setup(self) -> None:
    super().setup()
    self._setup_am_modulator()
