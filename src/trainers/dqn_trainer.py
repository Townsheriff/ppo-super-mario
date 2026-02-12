from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
import numpy as np

from src.dqn_network import DQNNetwork, DoubleDQNNetwork
from src.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from src.gym_env import create_mario_env
from src.benchmark import TIMER

if TYPE_CHECKING:
  from jaxtyping import Float
  from torch import Tensor


@dataclass
class DQNHyperParams:
  total_timesteps: int = 1_000_000
  learning_rate: float = 2.5e-4
  buffer_size: int = 100_000
  batch_size: int = 32
  gamma: float = 0.99
  epsilon_start: float = 1.0
  epsilon_end: float = 0.01
  epsilon_decay_steps: int = 100_000
  target_update_freq: int = 1000
  learning_starts: int = 10_000
  train_freq: int = 4
  gradient_steps: int = 1
  tau: float = 0.005
  use_double_dqn: bool = True
  use_prioritized_replay: bool = False
  prioritized_replay_alpha: float = 0.6
  prioritized_replay_beta: float = 0.4
  prioritized_replay_beta_end: float = 1.0


class DQNTrainer:
  def __init__(self, hp: DQNHyperParams, tracker=None):
    self.hp = hp
    self.tracker = tracker
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    self.env = None
    self.network = None
    self.optimizer = None
    self.replay_buffer = None
    
    self.global_step = 0
    self.episode_count = 0
    self.best_score = float("-inf")

  def setup(self) -> None:
    self.env = create_mario_env()
    n_actions = self.env.action_space.n
    
    if self.hp.use_double_dqn:
      self.network = DoubleDQNNetwork(n_actions).to(self.device)
      self.optimizer = torch.optim.Adam(
        self.network.online_network.parameters(), 
        lr=self.hp.learning_rate
      )
    else:
      self.network = DQNNetwork(n_actions).to(self.device)
      self.optimizer = torch.optim.Adam(
        self.network.parameters(), 
        lr=self.hp.learning_rate
      )
    
    if self.hp.use_prioritized_replay:
      self.replay_buffer = PrioritizedReplayBuffer(
        self.hp.buffer_size, 
        self.device, 
        self.hp.prioritized_replay_alpha
      )
    else:
      self.replay_buffer = ReplayBuffer(self.hp.buffer_size, self.device)
    
    print(f"DQN Setup complete. Device: {self.device}")
    print(f"Network: {'Double DQN' if self.hp.use_double_dqn else 'DQN'}")
    print(f"Replay: {'Prioritized' if self.hp.use_prioritized_replay else 'Uniform'}")

  def get_epsilon(self, step: int) -> float:
    if step >= self.hp.epsilon_decay_steps:
      return self.hp.epsilon_end
    
    decay_ratio = step / self.hp.epsilon_decay_steps
    return self.hp.epsilon_start + (self.hp.epsilon_end - self.hp.epsilon_start) * decay_ratio

  def get_beta(self, step: int) -> float:
    if not self.hp.use_prioritized_replay:
      return 0.0
    
    progress = min(1.0, step / self.hp.total_timesteps)
    return self.hp.prioritized_replay_beta + (
      self.hp.prioritized_replay_beta_end - self.hp.prioritized_replay_beta
    ) * progress

  @TIMER.measure("DQNTrainer.compute_loss", warmup=True)
  def compute_loss(
    self,
    states: Float[Tensor, "B 4 84 84"],
    actions: Float[Tensor, "B"],
    rewards: Float[Tensor, "B"],
    next_states: Float[Tensor, "B 4 84 84"],
    dones: Float[Tensor, "B"],
    weights: Optional[Float[Tensor, "B"]] = None,
  ) -> tuple[Float[Tensor, ""], Optional[Float[Tensor, "B"]]]:
    
    if self.hp.use_double_dqn:
      current_q_values = self.network.forward(states).gather(1, actions.unsqueeze(1)).squeeze(1)
      
      with torch.no_grad():
        next_actions = self.network.forward(next_states).argmax(1)
        next_q_values = self.network.target_forward(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        target_q_values = rewards + self.hp.gamma * next_q_values * (~dones)
    else:
      current_q_values = self.network.forward(states).gather(1, actions.unsqueeze(1)).squeeze(1)
      
      with torch.no_grad():
        next_q_values = self.network.forward(next_states).max(1)[0]
        target_q_values = rewards + self.hp.gamma * next_q_values * (~dones)
    
    td_errors = current_q_values - target_q_values
    
    if weights is not None:
      loss = (weights * td_errors.pow(2)).mean()
      priorities = td_errors.abs() + 1e-6
      return loss, priorities
    else:
      loss = F.mse_loss(current_q_values, target_q_values)
      return loss, None

  @TIMER.measure("DQNTrainer.train_step", warmup=True)
  def train_step(self) -> dict[str, float]:
    if not self.replay_buffer.can_sample(self.hp.batch_size):
      return {}
    
    metrics = {}
    
    for _ in range(self.hp.gradient_steps):
      if self.hp.use_prioritized_replay:
        beta = self.get_beta(self.global_step)
        states, actions, rewards, next_states, dones, weights, indices = (
          self.replay_buffer.sample(self.hp.batch_size, beta)
        )
        loss, priorities = self.compute_loss(states, actions, rewards, next_states, dones, weights)
        
        if priorities is not None:
          self.replay_buffer.update_priorities(indices, priorities)
      else:
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.hp.batch_size)
        loss, _ = self.compute_loss(states, actions, rewards, next_states, dones)
      
      self.optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(
        self.network.parameters() if not self.hp.use_double_dqn else self.network.online_network.parameters(),
        max_norm=10.0
      )
      self.optimizer.step()
      
      metrics["dqn/loss"] = loss.item()
    
    if self.hp.use_double_dqn and self.global_step % self.hp.target_update_freq == 0:
      self.network.update_target_network(self.hp.tau)
    
    return metrics

  def collect_experience(self, num_steps: int) -> dict[str, float]:
    state, _ = self.env.reset()
    episode_reward = 0.0
    episode_length = 0
    episodes_completed = 0
    total_reward = 0.0
    
    metrics = {}
    
    for step in range(num_steps):
      epsilon = self.get_epsilon(self.global_step)
      
      state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
      action = self.network.act_epsilon_greedy(state_tensor, epsilon)
      
      next_state, reward, terminated, truncated, _ = self.env.step(action)
      done = terminated or truncated
      
      self.replay_buffer.push(state, action, reward, next_state, done)
      
      state = next_state
      episode_reward += reward
      episode_length += 1
      self.global_step += 1
      
      if done:
        episodes_completed += 1
        total_reward += episode_reward
        
        if episode_reward > self.best_score:
          self.best_score = episode_reward
        
        self.episode_count += 1
        state, _ = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
    
    if episodes_completed > 0:
      metrics["eval/avg_score"] = total_reward / episodes_completed
      metrics["eval/best_score"] = self.best_score
      metrics["eval/episodes"] = episodes_completed
    
    metrics["dqn/epsilon"] = self.get_epsilon(self.global_step)
    metrics["dqn/buffer_size"] = len(self.replay_buffer)
    
    return metrics

  def train(self) -> None:
    print("Starting DQN training...")
    start_time = time.time()
    
    while self.global_step < self.hp.total_timesteps:
      collect_metrics = self.collect_experience(self.hp.train_freq)
      
      if self.global_step >= self.hp.learning_starts:
        train_metrics = self.train_step()
        collect_metrics.update(train_metrics)
      
      if self.tracker and collect_metrics:
        self.tracker.log_metrics(collect_metrics, step=self.global_step)
      
      if self.global_step % 10000 == 0:
        elapsed = time.time() - start_time
        print(f"Step {self.global_step}/{self.hp.total_timesteps} | "
              f"Best Score: {self.best_score:.1f} | "
              f"Epsilon: {self.get_epsilon(self.global_step):.3f} | "
              f"Time: {elapsed:.1f}s")
        
        self.save_checkpoint()
    
    print("Training completed!")
    self.save_checkpoint(final=True)

  def save_checkpoint(self, final: bool = False) -> None:
    suffix = "final" if final else f"step_{self.global_step}"
    checkpoint_path = f"dqn_mario_ckpt_{suffix}.pt"
    
    if self.hp.use_double_dqn:
      state_dict = self.network.online_network.state_dict()
    else:
      state_dict = self.network.state_dict()
    
    torch.save({
      "model_state_dict": state_dict,
      "optimizer_state_dict": self.optimizer.state_dict(),
      "global_step": self.global_step,
      "best_score": self.best_score,
      "hyperparams": self.hp,
    }, checkpoint_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")

  def load_checkpoint(self, checkpoint_path: str) -> None:
    if not os.path.exists(checkpoint_path):
      print(f"Checkpoint not found: {checkpoint_path}")
      return
    
    checkpoint = torch.load(checkpoint_path, map_location=self.device)
    
    if self.hp.use_double_dqn:
      self.network.online_network.load_state_dict(checkpoint["model_state_dict"])
      self.network.hard_update_target_network()
    else:
      self.network.load_state_dict(checkpoint["model_state_dict"])
    
    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    self.global_step = checkpoint["global_step"]
    self.best_score = checkpoint["best_score"]
    
    print(f"Checkpoint loaded: {checkpoint_path}")
    print(f"Resumed at step {self.global_step}, best score: {self.best_score}")