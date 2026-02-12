from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import numpy as np

if TYPE_CHECKING:
  from jaxtyping import Float, Int64, Bool
  from torch import Tensor


@dataclass
class Experience:
  state: np.ndarray
  action: int
  reward: float
  next_state: np.ndarray
  done: bool


class ReplayBuffer:
  def __init__(self, capacity: int, device: torch.device):
    self.capacity = capacity
    self.device = device
    self.buffer = deque(maxlen=capacity)
    self.position = 0

  def push(
    self,
    state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    done: bool,
  ) -> None:
    experience = Experience(state, action, reward, next_state, done)
    self.buffer.append(experience)

  def sample(
    self, batch_size: int
  ) -> tuple[
    Float[Tensor, "B 4 84 84"],
    Int64[Tensor, "B"],
    Float[Tensor, "B"],
    Float[Tensor, "B 4 84 84"],
    Bool[Tensor, "B"],
  ]:
    batch = random.sample(self.buffer, batch_size)
    
    states = torch.stack([
      torch.from_numpy(exp.state).float() for exp in batch
    ]).to(self.device)
    
    actions = torch.tensor([exp.action for exp in batch], dtype=torch.long).to(self.device)
    
    rewards = torch.tensor([exp.reward for exp in batch], dtype=torch.float).to(self.device)
    
    next_states = torch.stack([
      torch.from_numpy(exp.next_state).float() for exp in batch
    ]).to(self.device)
    
    dones = torch.tensor([exp.done for exp in batch], dtype=torch.bool).to(self.device)
    
    return states, actions, rewards, next_states, dones

  def __len__(self) -> int:
    return len(self.buffer)

  def can_sample(self, batch_size: int) -> bool:
    return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer:
  def __init__(self, capacity: int, device: torch.device, alpha: float = 0.6):
    self.capacity = capacity
    self.device = device
    self.alpha = alpha
    self.buffer = deque(maxlen=capacity)
    self.priorities = deque(maxlen=capacity)
    self.max_priority = 1.0

  def push(
    self,
    state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    done: bool,
  ) -> None:
    experience = Experience(state, action, reward, next_state, done)
    self.buffer.append(experience)
    self.priorities.append(self.max_priority)

  def sample(
    self, batch_size: int, beta: float = 0.4
  ) -> tuple[
    Float[Tensor, "B 4 84 84"],
    Int64[Tensor, "B"],
    Float[Tensor, "B"],
    Float[Tensor, "B 4 84 84"],
    Bool[Tensor, "B"],
    Float[Tensor, "B"],
    list[int],
  ]:
    priorities = np.array(self.priorities, dtype=np.float32)
    probabilities = priorities ** self.alpha
    probabilities /= probabilities.sum()
    
    indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
    
    weights = (len(self.buffer) * probabilities[indices]) ** (-beta)
    weights /= weights.max()
    weights = torch.from_numpy(weights).float().to(self.device)
    
    batch = [self.buffer[idx] for idx in indices]
    
    states = torch.stack([
      torch.from_numpy(exp.state).float() for exp in batch
    ]).to(self.device)
    
    actions = torch.tensor([exp.action for exp in batch], dtype=torch.long).to(self.device)
    
    rewards = torch.tensor([exp.reward for exp in batch], dtype=torch.float).to(self.device)
    
    next_states = torch.stack([
      torch.from_numpy(exp.next_state).float() for exp in batch
    ]).to(self.device)
    
    dones = torch.tensor([exp.done for exp in batch], dtype=torch.bool).to(self.device)
    
    return states, actions, rewards, next_states, dones, weights, indices.tolist()

  def update_priorities(self, indices: list[int], priorities: Float[Tensor, "B"]) -> None:
    for idx, priority in zip(indices, priorities.cpu().numpy()):
      self.priorities[idx] = priority
      self.max_priority = max(self.max_priority, priority)

  def __len__(self) -> int:
    return len(self.buffer)

  def can_sample(self, batch_size: int) -> bool:
    return len(self.buffer) >= batch_size