from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from src.benchmark import TIMER

if TYPE_CHECKING:
  from jaxtyping import Float, Int64
  from torch import Tensor


class DQNNetwork(nn.Module):
  def __init__(self, n_actions: int):
    super().__init__()
    
    self.feature = nn.Sequential(
      nn.Conv2d(4, 32, kernel_size=8, stride=4),
      nn.ReLU(inplace=True),
      nn.Conv2d(32, 64, kernel_size=4, stride=2),
      nn.ReLU(inplace=True),
      nn.Conv2d(64, 64, kernel_size=3, stride=1),
      nn.ReLU(inplace=True),
      nn.Flatten(),
    )

    with torch.no_grad():
      dummy: Float[Tensor, "1 4 84 84"] = torch.zeros(1, 4, 84, 84)
      feat_dim = self.feature(dummy).shape[1]

    self.q_network = nn.Sequential(
      nn.Linear(feat_dim, 512),
      nn.ReLU(inplace=True),
      nn.Linear(512, 512),
      nn.ReLU(inplace=True),
      nn.Linear(512, n_actions),
    )

    for m in self.modules():
      if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
        if m.bias is not None:
          nn.init.zeros_(m.bias)

  @TIMER.measure("DQNNetwork.forward", warmup=True)
  def forward(self, x: Float[Tensor, "B 4 84 84"]) -> Float[Tensor, "B n_actions"]:
    z = self.feature(x)
    q_values = self.q_network(z)
    return q_values

  @torch.no_grad()
  def act_greedy(self, x: Float[Tensor, "1 4 84 84"]) -> int:
    q_values = self.forward(x)
    return int(torch.argmax(q_values, dim=-1).item())

  @torch.no_grad()
  def act_epsilon_greedy(self, x: Float[Tensor, "1 4 84 84"], epsilon: float) -> int:
    if torch.rand(1).item() < epsilon:
      return torch.randint(0, self.q_network[-1].out_features, (1,)).item()
    return self.act_greedy(x)


class DoubleDQNNetwork(nn.Module):
  def __init__(self, n_actions: int):
    super().__init__()
    
    self.online_network = DQNNetwork(n_actions)
    self.target_network = DQNNetwork(n_actions)
    
    self.target_network.load_state_dict(self.online_network.state_dict())
    
    for param in self.target_network.parameters():
      param.requires_grad = False

  def forward(self, x: Float[Tensor, "B 4 84 84"]) -> Float[Tensor, "B n_actions"]:
    return self.online_network(x)

  def target_forward(self, x: Float[Tensor, "B 4 84 84"]) -> Float[Tensor, "B n_actions"]:
    return self.target_network(x)

  def update_target_network(self, tau: float = 0.005) -> None:
    for target_param, online_param in zip(
      self.target_network.parameters(), self.online_network.parameters()
    ):
      target_param.data.copy_(tau * online_param.data + (1.0 - tau) * target_param.data)

  def hard_update_target_network(self) -> None:
    self.target_network.load_state_dict(self.online_network.state_dict())

  @torch.no_grad()
  def act_greedy(self, x: Float[Tensor, "1 4 84 84"]) -> int:
    return self.online_network.act_greedy(x)

  @torch.no_grad()
  def act_epsilon_greedy(self, x: Float[Tensor, "1 4 84 84"], epsilon: float) -> int:
    return self.online_network.act_epsilon_greedy(x, epsilon)