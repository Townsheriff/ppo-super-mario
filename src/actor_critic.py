from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributions import Categorical
from src.benchmark import TIMER

if TYPE_CHECKING:
    from jaxtyping import Float, Int64
    from torch import Tensor


class ActorCriticCNN(nn.Module):
    def __init__(self, n_actions: int):
        super().__init__()
        # Input: (B, 4, 84, 84)
        self.feature = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        # Determine feature size dynamically
        with torch.no_grad():
            dummy: "Float[Tensor, '1 4 84 84']" = torch.zeros(1, 4, 84, 84)
            feat_dim = self.feature(dummy).shape[1]

        self.pi = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, n_actions),
        )
        self.v = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1),
        )

        # Orthogonal init (common PPO practice)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Smaller init on last layers
        nn.init.orthogonal_(self.pi[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.v[-1].weight, gain=1.0)

    @TIMER.measure("ActorCriticCNN.forward", warmup=True)
    def forward(
        self, x: "Float[Tensor, 'B 4 84 84']"
    ) -> tuple["Float[Tensor, 'B n_actions']", "Float[Tensor, 'B']"]:
        z = self.feature(x)
        logits = self.pi(z)
        value = self.v(z).squeeze(-1)
        return logits, value

    @TIMER.measure("ActorCriticCNN.act", warmup=True)
    @torch.no_grad()
    def act(
        self, x: "Float[Tensor, 'B 4 84 84']"
    ) -> tuple[
        "Int64[Tensor, 'B']",
        "Float[Tensor, 'B']",
        "Float[Tensor, 'B']",
    ]:
        """Sample action during training (returns action, log_prob, value)."""
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value

    @torch.no_grad()
    def act_greedy(self, x: "Float[Tensor, '1 4 84 84']") -> int:
        """Select best action (for inference/evaluation)."""
        logits, _ = self.forward(x)
        return int(torch.argmax(logits, dim=-1).item())

    @torch.no_grad()
    def act_sample(self, x: "Float[Tensor, '1 4 84 84']") -> int:
        """Sample action (for inference/evaluation)."""
        logits, _ = self.forward(x)
        dist = Categorical(logits=logits)
        return int(dist.sample().item())

    @TIMER.measure("ActorCriticCNN.evaluate_actions", warmup=True)
    def evaluate_actions(
        self,
        x: "Float[Tensor, 'B 4 84 84']",
        actions: "Int64[Tensor, 'B']",
    ) -> tuple[
        "Float[Tensor, 'B']",
        "Float[Tensor, 'B']",
        "Float[Tensor, 'B']",
    ]:
        """Evaluate actions during training (returns log_prob, entropy, value)."""
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy()
        return logp, entropy, value
