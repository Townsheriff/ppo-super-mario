import math
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCriticCNN(nn.Module):
    def __init__(self, n_actions: int):
        super().__init__()
        # Input: (B,4,84,84)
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
            dummy = torch.zeros(1, 4, 84, 84)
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

    def forward(self, x: torch.Tensor):
        z = self.feature(x)
        logits = self.pi(z)
        value = self.v(z).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, x: torch.Tensor):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value

    def evaluate_actions(self, x: torch.Tensor, actions: torch.Tensor):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy()
        return logp, entropy, value
