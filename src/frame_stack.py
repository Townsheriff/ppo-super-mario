from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

if TYPE_CHECKING:
    from jaxtyping import Float, UInt8
    from numpy import ndarray as NP
    from torch import Tensor


@torch.no_grad()
def preprocess_obs(
    obs_np: "UInt8[NP, 'B H W 3'] | UInt8[NP, 'H W 3']",
    device: torch.device,
) -> "Float[Tensor, 'B 1 84 84']":
    """
    obs_np: (B, H, W, 3) or (H, W, 3) uint8 RGB
    returns: (B, 1, 84, 84) float32 in [0,1]
    """
    # Handle single observation case
    if obs_np.ndim == 3:
        obs_np = obs_np[np.newaxis, ...]

    # Fix negative strides / non-contiguous views
    if not obs_np.flags["C_CONTIGUOUS"] or any(s < 0 for s in obs_np.strides):
        obs_np = np.ascontiguousarray(obs_np)

    x = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
    x = rearrange(x, "b h w c -> b c h w") / 255.0  # (B, 3, H, W)

    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    x = 0.2989 * r + 0.5870 * g + 0.1140 * b  # (B, 1, H, W)

    x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
    return x


class FrameStack4:
    """
    Maintains a 4-frame stack: (N, 4, 84, 84) for N parallel environments.
    """

    def __init__(self, device: torch.device, n_envs: int = 1):
        self.device = device
        self.n_envs = n_envs
        self.frames: "Float[Tensor, 'N 4 84 84'] | None" = None

    def reset(self, obs_np: "UInt8[NP, 'N H W 3']") -> "Float[Tensor, 'N 4 84 84']":
        """Reset all environments with initial observations."""
        f = preprocess_obs(obs_np, self.device)  # (N, 1, 84, 84)
        self.frames = torch.cat([f, f, f, f], dim=1)  # (N, 4, 84, 84)
        return self.frames

    def step(self, obs_np: "UInt8[NP, 'N H W 3']") -> "Float[Tensor, 'N 4 84 84']":
        """Step all environments with new observations."""
        assert self.frames is not None
        f = preprocess_obs(obs_np, self.device)  # (N, 1, 84, 84)
        self.frames = torch.cat([self.frames[:, 1:], f], dim=1)  # shift + append
        return self.frames

    def reset_single(self, env_idx: int, obs_np: "UInt8[NP, '1 H W 3']") -> None:
        """Reset a single environment's frame stack after episode end."""
        assert self.frames is not None
        f = preprocess_obs(obs_np, self.device)  # (1, 1, 84, 84)
        self.frames[env_idx] = torch.cat([f, f, f, f], dim=1).squeeze(0)  # (4, 84, 84)
