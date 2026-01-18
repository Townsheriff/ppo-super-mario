import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def preprocess_obs(obs_np: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    obs_np: (N, H, W, 3) or (H, W, 3) uint8 RGB
    returns: (N, 1, 84, 84) float32 in [0,1]
    """
    # Handle single observation case
    if obs_np.ndim == 3:
        obs_np = obs_np[np.newaxis, ...]

    # Fix negative strides / non-contiguous views
    if not obs_np.flags["C_CONTIGUOUS"] or any(s < 0 for s in obs_np.strides):
        obs_np = np.ascontiguousarray(obs_np)

    x = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
    x = x.permute(0, 3, 1, 2) / 255.0  # (N, 3, H, W)

    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    x = 0.2989 * r + 0.5870 * g + 0.1140 * b  # (N, 1, H, W)

    x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
    return x  # (N, 1, 84, 84)


class FrameStack4:
    """
    Maintains a 4-frame stack: (N, 4, 84, 84) for N parallel environments.
    """
    def __init__(self, device: torch.device, n_envs: int = 1):
        self.device = device
        self.n_envs = n_envs
        self.frames: torch.Tensor | None = None

    def reset(self, obs_np: np.ndarray) -> torch.Tensor:
        """Reset all environments with initial observations."""
        f = preprocess_obs(obs_np, self.device)  # (N, 1, 84, 84)
        self.frames = torch.cat([f, f, f, f], dim=1)  # (N, 4, 84, 84)
        return self.frames

    def step(self, obs_np: np.ndarray) -> torch.Tensor:
        """Step all environments with new observations."""
        assert self.frames is not None
        f = preprocess_obs(obs_np, self.device)  # (N, 1, 84, 84)
        self.frames = torch.cat([self.frames[:, 1:], f], dim=1)  # shift + append
        return self.frames

    def reset_single(self, env_idx: int, obs_np: np.ndarray) -> None:
        """Reset a single environment's frame stack after episode end."""
        assert self.frames is not None
        f = preprocess_obs(obs_np, self.device)  # (1, 1, 84, 84)
        self.frames[env_idx] = torch.cat([f, f, f, f], dim=1).squeeze(0)  # (4, 84, 84)
