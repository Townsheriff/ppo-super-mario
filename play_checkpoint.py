# play_checkpoint.py
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


@torch.no_grad()
def preprocess_obs(obs_np: np.ndarray, device: torch.device) -> torch.Tensor:
    # Fix negative strides / non-contiguous arrays
    if not obs_np.flags["C_CONTIGUOUS"] or any(s < 0 for s in obs_np.strides):
        obs_np = np.ascontiguousarray(obs_np)

    x = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    x = x.permute(0, 3, 1, 2) / 255.0  # (1,3,H,W)

    # grayscale
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    x = 0.2989 * r + 0.5870 * g + 0.1140 * b  # (1,1,H,W)

    # resize
    x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
    return x  # (1,1,84,84)


class FrameStack4:
    def __init__(self, device: torch.device):
        self.device = device
        self.frames = None

    def reset(self, obs_np: np.ndarray) -> torch.Tensor:
        f = preprocess_obs(obs_np, self.device)  # (1,1,84,84)
        self.frames = torch.cat([f, f, f, f], dim=1)  # (1,4,84,84)
        return self.frames

    def step(self, obs_np: np.ndarray) -> torch.Tensor:
        f = preprocess_obs(obs_np, self.device)
        self.frames = torch.cat([self.frames[:, 1:], f], dim=1)
        return self.frames


class ActorCriticCNN(nn.Module):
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

    def forward(self, x: torch.Tensor):
        z = self.feature(x)
        logits = self.pi(z)
        value = self.v(z).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act_greedy(self, x: torch.Tensor) -> int:
        logits, _ = self.forward(x)
        return int(torch.argmax(logits, dim=-1).item())

    @torch.no_grad()
    def act_sample(self, x: torch.Tensor) -> int:
        logits, _ = self.forward(x)
        dist = Categorical(logits=logits)
        return int(dist.sample().item())


def make_env(env_id: str):
    env = gym_super_mario_bros.make(
        env_id,
        render_mode="human",
        apply_api_compatibility=True,
    )
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    return env


def load_weights(model: nn.Module, path: str, device: torch.device):
    obj = torch.load(path, map_location=device)
    # support either:
    # 1) pure state_dict
    # 2) checkpoint dict with {"model": state_dict, ...}
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    model.load_state_dict(state, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ppo_mario_ckpt.pt", help="path to .pt file")
    ap.add_argument("--env", type=str, default="SuperMarioBros-v3", help="env id, fallback to v0 if needed")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Prefer MPS on Apple Silicon
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    env = make_env(args.env)

    n_actions = env.action_space.n
    model = ActorCriticCNN(n_actions).to(device)
    model.eval()

    load_weights(model, args.ckpt, device)

    stacker = FrameStack4(device=device)

    for ep in range(1, args.episodes + 1):
        obs_np, info = env.reset()
        obs = stacker.reset(obs_np)  # (1,4,84,84)

        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            if args.mode == "greedy":
                action = model.act_greedy(obs)
            else:
                action = model.act_sample(obs)

            next_obs_np, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += float(reward)
            steps += 1

            if done:
                break

            obs = stacker.step(next_obs_np)

        x_pos = info.get("x_pos", "N/A")
        t_left = info.get("time", "N/A")
        print(f"Episode {ep}: reward={total_reward:.2f} steps={steps} x_pos={x_pos} time={t_left}")

    env.close()


if __name__ == "__main__":
    main()
