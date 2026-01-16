# ppo_mario_torch.py
# Vanilla PPO for Super Mario Bros (single environment) using PyTorch only.
# Python 3.13 compatible, no third-party RL libs.

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


# ----------------------------
# Utils: preprocessing + frame stack
# ----------------------------

@torch.no_grad()
def preprocess_obs(obs_np: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    obs_np: (H, W, 3) uint8 RGB
    returns: (1, 1, 84, 84) float32 in [0,1]
    """

    # Fix negative strides / non-contiguous views
    if not obs_np.flags["C_CONTIGUOUS"] or any(s < 0 for s in obs_np.strides):
        obs_np = np.ascontiguousarray(obs_np)

    x = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    x = x.permute(0, 3, 1, 2) / 255.0

    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    x = 0.2989 * r + 0.5870 * g + 0.1140 * b

    x = F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)
    return x


class FrameStack4:
    """
    Maintains a 4-frame stack: (1,4,84,84)
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.frames = None

    def reset(self, obs_np: np.ndarray) -> torch.Tensor:
        f = preprocess_obs(obs_np, self.device)  # (1,1,84,84)
        self.frames = torch.cat([f, f, f, f], dim=1)  # (1,4,84,84)
        return self.frames

    def step(self, obs_np: np.ndarray) -> torch.Tensor:
        f = preprocess_obs(obs_np, self.device)  # (1,1,84,84)
        self.frames = torch.cat([self.frames[:, 1:], f], dim=1)  # shift + append
        return self.frames


# ----------------------------
# PPO Model: CNN Actor-Critic
# ----------------------------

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


# ----------------------------
# Rollout Buffer + GAE
# ----------------------------

@dataclass
class PPOHyperParams:
    total_timesteps: int = 3_000_000
    rollout_steps: int = 2048          # steps per update
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.1
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 2.5e-4
    update_epochs: int = 4
    minibatch_size: int = 256
    target_kl: float = 0.02           # early stop if KL too large
    value_clip: bool = True


class RolloutBuffer:
    def __init__(self, steps: int, obs_shape, device: torch.device):
        self.steps = steps
        self.device = device

        self.obs = torch.zeros((steps,) + obs_shape, device=device)
        self.actions = torch.zeros((steps,), device=device, dtype=torch.long)
        self.logp = torch.zeros((steps,), device=device)
        self.rewards = torch.zeros((steps,), device=device)
        self.dones = torch.zeros((steps,), device=device)
        self.values = torch.zeros((steps,), device=device)

        self.advantages = torch.zeros((steps,), device=device)
        self.returns = torch.zeros((steps,), device=device)

        self.ptr = 0

    def add(self, obs, action, logp, reward, done, value):
        i = self.ptr
        self.obs[i].copy_(obs)
        self.actions[i] = action
        self.logp[i] = logp
        self.rewards[i] = reward
        self.dones[i] = done
        self.values[i] = value
        self.ptr += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float, lam: float):
        # last_value: scalar tensor
        adv = 0.0
        for t in reversed(range(self.steps)):
            nonterminal = 1.0 - self.dones[t]
            next_value = last_value if t == self.steps - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
            adv = delta + gamma * lam * nonterminal * adv
            self.advantages[t] = adv
        self.returns = self.advantages + self.values

    def get_batches(self, minibatch_size: int):
        idx = torch.randperm(self.steps, device=self.device)
        for start in range(0, self.steps, minibatch_size):
            mb = idx[start:start + minibatch_size]
            yield (
                self.obs[mb],
                self.actions[mb],
                self.logp[mb],
                self.advantages[mb],
                self.returns[mb],
                self.values[mb],
            )

    def reset(self):
        self.ptr = 0


# ----------------------------
# Training loop (single env)
# ----------------------------

def make_env(render: bool):
    env = gym_super_mario_bros.make(
        "SuperMarioBros-v0",
        render_mode="human" if render else None,
        apply_api_compatibility=True,
    )
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    return env


def train(render: bool = False, seed: int = 0):
    hp = PPOHyperParams()

    # Repro
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    env = make_env(render=render)

    n_actions = env.action_space.n
    model = ActorCriticCNN(n_actions).to(device)
    model.compile()
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr, eps=1e-5)

    stacker = FrameStack4(device=device)

    obs_np, info = env.reset()
    obs = stacker.reset(obs_np).squeeze(0)  # (4,84,84)

    buf = RolloutBuffer(
        steps=hp.rollout_steps,
        obs_shape=obs.shape,  # (4,84,84)
        device=device
    )

    global_step = 0
    start_time = time.time()

    episode_return = 0.0
    episode_len = 0
    ep_count = 0

    while global_step < hp.total_timesteps:
        # --- Collect rollout ---
        print(f"Running global step {global_step + 1}/{hp.total_timesteps}")
        model.eval()
        buf.reset()

        for _ in range(hp.rollout_steps):
            global_step += 1

            with torch.no_grad():
                action, logp, value = model.act(obs.unsqueeze(0))
            action_i = int(action.item())

            next_obs_np, reward, terminated, truncated, info = env.step(action_i)
            done = terminated or truncated

            episode_return += float(reward)
            episode_len += 1

            # Store
            buf.add(
                obs=obs,
                action=action,
                logp=logp,
                reward=torch.tensor(reward, device=device, dtype=torch.float32),
                done=torch.tensor(done, device=device, dtype=torch.float32),
                value=value,
            )

            if done:
                ep_count += 1
                if ep_count % 10 == 0:
                    fps = int(global_step / max(1e-6, (time.time() - start_time)))
                    x_pos = info.get("x_pos", "N/A")
                    t_left = info.get("time", "N/A")
                    print(
                        f"[step {global_step}] ep_return={episode_return:.2f} "
                        f"ep_len={episode_len} fps={fps} x_pos={x_pos} time={t_left}"
                    )

                next_obs_np, info = env.reset()
                obs = stacker.reset(next_obs_np).squeeze(0)
                episode_return = 0.0
                episode_len = 0
            else:
                obs = stacker.step(next_obs_np).squeeze(0)

            if global_step >= hp.total_timesteps:
                break

        # Bootstrap value for GAE
        model.eval()
        with torch.no_grad():
            _, last_v = model.forward(obs.unsqueeze(0))
            last_v = last_v.squeeze(0)

        buf.compute_gae(last_value=last_v, gamma=hp.gamma, lam=hp.gae_lambda)

        # Normalize advantages
        adv_mean = buf.advantages.mean()
        adv_std = buf.advantages.std(unbiased=False).clamp_min(1e-8)
        buf.advantages = (buf.advantages - adv_mean) / adv_std

        # --- PPO Update ---
        model.train()
        for epoch in range(hp.update_epochs):
            approx_kls = []

            for mb_obs, mb_act, mb_oldlogp, mb_adv, mb_ret, mb_oldv in buf.get_batches(hp.minibatch_size):
                newlogp, entropy, newv = model.evaluate_actions(mb_obs, mb_act)

                logratio = newlogp - mb_oldlogp
                ratio = logratio.exp()

                # Policy loss (clipped)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - hp.clip_coef, 1.0 + hp.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                if hp.value_clip:
                    v_clipped = mb_oldv + torch.clamp(newv - mb_oldv, -hp.clip_coef, hp.clip_coef)
                    v_loss1 = (newv - mb_ret).pow(2)
                    v_loss2 = (v_clipped - mb_ret).pow(2)
                    v_loss = 0.5 * torch.max(v_loss1, v_loss2).mean()
                else:
                    v_loss = 0.5 * (newv - mb_ret).pow(2).mean()

                ent_loss = entropy.mean()

                loss = pg_loss + hp.vf_coef * v_loss - hp.ent_coef * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm)
                optimizer.step()

                # Approx KL for early stopping
                with torch.no_grad():
                    approx_kl = (mb_oldlogp - newlogp).mean().clamp_min(0.0)
                    approx_kls.append(float(approx_kl.item()))

            mean_kl = float(np.mean(approx_kls)) if approx_kls else 0.0
            if mean_kl > hp.target_kl:
                # Early stop update epochs if policy moved too far
                break

        # Optional: save checkpoints occasionally
        if global_step % 200_000 < hp.rollout_steps:
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "global_step": global_step,
            }
            torch.save(ckpt, "ppo_mario_ckpt.pt")
            print(f"Saved checkpoint at step {global_step}")

    env.close()
    torch.save(model.state_dict(), "ppo_mario_policy.pt")
    print("Training complete. Saved: ppo_mario_policy.pt")


if __name__ == "__main__":
    # Set render=True to watch training (will be slower).
    train(render=False, seed=0)
