import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.actor_critic import ActorCriticCNN
from src.frame_stack import FrameStack4
from src.gym_env import make_env
from src.rollout_buffer import RolloutBuffer


@dataclass
class PPOHyperParams:
    total_timesteps: int = 3_000_000
    rollout_steps: int = 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.1
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 2.5e-4
    update_epochs: int = 4
    minibatch_size: int = 256
    target_kl: float = 0.02
    value_clip: bool = True
    intrinsic_bonus: float = 0.02
    checkpoint_freq: int = 200_000
    log_freq: int = 10  # episodes


class PPOTrainer:
    def __init__(self, hp: PPOHyperParams, render: bool = False, seed: int = 0):
        self.hp = hp
        self.render = render
        self.seed = seed

        # Will be initialized in setup
        self.device: torch.device = None
        self.env = None
        self.model: ActorCriticCNN = None
        self.optimizer: torch.optim.Adam = None
        self.stacker: FrameStack4 = None
        self.buffer: RolloutBuffer = None

        # Training state
        self.global_step = 0
        self.start_time = 0.0
        self.obs: torch.Tensor = None

        # Episode tracking
        self.episode_return = 0.0
        self.episode_len = 0
        self.episode_count = 0
        self.best_x_pos = 0

        # stuck window optimizer
        self.last_progress_step = 0
        self.last_x_pos = 0
        # ~2–3 seconds of real time depending on frame skip
        self.stuck_window = 150
        self.stuck_step_penalty = -0.5


    def _setup_seed(self) -> None:
        """Set random seeds for reproducibility."""
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def _setup_device(self) -> torch.device:
        """Select the best available device (MPS > CUDA > CPU)."""
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _setup_model(self, n_actions: int) -> ActorCriticCNN:
        """Initialize and optimize the actor-critic model."""
        model = ActorCriticCNN(n_actions).to(self.device)

        # Memory format optimization for GPU
        if self.device.type in ("mps", "cuda"):
            model = model.to(memory_format=torch.channels_last)

        model = torch.compile(model)
        return model

    def _setup_optimizer(self) -> torch.optim.Adam:
        """Create Adam optimizer with PPO-recommended settings."""
        return torch.optim.Adam(
            self.model.parameters(),
            lr=self.hp.lr,
            eps=1e-5,
        )

    def _setup_environment(self):
        """Initialize the Mario environment and frame stacker."""
        env = make_env(render=self.render)
        stacker = FrameStack4(device=self.device)
        return env, stacker

    def _setup_buffer(self, obs_shape: tuple) -> RolloutBuffer:
        """Create the rollout buffer for storing experiences."""
        return RolloutBuffer(
            steps=self.hp.rollout_steps,
            obs_shape=obs_shape,
            device=self.device,
        )

    def setup(self) -> None:
        """Initialize all training components."""
        self._setup_seed()
        self.device = self._setup_device()
        self.env, self.stacker = self._setup_environment()

        n_actions = self.env.action_space.n
        self.model = self._setup_model(n_actions)
        self.optimizer = self._setup_optimizer()

        # Initial environment reset
        obs_np, info = self.env.reset()
        self.obs = self.stacker.reset(obs_np).squeeze(0)
        self.best_x_pos = self._get_x_pos(info)

        self.buffer = self._setup_buffer(self.obs.shape)
        self.start_time = time.time()

    # -------------------------------------------------------------------------
    # Environment Interaction
    # -------------------------------------------------------------------------

    @staticmethod
    def _get_x_pos(info: dict[str, Any]) -> int:
        """Safely extract x_pos from environment info."""
        return int(info.get("x_pos", 0) or 0)

    def _compute_intrinsic_reward(self, ext_reward: float, info: dict[str, Any]) -> float:
        """Add exploration bonus for reaching new maximum x position."""
        reward = ext_reward
        x_pos = info.get("x_pos")

        if x_pos is not None:
            x_pos_i = int(x_pos)
            if x_pos_i > self.best_x_pos:
                self.best_x_pos = x_pos_i
                reward += self.hp.intrinsic_bonus

        return reward

    def _step_env(self, action: int):
        next_obs_np, ext_reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated

        done, ext_reward = self._detect_stuck_env(info, done, ext_reward)        
        reward = self._compute_intrinsic_reward(float(ext_reward), info)

        self.episode_return += float(ext_reward)
        self.episode_len += 1

        return next_obs_np, reward, done, info

    def _detect_stuck_env(self, info: dict, done: bool, ext_reward: float):
        x_pos = self._get_x_pos(info)

        if x_pos is not None:
            x_pos = int(x_pos)

            if x_pos > self.last_x_pos:
                self.last_x_pos = x_pos
                self.last_progress_step = self.global_step

            steps_since_progress = self.global_step - self.last_progress_step

            if steps_since_progress > self.stuck_window:
                done = True
                ext_reward -= self.stuck_step_penalty

        return done, ext_reward

    def _handle_episode_end(self, info: dict[str, Any]) -> None:
        """Log episode stats and reset for new episode."""
        self.episode_count += 1

        if self.episode_count % self.hp.log_freq == 0:
            self._log_episode(info)

        # Reset environment
        obs_np, info = self.env.reset()
        self.obs = self.stacker.reset(obs_np).squeeze(0)


        self.last_x_pos = self._get_x_pos(info)
        self.last_progress_step = self.global_step

        # Reset episode trackers
        self.episode_return = 0.0
        self.episode_len = 0
        self.best_x_pos = self._get_x_pos(info)

    def _log_episode(self, info: dict[str, Any]) -> None:
        """Print episode statistics."""
        elapsed = time.time() - self.start_time
        fps = int(self.global_step / max(1e-6, elapsed))
        x_pos = info.get("x_pos", "N/A")
        time_left = info.get("time", "N/A")

        print(
            f"[step {self.global_step}] ep_return(ext)={self.episode_return:.2f} "
            f"ep_len={self.episode_len} fps={fps} x_pos={x_pos} time={time_left} "
            f"best_x={self.best_x_pos}"
        )

    def collect_rollout(self) -> None:
        """Collect a full rollout of experiences into the buffer."""
        self.model.eval()
        self.buffer.reset()

        for _ in range(self.hp.rollout_steps):
            self.global_step += 1

            # Get action from policy
            with torch.no_grad():
                action, logp, value = self.model.act(self.obs.unsqueeze(0))
            action_i = int(action.item())

            # Step environment
            next_obs_np, reward, done, info = self._step_env(action_i)

            # Store transition
            self.buffer.add(
                obs=self.obs,
                action=action,
                logp=logp,
                reward=torch.tensor(reward, device=self.device, dtype=torch.float32),
                done=torch.tensor(done, device=self.device, dtype=torch.float32),
                value=value,
            )

            # Handle episode boundary
            if done:
                self._handle_episode_end(info)
            else:
                self.obs = self.stacker.step(next_obs_np).squeeze(0)

            if self.global_step >= self.hp.total_timesteps:
                break

    def compute_advantages(self) -> None:
        """Compute GAE advantages and normalize them."""
        # Bootstrap value estimate
        self.model.eval()
        with torch.no_grad():
            _, last_value = self.model.forward(self.obs.unsqueeze(0))
            last_value = last_value.squeeze(0)

        # Compute GAE
        self.buffer.compute_gae(
            last_value=last_value,
            gamma=self.hp.gamma,
            lam=self.hp.gae_lambda,
        )

        # Normalize advantages
        adv_mean = self.buffer.advantages.mean()
        adv_std = self.buffer.advantages.std(unbiased=False).clamp_min(1e-8)
        self.buffer.advantages = (self.buffer.advantages - adv_mean) / adv_std

    def _compute_policy_loss(
        self, advantages: torch.Tensor, ratio: torch.Tensor
    ) -> torch.Tensor:
        """Compute clipped surrogate policy loss."""
        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(
            ratio, 1.0 - self.hp.clip_coef, 1.0 + self.hp.clip_coef
        )
        return torch.max(pg_loss1, pg_loss2).mean()

    def _compute_value_loss(
        self,
        new_values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Compute value loss with optional clipping."""
        if self.hp.value_clip:
            v_clipped = old_values + torch.clamp(
                new_values - old_values, -self.hp.clip_coef, self.hp.clip_coef
            )
            v_loss1 = (new_values - returns).pow(2)
            v_loss2 = (v_clipped - returns).pow(2)
            return 0.5 * torch.max(v_loss1, v_loss2).mean()
        return 0.5 * (new_values - returns).pow(2).mean()

    def _update_minibatch(
        self,
        mb_obs: torch.Tensor,
        mb_actions: torch.Tensor,
        mb_old_logp: torch.Tensor,
        mb_advantages: torch.Tensor,
        mb_returns: torch.Tensor,
        mb_old_values: torch.Tensor,
    ) -> float:
        """Perform one gradient update on a minibatch. Returns approx KL."""
        # Ensure consistent memory format
        if self.device.type in ("mps", "cuda"):
            mb_obs = mb_obs.contiguous(memory_format=torch.channels_last)

        # Forward pass
        new_logp, entropy, new_values = self.model.evaluate_actions(mb_obs, mb_actions)

        # Compute probability ratio
        log_ratio = new_logp - mb_old_logp
        ratio = log_ratio.exp()

        # Compute losses
        policy_loss = self._compute_policy_loss(mb_advantages, ratio)
        value_loss = self._compute_value_loss(new_values, mb_old_values, mb_returns)
        entropy_loss = entropy.mean()

        # Combined loss
        loss = policy_loss + self.hp.vf_coef * value_loss - self.hp.ent_coef * entropy_loss

        # Gradient step
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.hp.max_grad_norm)
        self.optimizer.step()

        # Compute approximate KL for early stopping
        with torch.no_grad():
            approx_kl = (mb_old_logp - new_logp).mean().clamp_min(0.0)
        return float(approx_kl.item())

    def update_policy(self) -> None:
        """Run PPO update epochs with early stopping on KL divergence."""
        self.model.train()

        for _ in range(self.hp.update_epochs):
            approx_kls = []

            for batch in self.buffer.get_batches(self.hp.minibatch_size):
                mb_obs, mb_act, mb_logp, mb_adv, mb_ret, mb_val = batch
                kl = self._update_minibatch(mb_obs, mb_act, mb_logp, mb_adv, mb_ret, mb_val)
                approx_kls.append(kl)

            # Early stopping if KL divergence too large
            mean_kl = float(np.mean(approx_kls)) if approx_kls else 0.0
            if mean_kl > self.hp.target_kl:
                break

    # -------------------------------------------------------------------------
    # Checkpointing
    # -------------------------------------------------------------------------

    def save_checkpoint(self, path: str = "ppo_mario_ckpt.pt") -> None:
        """Save model and optimizer state."""
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "device": self.device.type,
        }
        torch.save(checkpoint, path)
        print(f"Saved checkpoint at step {self.global_step}")

    def save_final_policy(self, path: str = "ppo_mario_policy.pt") -> None:
        """Save final trained policy weights."""
        torch.save(self.model.state_dict(), path)
        print(f"Training complete. Saved: {path}")

    def _should_checkpoint(self) -> bool:
        """Check if it's time to save a checkpoint."""
        return self.global_step % self.hp.checkpoint_freq < self.hp.rollout_steps

    # -------------------------------------------------------------------------
    # Main Training Loop
    # -------------------------------------------------------------------------

    def train(self) -> None:
        self.setup()

        while self.global_step < self.hp.total_timesteps:
            print(f"Global Step {self.global_step + 1}/{self.hp.total_timesteps}")

            # Collect experiences
            self.collect_rollout()

            # Prepare for update
            self.compute_advantages()

            # Update policy and value networks
            self.update_policy()

            # Periodic checkpoint
            if self._should_checkpoint():
                self.save_checkpoint()

        self.env.close()
        self.save_final_policy()

