from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from src.actor_critic import ActorCriticCNN
from src.frame_stack import FrameStack4
from src.gym_env import make_env, make_vec_env
from src.rollout_buffer import RolloutBuffer

if TYPE_CHECKING:
    from jaxtyping import Float, Int64
    from torch import Tensor


@dataclass
class PPOHyperParams:
    total_timesteps: int = 3_000_000
    n_envs: int = 8  # Number of parallel environments (8 is PPO paper default for Atari)
    rollout_steps: int = 256  # Steps per env per rollout (total batch = n_envs * rollout_steps)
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
        self.n_envs = hp.n_envs

        # Will be initialized in setup
        self.device: torch.device = None  # type: ignore[assignment]
        self.env = None
        self.model: ActorCriticCNN = None  # type: ignore[assignment]
        self.optimizer: torch.optim.Adam = None  # type: ignore[assignment]
        self.stacker: FrameStack4 = None  # type: ignore[assignment]
        self.buffer: RolloutBuffer = None  # type: ignore[assignment]

        # Training state
        self.global_step = 0
        self.start_time = 0.0
        self.obs: "Float[Tensor, 'n_envs 4 84 84']" = None  # type: ignore[assignment]

        # Per-environment episode tracking
        self.episode_returns: np.ndarray = None  # type: ignore[assignment]
        self.episode_lens: np.ndarray = None  # type: ignore[assignment]
        self.best_x_pos: np.ndarray = None  # type: ignore[assignment]
        self.episode_count = 0

        # Per-environment stuck detection
        self.last_progress_step: np.ndarray = None  # type: ignore[assignment]
        self.last_x_pos: np.ndarray = None  # type: ignore[assignment]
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
        if self.n_envs == 1:
            env = make_env(render=self.render)
        else:
            env = make_vec_env(n_envs=self.n_envs, render=self.render)
        stacker = FrameStack4(device=self.device, n_envs=self.n_envs)
        return env, stacker

    def _setup_buffer(self, obs_shape: tuple) -> RolloutBuffer:
        """Create the rollout buffer for storing experiences."""
        return RolloutBuffer(
            steps=self.hp.rollout_steps,
            n_envs=self.n_envs,
            obs_shape=obs_shape,
            device=self.device,
        )

    def setup(self) -> None:
        """Initialize all training components."""
        self._setup_seed()
        self.device = self._setup_device()
        self.env, self.stacker = self._setup_environment()

        # Get action space (handle both single and vectorized envs)
        if self.n_envs == 1:
            n_actions = self.env.action_space.n
        else:
            n_actions = self.env.single_action_space.n

        self.model = self._setup_model(n_actions)
        self.optimizer = self._setup_optimizer()

        # Initial environment reset
        obs_np, infos = self.env.reset()
        if self.n_envs == 1:
            # Wrap single env outputs to match vectorized format
            obs_np = obs_np[np.newaxis, ...]
            infos = [infos]
        else:
            # Convert vectorized env info dict to list of dicts
            infos = self._infos_to_list(infos)

        self.obs = self.stacker.reset(obs_np)  # (n_envs, 4, 84, 84)

        # Initialize per-environment tracking arrays
        self.episode_returns = np.zeros(self.n_envs, dtype=np.float32)
        self.episode_lens = np.zeros(self.n_envs, dtype=np.int32)
        self.best_x_pos = np.array([self._get_x_pos(info) for info in infos], dtype=np.int32)
        self.last_x_pos = self.best_x_pos.copy()
        self.last_progress_step = np.zeros(self.n_envs, dtype=np.int32)

        # Buffer uses single-env obs shape
        single_obs_shape = self.obs.shape[1:]  # (4, 84, 84)
        self.buffer = self._setup_buffer(single_obs_shape)
        self.start_time = time.time()

    # -------------------------------------------------------------------------
    # Environment Interaction
    # -------------------------------------------------------------------------

    @staticmethod
    def _get_x_pos(info: dict[str, Any]) -> int:
        """Safely extract x_pos from environment info."""
        return int(info.get("x_pos", 0) or 0)

    def _compute_intrinsic_rewards(self, ext_rewards: np.ndarray, infos: list) -> np.ndarray:
        """Add exploration bonus for reaching new maximum x position (vectorized)."""
        rewards = ext_rewards.copy()
        for i, info in enumerate(infos):
            x_pos = info.get("x_pos")
            if x_pos is not None:
                x_pos_i = int(x_pos)
                if x_pos_i > self.best_x_pos[i]:
                    self.best_x_pos[i] = x_pos_i
                    rewards[i] += self.hp.intrinsic_bonus
        return rewards

    def _infos_to_list(self, infos_dict: dict) -> list:
        """Convert vectorized env info dict to list of dicts."""
        # Vectorized envs return {"key": [val1, val2, ...], ...}
        # Convert to [{key: val1}, {key: val2}, ...]
        info_list = [{} for _ in range(self.n_envs)]
        for key, values in infos_dict.items():
            # Handle special keys that contain nested info dicts
            if key in ("final_info", "final_observation", "_final_info", "_final_observation"):
                for i, val in enumerate(values):
                    if val is not None:
                        info_list[i][key] = val
            else:
                for i, val in enumerate(values):
                    info_list[i][key] = val
        return info_list

    def _step_envs(self, actions: np.ndarray):
        """Step all environments with given actions (vectorized)."""
        if self.n_envs == 1:
            next_obs_np, ext_reward, terminated, truncated, info = self.env.step(actions[0])
            next_obs_np = next_obs_np[np.newaxis, ...]
            ext_rewards = np.array([ext_reward], dtype=np.float32)
            dones = np.array([terminated or truncated], dtype=bool)
            infos = [info]
        else:
            next_obs_np, ext_rewards, terminateds, truncateds, infos_dict = (self.env.step(actions))
            ext_rewards = ext_rewards.astype(np.float32)
            dones = terminateds | truncateds
            infos = self._infos_to_list(infos_dict)

        # Apply stuck detection
        dones, ext_rewards = self._detect_stuck_envs(infos, dones, ext_rewards)

        # Compute intrinsic rewards
        rewards = self._compute_intrinsic_rewards(ext_rewards, infos)

        # Update episode tracking
        self.episode_returns += ext_rewards
        self.episode_lens += 1

        return next_obs_np, rewards, dones, infos

    def _detect_stuck_envs(self, infos: list, dones: np.ndarray, ext_rewards: np.ndarray):
        """Detect stuck agents and force episode termination (vectorized)."""
        dones = dones.copy()
        ext_rewards = ext_rewards.copy()

        for i, info in enumerate(infos):
            x_pos = self._get_x_pos(info)
            if x_pos is not None:
                if x_pos > self.last_x_pos[i]:
                    self.last_x_pos[i] = x_pos
                    self.last_progress_step[i] = self.global_step

                steps_since_progress = self.global_step - self.last_progress_step[i]
                if steps_since_progress > self.stuck_window:
                    dones[i] = True
                    ext_rewards[i] -= self.stuck_step_penalty

        return dones, ext_rewards

    def _handle_episode_ends(self, dones: np.ndarray, infos: list, next_obs_np: np.ndarray) -> np.ndarray:
        """Handle episode endings for environments that are done (vectorized)."""
        for i in range(self.n_envs):
            if dones[i]:
                self.episode_count += 1

                if self.episode_count % self.hp.log_freq == 0:
                    self._log_episode(i, infos[i])

                if self.n_envs == 1:
                    # Single env: must manually reset env and frame stack
                    reset_obs_np, reset_info = self.env.reset()
                    next_obs_np[i] = reset_obs_np
                    self.stacker.reset_single(i, reset_obs_np)
                    reset_x_pos = self._get_x_pos(reset_info)
                else:
                    # Vectorized envs auto-reset, next_obs_np already contains reset obs
                    # Reset the frame stack for this env with the auto-reset observation
                    self.stacker.reset_single(i, next_obs_np[i])
                    # Get x_pos from final_info if available (vectorized env stores it there)
                    final_info = infos[i].get("final_info", infos[i])
                    reset_x_pos = 0 if infos[i].get("final_info") else self._get_x_pos(final_info)

                self.last_x_pos[i] = reset_x_pos
                self.last_progress_step[i] = self.global_step
                self.episode_returns[i] = 0.0
                self.episode_lens[i] = 0
                self.best_x_pos[i] = reset_x_pos

        return next_obs_np

    def _log_episode(self, env_idx: int, info: dict[str, Any]) -> None:
        """Print episode statistics."""
        elapsed = time.time() - self.start_time
        fps = int(self.global_step * self.n_envs / max(1e-6, elapsed))

        # Get final info from vectorized env if available
        final_info = info.get("final_info", info)
        x_pos = final_info.get("x_pos", "N/A")
        time_left = final_info.get("time", "N/A")

        print(
            f"[step {self.global_step}] ep_return(ext)={self.episode_returns[env_idx]:.2f} "
            f"ep_len={self.episode_lens[env_idx]} fps={fps} x_pos={x_pos} time={time_left} "
            f"best_x={self.best_x_pos[env_idx]}"
        )

    def collect_rollout(self) -> None:
        """Collect a full rollout of experiences into the buffer (vectorized)."""
        self.model.eval()
        self.buffer.reset()

        for _ in range(self.hp.rollout_steps):
            self.global_step += 1

            # Get actions from policy for all envs
            with torch.no_grad():
                actions, logps, values = self.model.act(self.obs)
            actions_np = actions.cpu().numpy()

            # Step all environments
            next_obs_np, rewards, dones, infos = self._step_envs(actions_np)

            # Store transitions for all envs
            self.buffer.add(
                obs=self.obs,
                action=actions,
                logp=logps,
                reward=torch.tensor(rewards, device=self.device, dtype=torch.float32),
                done=torch.tensor(dones, device=self.device, dtype=torch.float32),
                value=values,
            )

            # Handle episode endings and update observations
            if dones.any():
                next_obs_np = self._handle_episode_ends(dones, infos, next_obs_np)

            # Update observations for all envs
            self.obs = self.stacker.step(next_obs_np)

            if self.global_step >= self.hp.total_timesteps:
                break

    def compute_advantages(self) -> None:
        """Compute GAE advantages and normalize them (vectorized)."""
        # Bootstrap value estimate for all envs
        self.model.eval()
        with torch.no_grad():
            _, last_values = self.model.forward(self.obs)

        # Compute GAE
        self.buffer.compute_gae(
            last_value=last_values,
            gamma=self.hp.gamma,
            lam=self.hp.gae_lambda,
        )

        # Normalize advantages across all (steps * n_envs) experiences
        adv_mean = self.buffer.advantages.mean()
        adv_std = self.buffer.advantages.std(unbiased=False).clamp_min(1e-8)
        self.buffer.advantages = (self.buffer.advantages - adv_mean) / adv_std

    def _compute_policy_loss(
        self,
        advantages: "Float[Tensor, 'mb']",
        ratio: "Float[Tensor, 'mb']",
    ) -> "Float[Tensor, '']":
        """Compute clipped surrogate policy loss."""
        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(
            ratio, 1.0 - self.hp.clip_coef, 1.0 + self.hp.clip_coef
        )
        return torch.max(pg_loss1, pg_loss2).mean()

    def _compute_value_loss(
        self,
        new_values: "Float[Tensor, 'mb']",
        old_values: "Float[Tensor, 'mb']",
        returns: "Float[Tensor, 'mb']",
    ) -> "Float[Tensor, '']":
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
        mb_obs: "Float[Tensor, 'mb 4 84 84']",
        mb_actions: "Int64[Tensor, 'mb']",
        mb_old_logp: "Float[Tensor, 'mb']",
        mb_advantages: "Float[Tensor, 'mb']",
        mb_returns: "Float[Tensor, 'mb']",
        mb_old_values: "Float[Tensor, 'mb']",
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
        batch_size = self.hp.rollout_steps * self.n_envs
        return self.global_step % self.hp.checkpoint_freq < batch_size

    # -------------------------------------------------------------------------
    # Main Training Loop
    # -------------------------------------------------------------------------

    def train(self) -> None:
        self.setup()
        batch_size = self.hp.rollout_steps * self.n_envs
        print(f"Training with {self.n_envs} parallel environments, batch_size={batch_size}")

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
