import torch


class RolloutBuffer:
    def __init__(self, steps: int, n_envs: int, obs_shape: tuple, device: torch.device):
        self.steps = steps
        self.n_envs = n_envs
        self.device = device
        self.total_size = steps * n_envs

        # Storage: (steps, n_envs, ...) for obs, (steps, n_envs) for scalars
        self.obs = torch.zeros((steps, n_envs) + obs_shape, device=device)
        self.actions = torch.zeros((steps, n_envs), device=device, dtype=torch.long)
        self.logp = torch.zeros((steps, n_envs), device=device)
        self.rewards = torch.zeros((steps, n_envs), device=device)
        self.dones = torch.zeros((steps, n_envs), device=device)
        self.values = torch.zeros((steps, n_envs), device=device)

        self.advantages = torch.zeros((steps, n_envs), device=device)
        self.returns = torch.zeros((steps, n_envs), device=device)

        self.ptr = 0

    def add(self, obs, action, logp, reward, done, value):
        """Add a batch of transitions for all environments."""
        i = self.ptr
        self.obs[i].copy_(obs)          # (n_envs, *obs_shape)
        self.actions[i] = action        # (n_envs,)
        self.logp[i] = logp             # (n_envs,)
        self.rewards[i] = reward        # (n_envs,)
        self.dones[i] = done            # (n_envs,)
        self.values[i] = value          # (n_envs,)
        self.ptr += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float, lam: float):
        """Compute GAE for all environments in parallel."""
        adv = torch.zeros(self.n_envs, device=self.device)
        for t in reversed(range(self.steps)):
            nonterminal = 1.0 - self.dones[t]  # (n_envs,)
            next_value = last_value if t == self.steps - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
            adv = delta + gamma * lam * nonterminal * adv
            self.advantages[t] = adv
        self.returns = self.advantages + self.values

    def get_batches(self, minibatch_size: int):
        """Yield minibatches by flattening (steps, n_envs) into single dimension."""
        # Flatten to (steps * n_envs, ...)
        obs_flat = self.obs.reshape((self.total_size,) + self.obs.shape[2:])
        actions_flat = self.actions.reshape(self.total_size)
        logp_flat = self.logp.reshape(self.total_size)
        advantages_flat = self.advantages.reshape(self.total_size)
        returns_flat = self.returns.reshape(self.total_size)
        values_flat = self.values.reshape(self.total_size)

        idx = torch.randperm(self.total_size, device=self.device)
        for start in range(0, self.total_size, minibatch_size):
            mb = idx[start:start + minibatch_size]
            yield (
                obs_flat[mb],
                actions_flat[mb],
                logp_flat[mb],
                advantages_flat[mb],
                returns_flat[mb],
                values_flat[mb],
            )

    def reset(self):
        self.ptr = 0