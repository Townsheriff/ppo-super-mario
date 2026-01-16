import torch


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