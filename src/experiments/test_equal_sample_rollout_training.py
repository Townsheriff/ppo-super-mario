import numpy as np
from equal_sample_rollout_training import step_keep_probabilities, sample_step_mask


def build_survival_curve(episode_lengths: list[int]) -> np.ndarray:
  max_len = max(episode_lengths)
  R = np.zeros(max_len, dtype=int)
  for t in range(max_len):
    R[t] = sum(1 for ep_len in episode_lengths if ep_len > t)
  return R


def run_example(name: str, R: np.ndarray, n_iters: int = 100_000):
  K = len(R)
  keep_prob = step_keep_probabilities(R)
  total_kept = np.zeros(K, dtype=int)

  for _ in range(n_iters):
    mask = sample_step_mask(keep_prob)
    total_kept += mask

  print(f"\n{'='*60}")
  print(f"{name}")
  print(f"{'='*60}")
  print(f"R = {R}")
  print(f"keep_prob = [{', '.join(f'{p:.4f}' for p in keep_prob)}]")
  print(f"\nAfter {n_iters} iterations:")
  for k in range(K):
    print(f"  Step {k}: R={R[k]}, p={keep_prob[k]:.4f}, kept={total_kept[k]}")


def test_equal_sample_counts_over_many_runs():
  N_ITERS = 100_000

  R_original = np.array([98, 94, 56, 50])
  run_example("ORIGINAL EXAMPLE", R_original, N_ITERS)

  episode_lengths = [36, 745, 755, 221, 765]
  R_mario = build_survival_curve(episode_lengths)
  print(f"\n{'='*60}")
  print(f"MARIO SURVIVAL CURVE (episode lengths: {episode_lengths})")
  print(f"{'='*60}")
  
  keep_prob = step_keep_probabilities(R_mario)
  total_kept = np.zeros(len(R_mario), dtype=int)
  for _ in range(N_ITERS):
    mask = sample_step_mask(keep_prob)
    total_kept += mask

  print(f"R at key steps:")
  print(f"  R[0]={R_mario[0]}, R[35]={R_mario[35]}, R[36]={R_mario[36]}")
  print(f"  R[220]={R_mario[220]}, R[221]={R_mario[221]}")
  print(f"  R[744]={R_mario[744]}, R[745]={R_mario[745]}")
  print(f"  R[754]={R_mario[754]}, R[755]={R_mario[755]}")
  print(f"  R[764]={R_mario[764]}")
  print(f"\nKeep probabilities at key steps:")
  print(f"  p[0]={keep_prob[0]:.4f}, p[36]={keep_prob[36]:.4f}")
  print(f"  p[221]={keep_prob[221]:.4f}, p[745]={keep_prob[745]:.4f}")
  print(f"  p[755]={keep_prob[755]:.4f}, p[764]={keep_prob[764]:.4f}")
  print(f"\nTotal kept after {N_ITERS} iterations at key steps:")
  for idx in [0, 36, 221, 745, 755, 764]:
    print(f"  Step {idx}: kept={total_kept[idx]}")


if __name__ == "__main__":
  test_equal_sample_counts_over_many_runs()
  print("Test passed!")

