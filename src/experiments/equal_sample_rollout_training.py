import numpy as np

def step_keep_probabilities(reach_counts, eps=1e-12):
    """
    Compute per-step keep probabilities in [0,1] that downsample each step's
    reached samples to a common expected count.

    Parameters
    ----------
    reach_counts : array-like of shape (K,)
        R_k = number of runs (out of N) that reached step k.
        Example: [98, 94, 56, 50]
    eps : float
        Small value to avoid divide-by-zero.

    Returns
    -------
    keep_prob : np.ndarray of shape (K,)
        p_k in [0,1]. Select/keep step k with probability p_k.
    """
    R = np.asarray(reach_counts, dtype=float)
    return np.clip(R[-1] / (R + eps), 0.0, 1.0)


def sample_step_mask(keep_prob):
    """
    Turn keep probabilities into a 0/1 selection mask.

    Returns
    -------
    mask : np.ndarray of shape (K,), dtype=int
        1 means "select step k", 0 means "drop it".
    """
    rng = np.random.default_rng()
    p = np.asarray(keep_prob, dtype=float)
    u = rng.random(p.shape)
    return (u < p).astype(int)