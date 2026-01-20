from pathlib import Path

import imageio
import numpy as np


class VideoRecorder:
  def __init__(self, env, output_dir: str, fps: int = 30):
    self.env = env
    self.output_dir = Path(output_dir)
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self.fps = fps
    self.frames: list[np.ndarray] = []
    self._base_env = self._get_base_env(env)

  def _get_base_env(self, env):
    current = env
    while hasattr(current, 'env'):
      current = current.env
    return current

  def capture(self):
    self.frames.append(self._base_env.screen.copy())

  def save(self, filename: str):
    if not self.frames:
      return
    path = self.output_dir / filename
    imageio.mimsave(path, self.frames, fps=self.fps)
    print(f"  Saved video: {path}")

  def reset(self):
    self.frames = []

