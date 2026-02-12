import gymnasium as gym
import gym_super_mario_bros
import numpy as np
import shimmy
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace

gym.register_envs(shimmy)

GAME_ENV_IDS: dict[str, str] = {
  "mario": "SuperMarioBros-v3",
  "mario2": "SuperMarioBros2-v3",
}

DEFAULT_GAME: str = "mario"


class GrayScaleResize(gym.ObservationWrapper):
  """Convert RGB to grayscale and resize to 84x84."""

  def __init__(self, env):
    super().__init__(env)
    self.observation_space = gym.spaces.Box(low=0, high=255, shape=(84, 84), dtype=np.uint8)

  def observation(self, obs):
    # RGB to grayscale using standard luminance weights
    gray = np.dot(obs[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
    # Resize using simple slicing (nearest neighbor) - fast and good enough
    # Original is 240x256, resize to 84x84
    h, w = gray.shape
    resized = gray[:: h // 84, :: w // 84][:84, :84]
    return resized


class FrameStack(gym.Wrapper):
  """Stack the last n frames as observation."""

  def __init__(self, env, n_frames: int = 4):
    super().__init__(env)
    self.n_frames = n_frames
    self.frames = np.zeros((n_frames, 84, 84), dtype=np.uint8)
    self.observation_space = gym.spaces.Box(
      low=0, high=255, shape=(n_frames, 84, 84), dtype=np.uint8
    )

  def reset(self, **kwargs):
    obs, info = self.env.reset(**kwargs)
    for i in range(self.n_frames):
      self.frames[i] = obs
    return self.frames.copy(), info

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    self.frames = np.roll(self.frames, shift=-1, axis=0)
    self.frames[-1] = obs
    return self.frames.copy(), reward, terminated, truncated, info


class ActionRepeat(gym.Wrapper):
  """Repeat each action for multiple frames to simulate holding buttons."""

  def __init__(self, env, repeat: int = 4):
    super().__init__(env)
    self.repeat = repeat

  def step(self, action):
    total_reward = 0.0
    for _ in range(self.repeat):
      obs, reward, terminated, truncated, info = self.env.step(action)
      total_reward += reward
      if terminated or truncated:
        break
    return obs, total_reward, terminated, truncated, info


class SingleLife(gym.Wrapper):
  def __init__(self, env):
    super().__init__(env)
    self._prev_lives = None

  def reset(self, **kwargs):
    obs, info = self.env.reset(**kwargs)
    self._prev_lives = info.get("life", None)
    return obs, info

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    lives = info.get("life", None)
    if self._prev_lives is not None and lives is not None and lives < self._prev_lives:
      terminated = True
      reward = -15
    self._prev_lives = lives
    return obs, reward, terminated, truncated, info


class StuckDetection(gym.Wrapper):
  def __init__(self, env, stuck_window: int = 150, stuck_penalty: float = 0.5):
    super().__init__(env)
    self.stuck_window = stuck_window
    self.stuck_penalty = stuck_penalty
    self._last_x_pos = 0
    self._last_stage = 0
    self._steps_since_progress = 0

  def reset(self, **kwargs):
    obs, info = self.env.reset(**kwargs)
    self._last_x_pos = info.get("x_pos", 0) or 0
    self._last_stage = info.get("stage")
    self._steps_since_progress = 0
    return obs, info

  def step(self, action):
    obs, reward, terminated, truncated, info = self.env.step(action)
    x_pos = info.get("x_pos", 0)
    stage = info.get("stage", 0)

    if self._last_stage != stage:
      self._last_stage = stage
      self._last_x_pos = x_pos
      self._steps_since_progress = 0

    if x_pos > self._last_x_pos:
      self._last_x_pos = x_pos
      self._steps_since_progress = 0
    else:
      self._steps_since_progress += 1

    if self._steps_since_progress > self.stuck_window:
      terminated = True
      reward -= self.stuck_penalty

    return obs, reward, terminated, truncated, info


def available_games() -> list[str]:
  return list(GAME_ENV_IDS.keys())


def game_env_id(game: str) -> str:
  env_id = GAME_ENV_IDS.get(game)
  if env_id is None:
    game_names = ", ".join(available_games())
    raise ValueError(f"Unsupported game '{game}'. Expected one of: {game_names}")
  return env_id


def make_env(render: bool = True, action_repeat: int = 4, game: str = DEFAULT_GAME):
  old_env = gym_super_mario_bros.make(game_env_id(game))
  old_env = JoypadSpace(old_env, COMPLEX_MOVEMENT)

  env = gym.make(
    "GymV21Environment-v0",
    env=old_env,
    render_mode="human" if render else None,
  )

  env = SingleLife(env)
  env = StuckDetection(env)
  env = ActionRepeat(env, repeat=action_repeat)
  env = GrayScaleResize(env)
  env = FrameStack(env, n_frames=4)
  return env


def make_env_fn(render: bool = False, action_repeat: int = 4, game: str = DEFAULT_GAME):
  """Return a callable that creates a new environment instance."""

  def _thunk():
    return make_env(render=render, action_repeat=action_repeat, game=game)

  return _thunk


def make_vec_env(
  n_envs: int,
  render: bool = False,
  action_repeat: int = 4,
  game: str = DEFAULT_GAME,
):
  """Create vectorized environments running in parallel subprocesses."""
  env_fns = [
    make_env_fn(
      render=render if i == 0 else False,
      action_repeat=action_repeat,
      game=game,
    )
    for i in range(n_envs)
  ]
  return gym.vector.AsyncVectorEnv(env_fns, context="fork")
