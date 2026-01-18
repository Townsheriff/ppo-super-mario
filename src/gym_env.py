import gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace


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


def make_env(render: bool = True, action_repeat: int = 4):
    env = gym_super_mario_bros.make(
            id="SuperMarioBros-v3",
            render_mode="human" if render else None,
            apply_api_compatibility=True,
    )
    env = JoypadSpace(env, COMPLEX_MOVEMENT)
    env = ActionRepeat(env, repeat=action_repeat)
    return env


def make_env_fn(render: bool = False, action_repeat: int = 4):
    """Return a callable that creates a new environment instance."""
    def _thunk():
        return make_env(render=render, action_repeat=action_repeat)
    return _thunk


def make_vec_env(n_envs: int, render: bool = False, action_repeat: int = 4):
    """Create vectorized environments running in parallel subprocesses."""
    env_fns = [make_env_fn(render=render if i == 0 else False, action_repeat=action_repeat)
               for i in range(n_envs)]
    return gym.vector.AsyncVectorEnv(env_fns)
