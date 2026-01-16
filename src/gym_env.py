import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


def make_env(render: bool):
    env = gym_super_mario_bros.make(
            id="SuperMarioBros-v3",
            render_mode="human" if render else None,
            apply_api_compatibility=True,
    )

    return JoypadSpace(env, SIMPLE_MOVEMENT)
