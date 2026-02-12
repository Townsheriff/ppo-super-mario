import argparse

from src.gym_env import DEFAULT_GAME, available_games, make_env


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--game",
    type=str,
    default=DEFAULT_GAME,
    choices=available_games(),
    help="Game to play",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  env = make_env(render=True, game=args.game)

  print("Starting Super Mario Bros!")
  print(f"Action space: {env.action_space}")
  print(f"Observation space: {env.observation_space}")
  print("\nPress Ctrl+C to exit\n")

  _, info = env.reset()

  done = False
  total_reward = 0
  step_count = 0

  try:
    while True:
      action = env.action_space.sample()

      _, reward, terminated, truncated, info = env.step(action)
      done = terminated or truncated

      total_reward += reward
      step_count += 1

      if step_count % 100 == 0:
        print(
          f"Step: {step_count}, Total Reward: {total_reward:.2f}, "
          f"Position: x={info.get('x_pos', 'N/A')}, Time: {info.get('time', 'N/A')}"
        )

      if done:
        print(f"\nEpisode finished! Total reward: {total_reward:.2f}, Steps: {step_count}")
        print(f"Final position: x={info.get('x_pos', 'N/A')}")
        print("Starting new episode...\n")
        _, info = env.reset()
        total_reward = 0
        step_count = 0
  except KeyboardInterrupt:
    pass
  finally:
    env.close()


if __name__ == "__main__":
  main()
