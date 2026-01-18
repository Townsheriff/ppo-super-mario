import argparse

from src.benchmark import TIMER
from src.ppo_trainer import PPOHyperParams, PPOTrainer


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--benchmark", action="store_true", help="Enable benchmarking")
  parser.add_argument("--steps", type=int, default=3_000_000, help="Total timesteps to train")
  return parser.parse_args()


def train() -> None:
  args = parse_args()

  hp = PPOHyperParams(total_timesteps=args.steps)
  trainer = PPOTrainer(hp=hp)
  trainer.setup()

  TIMER.configure(enabled=args.benchmark, device=trainer.device)

  trainer.train()
  TIMER.print_summary()


if __name__ == "__main__":
  train()
