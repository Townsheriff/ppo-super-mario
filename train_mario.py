import argparse

from src.benchmark import TIMER
from src.trainers.ppo_trainer import PPOHyperParams, PPOTrainer
from src.trainers.ppo_async_trainer import AsyncPPOTrainer, PPOHyperParams, PPOTrainer


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--benchmark", action="store_true", help="Enable benchmarking")
  parser.add_argument("--steps", type=int, default=3_000_000, help="Total timesteps to train")
  parser.add_argument("--sync", dest="sync_mode", action="store_true", help="Disable async pipelined training")
  return parser.parse_args()


def train() -> None:
  args = parse_args()

  hp = PPOHyperParams(total_timesteps=args.steps)
  trainer = PPOTrainer(hp=hp) if args.sync_mode else AsyncPPOTrainer(hp=hp)
  trainer.setup()

  TIMER.configure(enabled=args.benchmark, device=trainer.device)

  trainer.train()
  TIMER.print_summary()


if __name__ == "__main__":
  train()
