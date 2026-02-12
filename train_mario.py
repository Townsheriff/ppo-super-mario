import argparse
import os

from dotenv import load_dotenv

from src.benchmark import TIMER
from src.gym_env import DEFAULT_GAME, available_games
from src.mlflow.tracker import PPOExperimentTracker
from src.mlflow.config import MLflowConfig
from src.trainers.ppo_async_trainer import (
  AsyncAMPPOTrainer,
  AsyncAMTPPOTrainer,
  AsyncPPOTrainer,
  AsyncTPPOTrainer,
)
from src.advantage_modulator import AdamHyperParams, AMHyperParams, DynAGHyperParams
from src.trainers.ppo_trainer import (
  AMPPOTrainer,
  AMTPPOTrainer,
  PPOHyperParams,
  PPOTrainer,
  TPPOTrainer,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--benchmark", action="store_true", help="Enable benchmarking")
  parser.add_argument("--steps", type=int, default=1_000_000, help="Total timesteps to train")
  parser.add_argument("--sync", dest="sync_mode", action="store_true", help="Disable async pipelined training")
  parser.add_argument("--no-mlflow", dest="use_mlflow", action="store_false", help="Disable MLflow tracking")
  parser.add_argument("--experiment", type=str, default="ppo-super-mario", help="MLflow experiment name")
  parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
  parser.add_argument("--tppo", action="store_true", help="Use TPPO instead of PPO")
  parser.add_argument("--amppo", action="store_true", help="Use AM-PPO advantage modulation")
  parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "dynag"], help="Optimizer to use")
  parser.add_argument(
    "--game",
    type=str,
    default=DEFAULT_GAME,
    choices=available_games(),
    help="Game to train on",
  )

  return parser.parse_args()


def train() -> None:
  load_dotenv()

  args = parse_args()
  am_hp = AMHyperParams(enabled=args.amppo)
  optimizer_hp = DynAGHyperParams() if args.optimizer == "dynag" else AdamHyperParams()
  hp = PPOHyperParams(
    total_timesteps=args.steps,
    am=am_hp,
    optimizer=optimizer_hp,
    game=args.game,
  )

  mlflow_config = MLflowConfig(
    experiment_name=args.experiment,
    run_name=args.run_name,
    tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
    log_metrics_interval=1,
    log_system_metrics=True,
    log_artifacts=True,
  )

  if args.use_mlflow:
    with PPOExperimentTracker(mlflow_config) as tracker:
      print(f"MLflow run URL: {tracker.run_url}")
      _run_training(args, hp, tracker)
  else:
    _run_training(args, hp, None)


def _run_training(args: argparse.Namespace, hp: PPOHyperParams, tracker) -> None:
  if args.amppo and args.tppo:
    trainer = AMTPPOTrainer(hp=hp, tracker=tracker) if args.sync_mode else AsyncAMTPPOTrainer(hp=hp, tracker=tracker)
  elif args.amppo:
    trainer = AMPPOTrainer(hp=hp, tracker=tracker) if args.sync_mode else AsyncAMPPOTrainer(hp=hp, tracker=tracker)
  elif args.tppo:
    trainer = TPPOTrainer(hp=hp, tracker=tracker) if args.sync_mode else AsyncTPPOTrainer(hp=hp, tracker=tracker)
  else:
    trainer = PPOTrainer(hp=hp, tracker=tracker) if args.sync_mode else AsyncPPOTrainer(hp=hp, tracker=tracker)
  trainer.setup()

  TIMER.configure(enabled=args.benchmark, device=trainer.device)

  trainer.train()
  TIMER.print_summary()


if __name__ == "__main__":
  train()
