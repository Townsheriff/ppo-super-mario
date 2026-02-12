import argparse
import os

from dotenv import load_dotenv

from src.benchmark import TIMER
from src.mlflow.tracker import PPOExperimentTracker
from src.mlflow.config import MLflowConfig
from src.trainers.dqn_trainer import DQNTrainer, DQNHyperParams


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Train Super Mario Bros with DQN")
  parser.add_argument("--benchmark", action="store_true", help="Enable benchmarking")
  parser.add_argument("--steps", type=int, default=1_000_000, help="Total timesteps to train")
  parser.add_argument("--no-mlflow", dest="use_mlflow", action="store_false", help="Disable MLflow tracking")
  parser.add_argument("--experiment", type=str, default="dqn-super-mario", help="MLflow experiment name")
  parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
  parser.add_argument("--double-dqn", action="store_true", default=True, help="Use Double DQN")
  parser.add_argument("--no-double-dqn", dest="double_dqn", action="store_false", help="Disable Double DQN")
  parser.add_argument("--prioritized-replay", action="store_true", help="Use prioritized experience replay")
  parser.add_argument("--learning-rate", type=float, default=2.5e-4, help="Learning rate")
  parser.add_argument("--buffer-size", type=int, default=100_000, help="Replay buffer size")
  parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
  parser.add_argument("--epsilon-decay-steps", type=int, default=100_000, help="Epsilon decay steps")
  parser.add_argument("--target-update-freq", type=int, default=1000, help="Target network update frequency")
  parser.add_argument("--learning-starts", type=int, default=10_000, help="Steps before learning starts")
  parser.add_argument("--checkpoint", type=str, help="Path to checkpoint to resume from")

  return parser.parse_args()


def train() -> None:
  load_dotenv()

  args = parse_args()
  
  hp = DQNHyperParams(
    total_timesteps=args.steps,
    learning_rate=args.learning_rate,
    buffer_size=args.buffer_size,
    batch_size=args.batch_size,
    epsilon_decay_steps=args.epsilon_decay_steps,
    target_update_freq=args.target_update_freq,
    learning_starts=args.learning_starts,
    use_double_dqn=args.double_dqn,
    use_prioritized_replay=args.prioritized_replay,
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


def _run_training(args: argparse.Namespace, hp: DQNHyperParams, tracker) -> None:
  trainer = DQNTrainer(hp=hp, tracker=tracker)
  trainer.setup()

  if args.checkpoint:
    trainer.load_checkpoint(args.checkpoint)

  TIMER.configure(enabled=args.benchmark, device=trainer.device)

  trainer.train()
  TIMER.print_summary()


if __name__ == "__main__":
  train()