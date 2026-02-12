import argparse

import numpy as np
import torch
import torch.nn as nn

from src.actor_critic import ActorCriticCNN
from src.gym_env import DEFAULT_GAME, available_games, make_env
from src.video_recorder import VideoRecorder


def load_weights(model: nn.Module, path: str, device: torch.device):
  obj = torch.load(path, map_location=device)
  state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
  state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
  model.load_state_dict(state, strict=True)


def obs_to_tensor(obs_np: np.ndarray, device: torch.device) -> torch.Tensor:
  return torch.from_numpy(obs_np).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--ckpt", type=str, default="ppo_mario_ckpt_step_300032.pt", help="path to .pt file")
  ap.add_argument("--episodes", type=int, default=5)
  ap.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--record", type=str, default=None, help="folder to save videos")
  ap.add_argument(
    "--game",
    type=str,
    default=DEFAULT_GAME,
    choices=available_games(),
    help="Game to play",
  )
  args = ap.parse_args()

  np.random.seed(args.seed)
  torch.manual_seed(args.seed)

  if torch.backends.mps.is_available():
    device = torch.device("mps")
  elif torch.cuda.is_available():
    device = torch.device("cuda")
  else:
    device = torch.device("cpu")

  env = make_env(render=not args.record, game=args.game)
  recorder = VideoRecorder(env, args.record) if args.record else None

  n_actions = env.action_space.n
  model = ActorCriticCNN(n_actions).to(device)
  model.eval()

  load_weights(model, args.ckpt, device)

  for ep in range(1, args.episodes + 1):
    obs_np, info = env.reset()
    obs = obs_to_tensor(obs_np, device)

    if recorder:
      recorder.reset()
      recorder.capture()

    done = False
    total_reward = 0.0
    steps = 0

    while not done:
      action = model.act_greedy(obs) if args.mode == "greedy" else model.act_sample(obs)

      obs_np, reward, terminated, truncated, info = env.step(action)
      done = terminated or truncated

      if recorder:
        recorder.capture()

      total_reward += float(reward)
      steps += 1

      if done:
        break

      obs = obs_to_tensor(obs_np, device)

    x_pos = info.get("x_pos", "N/A")
    t_left = info.get("time", "N/A")
    stage = info.get("stage", "N/A")
    print(f"Episode {ep}: reward={total_reward:.2f} steps={steps} x_pos={x_pos} time={t_left} stage={stage}")

    if recorder:
      recorder.save(f"episode_{ep}.mp4")

  try:
    env.close()
  except ValueError:
    pass


if __name__ == "__main__":
  main()
