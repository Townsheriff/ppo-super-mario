# play_checkpoint.py
import argparse
import numpy as np
import torch
import torch.nn as nn

from src.gym_env import make_env
from src.frame_stack import FrameStack4
from src.actor_critic import ActorCriticCNN


def load_weights(model: nn.Module, path: str, device: torch.device):
    obj = torch.load(path, map_location=device)
    # support either:
    # 1) pure state_dict
    # 2) checkpoint dict with {"model": state_dict, ...}
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    # Handle torch.compile() prefix - compiled models save with "_orig_mod." prefix
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ppo_mario_ckpt.pt", help="path to .pt file")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Prefer MPS on Apple Silicon
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    env = make_env(render=True)

    n_actions = env.action_space.n
    model = ActorCriticCNN(n_actions).to(device)
    model.eval()

    load_weights(model, args.ckpt, device)

    stacker = FrameStack4(device=device)

    for ep in range(1, args.episodes + 1):
        obs_np, info = env.reset()
        obs = stacker.reset(obs_np)  # (1,4,84,84)

        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            if args.mode == "greedy":
                action = model.act_greedy(obs)
            else:
                action = model.act_sample(obs)

            next_obs_np, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += float(reward)
            steps += 1

            if done:
                break

            obs = stacker.step(next_obs_np)

        x_pos = info.get("x_pos", "N/A")
        t_left = info.get("time", "N/A")
        print(f"Episode {ep}: reward={total_reward:.2f} steps={steps} x_pos={x_pos} time={t_left}")

    env.close()


if __name__ == "__main__":
    main()
