import argparse
import time
from pathlib import Path

import torch

from src.dqn_network import DQNNetwork, DoubleDQNNetwork
from src.gym_env import create_mario_env
from src.video_recorder import VideoRecorder


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Play Super Mario Bros with trained DQN model")
  parser.add_argument("--ckpt", type=str, required=True, help="Path to DQN checkpoint")
  parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to play")
  parser.add_argument("--record", type=str, help="Directory to save video recordings")
  parser.add_argument("--epsilon", type=float, default=0.0, help="Epsilon for epsilon-greedy (0 = greedy)")
  parser.add_argument("--render", action="store_true", help="Render the environment")

  return parser.parse_args()


def load_dqn_model(checkpoint_path: str, device: torch.device):
  checkpoint = torch.load(checkpoint_path, map_location=device)
  hp = checkpoint["hyperparams"]
  
  env = create_mario_env()
  n_actions = env.action_space.n
  
  if hp.use_double_dqn:
    network = DoubleDQNNetwork(n_actions).to(device)
    network.online_network.load_state_dict(checkpoint["model_state_dict"])
  else:
    network = DQNNetwork(n_actions).to(device)
    network.load_state_dict(checkpoint["model_state_dict"])
  
  network.eval()
  
  print(f"Loaded {'Double DQN' if hp.use_double_dqn else 'DQN'} model from {checkpoint_path}")
  print(f"Training step: {checkpoint['global_step']}")
  print(f"Best score during training: {checkpoint['best_score']}")
  
  return network, env


def play_episode(network, env, epsilon: float = 0.0, video_recorder=None) -> float:
  state, _ = env.reset()
  total_reward = 0.0
  step_count = 0
  
  while True:
    if video_recorder:
      video_recorder.capture_frame()
    
    state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(network.device if hasattr(network, 'device') else torch.device('cpu'))
    
    if epsilon > 0:
      action = network.act_epsilon_greedy(state_tensor, epsilon)
    else:
      action = network.act_greedy(state_tensor)
    
    state, reward, terminated, truncated, _ = env.step(action)
    total_reward += reward
    step_count += 1
    
    if terminated or truncated:
      break
  
  return total_reward


def main():
  args = parse_args()
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  
  network, env = load_dqn_model(args.ckpt, device)
  
  video_recorder = None
  if args.record:
    video_dir = Path(args.record)
    video_dir.mkdir(exist_ok=True)
    video_recorder = VideoRecorder(env, str(video_dir / "dqn_mario_play.mp4"))
  
  total_rewards = []
  
  print(f"\nPlaying {args.episodes} episodes...")
  print(f"Epsilon: {args.epsilon}")
  print("-" * 50)
  
  for episode in range(args.episodes):
    start_time = time.time()
    
    if video_recorder and episode == 0:
      video_recorder.start_recording()
    
    reward = play_episode(network, env, args.epsilon, video_recorder if episode == 0 else None)
    total_rewards.append(reward)
    
    elapsed = time.time() - start_time
    print(f"Episode {episode + 1:2d}: Reward = {reward:6.1f} | Time = {elapsed:5.1f}s")
    
    if video_recorder and episode == 0:
      video_recorder.stop_recording()
      print(f"Video saved to: {video_recorder.output_path}")
  
  print("-" * 50)
  print(f"Average reward: {sum(total_rewards) / len(total_rewards):.1f}")
  print(f"Best reward: {max(total_rewards):.1f}")
  print(f"Worst reward: {min(total_rewards):.1f}")
  
  env.close()


if __name__ == "__main__":
  main()