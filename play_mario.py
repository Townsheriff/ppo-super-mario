import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace


def main():
    env = gym_super_mario_bros.make('SuperMarioBros-v0', render_mode='human', apply_api_compatibility=True)

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    
    print("Starting Super Mario Bros!")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    print("\nPress Ctrl+C to exit\n")
    
    obs, info = env.reset()
    
    done = False
    total_reward = 0
    step_count = 0
    
    try:
        while True:
            action = env.action_space.sample()
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            total_reward += reward
            step_count += 1
            
            if step_count % 100 == 0:
                print(f"Step: {step_count}, Total Reward: {total_reward:.2f}, "
                        f"Position: x={info.get('x_pos', 'N/A')}, Time: {info.get('time', 'N/A')}")
            
            if done:
                print(f"\nEpisode finished! Total reward: {total_reward:.2f}, Steps: {step_count}")
                print(f"Final position: x={info.get('x_pos', 'N/A')}")
                print("Starting new episode...\n")
                obs, info = env.reset()
                total_reward = 0
                step_count = 0
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
