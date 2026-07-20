import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from env import ClimateAwareResourceEnv
from generative_model import RandomGenerativeModel

def train_agent(total_timesteps=100000):
    print("Initialize Advanced generative model...")
    gen_model = RandomGenerativeModel()
    
    print("Setting up Advanced BESS-enabled environment...")
    env = ClimateAwareResourceEnv(generative_model=gen_model, max_steps=1000)
    env = Monitor(env) # Tensorboard/Monitor hook
    
    print("Validating environment...")
    check_env(env.unwrapped)
    
    print("Initializing PPO agent for Advanced Proactive Policy...")
    # Using a larger network to handle the forecasting logic
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], qf=[256, 256])) # SB3 PPO uses net_arch=[256, 256] by default for MlpPolicy
    # Actually for PPO it's usually net_arch=dict(pi=[...], vf=[...]) or just a list
    policy_kwargs = dict(net_arch=[256, 256, 128])
    
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tensorboard_logs/", policy_kwargs=policy_kwargs)
    
    # Increased timesteps for the more complex action space
    print(f"Starting proactive training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    
    print("Training finished. Saving advanced model...")
    os.makedirs('models', exist_ok=True)
    model.save("models/ppo_advanced_agent")
    print("Model saved successfully: 'models/ppo_advanced_agent.zip'")

if __name__ == "__main__":
    train_agent(total_timesteps=150000)
