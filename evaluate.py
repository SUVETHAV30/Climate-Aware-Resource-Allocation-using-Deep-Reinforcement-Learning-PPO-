import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from env import ClimateAwareResourceEnv
from generative_model import RandomGenerativeModel

def evaluate():
    print("Loading agent and environment for evaluation...")
    gen_model = RandomGenerativeModel()
    env = ClimateAwareResourceEnv(generative_model=gen_model, max_steps=400)
    
    try:
        model = PPO.load("models/ppo_advanced_agent")
    except Exception as e:
        print(f"Could not load model, ensure training was run first: {e}")
        return
        
    obs, info = env.reset()
    
    rewards = []
    carbon_emissions = []
    queue_sizes = []
    renewables = []
    grid_used = []
    revenues = []
    sold_to_grid = []
    
    for _ in range(400):
        # We test deterministically
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        rewards.append(reward)
        carbon_emissions.append(info['carbon_emission'])
        queue_sizes.append(info['queue_size'])
        renewables.append(info['renewable_used'])
        grid_used.append(info['grid_used'])
        revenues.append(info['revenue'])
        sold_to_grid.append(info['sold_to_grid'])
        
        if terminated or truncated:
            break
            
    print(f"Evaluation finished over {len(rewards)} steps.")
    print(f"Average Reward/Step: {np.mean(rewards):.2f}")
    print(f"Average Carbon Emission/Step: {np.mean(carbon_emissions):.2f}")
    print(f"Average Queue Size: {np.mean(queue_sizes):.2f}")
    print(f"Total Arbitrage Revenue: ${np.sum(revenues):.2f}")
    print(f"Total Energy Sold: {np.sum(sold_to_grid):.2f} units")
    
    # Render Plot metrics
    plt.figure(figsize=(10, 10))
    
    plt.subplot(4, 1, 1)
    plt.plot(queue_sizes, label="Workload Queue Size", color="blue")
    plt.legend()
    plt.ylabel("Tasks")
    plt.title("Agent Evaluation Sequence")
    
    plt.subplot(3, 1, 2)
    plt.plot(carbon_emissions, label="Carbon Emissions", color="red", linestyle="--")
    plt.legend()
    plt.ylabel("Carbon (units)")
    
    plt.subplot(4, 1, 3)
    plt.plot(renewables, label="Renewable Energy Used", color="green")
    plt.plot(grid_used, label="Grid Energy Used", color="orange", alpha=0.7)
    plt.legend()
    plt.ylabel("Power Allocated")
    
    plt.subplot(4, 1, 4)
    plt.plot(revenues, label="Hourly Revenue ($)", color="gold")
    plt.plot(sold_to_grid, label="Energy Exported", color="cyan", alpha=0.5)
    plt.legend()
    plt.ylabel("Value/Units")
    plt.xlabel("Simulation Steps (Hours)")
    
    plt.tight_layout()
    plt.savefig("evaluation_results.png")
    print("Saved evaluation plot to 'evaluation_results.png'.")

if __name__ == "__main__":
    evaluate()
