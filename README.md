# Deep Reinforcement Learning for Climate-Aware Resource Allocation

This project uses Deep Reinforcement Learning (DRL) via Stable-Baselines3 (PPO) and a custom Gymnasium environment to allocate task resources efficiently while minimizing carbon emissions. Generative models (using a Mathematical Model representation of a VAE) generate realistic workload traces and climate (solar/wind) conditions.

## Project Structure
- `env.py`: Custom `ClimateAwareResourceEnv` (Gymnasium API).
- `generative_model.py`: Generative model simulation for climate and workload.
- `main.py`: Triggers PPO training for the DRL agent.
- `evaluate.py`: Generates simulation metrics and plots performance.

## Requirements
Ensure you have the required packages:
```bash
pip install -r requirements.txt
```

## Running the Implementation

1. **Train the RL Agent:**
   Run the main script to create the environment and train the PPO agent. The model will be saved in `models/ppo_climate_agent.zip`.
   ```bash
   python main.py
   ```

2. **Evaluate the Agent:**
   Run the evaluation script to test the trained model. This script simulates 400 steps of testing and saves a performance plot at `evaluation_results.png`.
   ```bash
   python evaluate.py
   ```
"# Climate-Aware-Resource-Allocation-using-Deep-Reinforcement-Learning-PPO-" 
