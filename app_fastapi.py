from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
import uvicorn
import asyncio
import os
import numpy as np
import pandas as pd
from pydantic import BaseModel
from typing import List, Optional
import json

from env import ClimateAwareResourceEnv
from generative_model import RandomGenerativeModel, QuantizedLLMGenerativeModel
from stable_baselines3 import PPO

app = FastAPI()

# Pydantic models for configuration
class SimulationConfig(BaseModel):
    profile: str = "Standard"
    weights: List[float] = [1.0, 0.5, 0.2, 0.1, 0.3, 0.5]
    speed_ms: int = 100
    model_backend: str = "random"
    quantized_model_path: Optional[str] = None

class SimulationState:
    def __init__(self):
        self.env = None
        self.model = None
        self.running = False
        self.obs = None
        self.last_info = {}
        self.history = {
            'step': [], 'queue': [], 'solar': [], 'wind': [], 
            'grid_price': [], 'carbon_footprint': [], 'battery': [],
            'solar_used': [], 'grid_used': [], 'battery_used': [],
            'costs': [], 'extreme_weather': [],
            'revenue': [], 'sold_to_grid': [], 'stability_bonus': [],
            'baseline_carbon': [], 'baseline_cost': []
        }
        self.config = SimulationConfig()
        self.connections: List[WebSocket] = []

    async def broadcast(self, data: dict):
        for connection in self.connections:
            try:
                await connection.send_json(data)
            except:
                self.connections.remove(connection)

    def load_model(self):
        try:
            base_path = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_path, "models", "ppo_advanced_agent.zip")
            if os.path.exists(model_path):
                self.model = PPO.load(model_path)
                return True
        except Exception as e:
            print(f"Error loading model: {e}")
        return False

    def reset_env(self):
        if self.config.model_backend == 'quantized':
            gen_model = QuantizedLLMGenerativeModel(profile=self.config.profile, model_name_or_path=self.config.quantized_model_path)
        else:
            gen_model = RandomGenerativeModel(profile=self.config.profile)
        
        self.env = ClimateAwareResourceEnv(generative_model=gen_model, max_steps=400, reward_weights=self.config.weights)
        self.obs, _ = self.env.reset()
        self.history = {k: [] for k in self.history.keys()}
        self.running = False
        return self.obs

    def init(self):
        self.load_model()
        self.reset_env()

sim_state = SimulationState()
sim_state.init()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    sim_state.connections.append(websocket)
    try:
        # Send initial state
        if sim_state.obs is not None:
            await websocket.send_json({
                "type": "init",
                "obs": sim_state.obs.tolist(),
                "config": sim_state.config.dict()
            })
        while True:
            await asyncio.sleep(1) # Keep connection alive
    except WebSocketDisconnect:
        sim_state.connections.remove(websocket)

@app.post("/simulation/start")
async def start_sim():
    sim_state.running = True
    asyncio.create_task(simulation_loop())
    return {"status": "started"}

@app.post("/simulation/stop")
async def stop_sim():
    sim_state.running = False
    return {"status": "stopped"}

@app.post("/simulation/reset")
async def reset_sim():
    sim_state.running = False
    sim_state.reset_env()
    await sim_state.broadcast({
        "type": "reset",
        "obs": sim_state.obs.tolist()
    })
    return {"status": "reset"}

@app.post("/simulation/trigger-storm")
async def trigger_storm():
    if sim_state.env and hasattr(sim_state.env.generative_model, 'is_extreme_weather'):
        sim_state.env.generative_model.is_extreme_weather = True
        sim_state.env.generative_model.extreme_weather_duration = 5
        return {"status": "storm_triggered"}
    return {"status": "failed", "reason": "Environment not initialized"}

@app.post("/simulation/config")
async def update_config(config: SimulationConfig):
    sim_state.config = config
    sim_state.reset_env()
    return {"status": "config_updated"}

async def simulation_loop():
    while sim_state.running and sim_state.model:
        obs = sim_state.obs
        action, _ = sim_state.model.predict(obs, deterministic=True)
        new_obs, reward, terminated, truncated, info = sim_state.env.step(action)
        
        # Baseline calculations (matches Streamlit logic)
        grid_carbon_val = obs[3] 
        baseline_renewable = min(info['renewable_used'] + info['battery_charged'], info['queue_size'])
        baseline_grid = max(0.0, info['queue_size'] - baseline_renewable)
        baseline_carbon = baseline_grid * grid_carbon_val
        baseline_cost = baseline_grid * (info['price'] / 100.0)
        
        sim_state.obs = new_obs
        sim_state.last_info = info
        
        # Update history
        sim_state.history['step'].append(sim_state.env.current_step)
        sim_state.history['queue'].append(info['queue_size'])
        sim_state.history['carbon_footprint'].append(info['carbon_emission'])
        sim_state.history['battery'].append(sim_state.env.battery_level)
        sim_state.history['solar_used'].append(info['renewable_used'])
        sim_state.history['grid_used'].append(info['grid_used'])
        sim_state.history['battery_used'].append(info['battery_discharged'])
        sim_state.history['grid_price'].append(info['price'])
        sim_state.history['costs'].append(info['financial_cost'])
        sim_state.history['revenue'].append(info['revenue'])
        sim_state.history['sold_to_grid'].append(info['sold_to_grid'])
        sim_state.history['stability_bonus'].append(info['stabilization_bonus'])
        sim_state.history['baseline_carbon'].append(baseline_carbon)
        sim_state.history['baseline_cost'].append(baseline_cost)
        
        # Send update via WebSocket
        await sim_state.broadcast({
            "type": "update",
            "step": sim_state.env.current_step,
            "obs": new_obs.tolist(),
            "info": info,
            "reward": float(reward),
            "history_summary": {
                "total_carbon_avoided": sum(sim_state.history['baseline_carbon']) - sum(sim_state.history['carbon_footprint']),
                "total_revenue": sum(sim_state.history['revenue']),
                "total_stability": sum(sim_state.history['stability_bonus']),
                "baseline_carbon": sum(sim_state.history['baseline_carbon'])
            }
        })
        
        if terminated or truncated:
            sim_state.running = False
            await sim_state.broadcast({"type": "terminated"})
            break
            
        await asyncio.sleep(sim_state.config.speed_ms / 1000.0)

# Serve Frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
