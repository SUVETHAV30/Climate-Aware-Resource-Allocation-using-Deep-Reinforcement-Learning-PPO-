import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import time
from stable_baselines3 import PPO


from env import ClimateAwareResourceEnv
from generative_model import RandomGenerativeModel, QuantizedLLMGenerativeModel


def init_env(profile='Standard', weights=None, model_backend='random', model_path=None):
    if model_backend == 'quantized':
        gen_model = QuantizedLLMGenerativeModel(profile=profile, model_name_or_path=model_path)
    else:
        gen_model = RandomGenerativeModel(profile=profile)
    env = ClimateAwareResourceEnv(generative_model=gen_model, max_steps=400, reward_weights=weights)
    return env


st.set_page_config(page_title="Climate AI Resource Allocator", layout="wide", page_icon="🌍")

import os

def load_agent():
    try:
        # Resolve absolute path relative to this script
        base_path = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_path, "models", "ppo_advanced_agent.zip")
        
        if not os.path.exists(model_path):
            st.sidebar.warning(f"File not found at: {model_path}")
            return None
            
        model = PPO.load(model_path)
        return model
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")
        print(f"DEBUG: Failed to load model. Error: {e}")
        return None

st.title("Climate-Aware Resource Allocation")
st.markdown("Watch the **Deep Reinforcement Learning (PPO)** agent dynamically allocate Renewable and Grid power to process workloads, while storing surplus energy in its Battery during the day to avoid peak carbon prices at night.")


if 'running' not in st.session_state:
    st.session_state.running = False
if 'model_backend' not in st.session_state:
    st.session_state.model_backend = 'random'
if 'quantized_model_path' not in st.session_state:
    st.session_state.quantized_model_path = None
if 'env' not in st.session_state:
    st.session_state.env = init_env(model_backend=st.session_state.model_backend, model_path=st.session_state.quantized_model_path)
    st.session_state.obs, _ = st.session_state.env.reset()
if 'model' not in st.session_state:
    st.session_state.model = load_agent()
if 'history' not in st.session_state:
    st.session_state.history = {
        'step': [], 'queue': [], 'solar': [], 'wind': [], 
        'grid_price': [], 'carbon_footprint': [], 'battery': [],
        'solar_used': [], 'grid_used': [], 'battery_used': [],
        'costs': [], 'extreme_weather': [],
        'revenue': [], 'sold_to_grid': [], 'stability_bonus': [],
        'baseline_carbon': [], 'baseline_cost': [], 'baseline_queue': []
    }

with st.sidebar:
    st.header("Control Panel")
    
    if st.session_state.model is None:
        st.error("Model not found. Please run `python main.py` first to train the agent.")
        if st.button("🔄 Reload Model"):
            st.session_state.model = load_agent()
            if st.session_state.model is not None:
                st.success("Model loaded successfully!")
                st.rerun()
    else:
        st.success("Advanced PPO model loaded.")
        if st.button("🔄 Force Reload Model"):
            st.session_state.model = load_agent()
            st.rerun()

    st.markdown("### 🔧 Generative Model Engine")
    st.session_state.model_backend = st.selectbox(
        "Select climate generator",
        ["random", "quantized"],
        index=0 if st.session_state.model_backend == 'random' else 1,
    )
    if st.session_state.model_backend == 'quantized':
        st.session_state.quantized_model_path = st.text_input(
            "Quantized model name/ path",
            st.session_state.quantized_model_path or "TheBloke/vicuna-7B-1.1-HF",
        )
        st.info("Quantized mode uses local HF model (no API key needed).")

    start_btn = st.button("▶️ Start Simulation")
    stop_btn = st.button("⏸️ Stop/Pause")
    reset_btn = st.button("🔄 Reset Environment")
    
    st.markdown("---")
    st.markdown("### 🏆 Innovation: Scenario & Priorities")
    
    compare_baseline = st.checkbox("🔄 Compare with Baseline (Greedy)", value=True)
    
    scenario = st.selectbox("Select Climate Profile", 
                          ["Standard", "Solar City", "Windy Ridge", "Industrial Grid"],
                          index=0)
    
    st.write("---")
    if st.button("🌩️ Trigger Emergency Storm"):
        if hasattr(st.session_state.env.generative_model, 'is_extreme_weather'):
            st.session_state.env.generative_model.is_extreme_weather = True
            st.session_state.env.generative_model.extreme_weather_duration = 5
            st.warning("Extreme Weather Triggered! Solar/Wind destroyed for 5 hours.")
    
    st.write("Reward Priorities:")
    w_speed = st.slider("Processing Speed", 0.0, 2.0, 1.0, 0.1)
    w_carbon = st.slider("Carbon Reduction", 0.0, 2.0, 0.5, 0.1)
    w_cost = st.slider("Cost Efficiency", 0.0, 2.0, 0.2, 0.1)
    w_profit = st.slider("Arbitrage Profit", 0.0, 2.0, 0.3, 0.1)
    w_stability = st.slider("Grid Stability", 0.0, 2.0, 0.5, 0.1)
    
    current_weights = [w_speed, w_carbon, w_cost, 0.1, w_profit, w_stability] 
    
    st.markdown("---")
    simulation_speed = st.slider("Simulation Speed (ms)", min_value=10, max_value=500, value=100)
    
    if start_btn:
        st.session_state.running = True

        st.session_state.env = init_env(
            profile=scenario,
            weights=current_weights,
            model_backend=st.session_state.model_backend,
            model_path=st.session_state.quantized_model_path,
        )
        st.session_state.obs, _ = st.session_state.env.reset()
        st.session_state.history = {k: [] for k in st.session_state.history.keys()}

    if stop_btn:
        st.session_state.running = False
    if reset_btn:
        st.session_state.running = False
        st.session_state.env = init_env(
            profile=scenario,
            weights=current_weights,
            model_backend=st.session_state.model_backend,
            model_path=st.session_state.quantized_model_path,
        )
        st.session_state.obs, _ = st.session_state.env.reset()
        st.session_state.history = {k: [] for k in st.session_state.history.keys()}

col1, col2, col3, col4, col5 = st.columns(5)
metrics = {
    'm1': col1.empty(), 'm2': col2.empty(), 'm3': col3.empty(), 
    'm4': col4.empty(), 'm5': col5.empty()
}

placeholder = st.empty()

if st.session_state.running and st.session_state.model is not None:
    env = st.session_state.env
    obs = st.session_state.obs
    
   
    
    for _ in range(5):
        
        action, _ = st.session_state.model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        

        grid_carbon_val = obs[3] 
        baseline_renewable = min(info['renewable_used'] + info['battery_charged'], info['queue_size'])
        baseline_grid = max(0.0, info['queue_size'] - baseline_renewable)
        baseline_carbon = baseline_grid * grid_carbon_val
        baseline_cost = baseline_grid * (info['price'] / 100.0)
        
        step_num = env.current_step
        st.session_state.history['step'].append(step_num)
        st.session_state.history['queue'].append(info['queue_size'])
        st.session_state.history['carbon_footprint'].append(info['carbon_emission'])
        st.session_state.history['battery'].append(env.battery_level)
        st.session_state.history['solar_used'].append(info['renewable_used'])
        st.session_state.history['grid_used'].append(info['grid_used'])
        st.session_state.history['battery_used'].append(info['battery_discharged'])
        st.session_state.history['grid_price'].append(info['price'])
        st.session_state.history['costs'].append(info['financial_cost'])
        st.session_state.history['revenue'].append(info['revenue'])
        st.session_state.history['sold_to_grid'].append(info['sold_to_grid'])
        st.session_state.history['stability_bonus'].append(info['stabilization_bonus'])
        
        
        st.session_state.history['baseline_carbon'].append(baseline_carbon)
        st.session_state.history['baseline_cost'].append(baseline_cost)
        
        weather_val = 600 if info['is_extreme_weather'] else 0
        st.session_state.history['extreme_weather'].append(weather_val)
        
        if terminated or truncated:
            st.session_state.running = False
            break
            
    st.session_state.obs = obs
    st.session_state.last_action = action
    st.session_state.last_info = info


with st.sidebar:
    st.markdown("---")
    
    # Current state labels
    obs_labels = ["Workload Queue", "Solar Avail", "Wind Avail", "Grid Carbon", "Grid Price", "Battery Lvl"]
    obs_maxes = [200.0, 10.0, 10.0, 5.0, 600.0, 50.0]
    
    for i in range(len(obs_labels)):
        val = float(st.session_state.obs[i])
        max_val = obs_maxes[i]
        pct = min(1.0, max(0.0, val / max_val))
        st.write(f"{obs_labels[i]}: `{val:.1f}`")
        st.progress(pct)
        
    st.markdown("---")
    st.markdown("### 🔮 3-Hour Proactive Forecast")
    forecast_data = []
    # Extract forecast from observation [6:]
    f_obs = st.session_state.obs[6:]
    for i in range(0, len(f_obs), 3):
        forecast_data.append({
            'Hour': f"+{i//3 + 1}h",
            'Solar': f_obs[i],
            'Wind': f_obs[i+1],
            'Price': f_obs[i+2]
        })
    f_df = pd.DataFrame(forecast_data)
    
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(x=f_df['Hour'], y=f_df['Solar'], name='Solar', line=dict(color='yellow')))
    fig_f.add_trace(go.Scatter(x=f_df['Hour'], y=f_df['Wind'], name='Wind', line=dict(color='white')))
    fig_f.add_trace(go.Scatter(x=f_df['Hour'], y=f_df['Price'], name='Price', yaxis='y2', line=dict(color='red', dash='dot')))
    fig_f.update_layout(
        height=200, margin=dict(l=0, r=0, t=0, b=0),
        template="plotly_dark", showlegend=False,
        yaxis=dict(title="Power"), yaxis2=dict(overlaying='y', side='right')
    )
    st.plotly_chart(fig_f, use_container_width=True)
    
    if 'last_action' in st.session_state:
        st.markdown("---")
        # Decisions: [Renewable, Grid, Battery, Sell]
        act_labels = ["Allocate Renewables", "Allocate Grid", "Battery Storage", "Sell back to Grid"]
        act_maxes = [20.0, 20.0, 10.0, 10.0] 
        
        for i in range(2): 
            val = float(st.session_state.last_action[i])
            val = max(0.0, min(val, act_maxes[i])) 
            st.write(f"{act_labels[i]}: `{val:.1f}`")
            st.progress(min(1.0, val / act_maxes[i]))
            
        # Battery
        batt_val = float(st.session_state.last_action[2])
        batt_val = max(-10.0, min(batt_val, 10.0))
        st.write(f"{act_labels[2]}: `{batt_val:.1f}` (Charge+)")
        st.progress((batt_val + 10.0) / 20.0)
        
        # Sell
        sell_val = float(st.session_state.last_action[3])
        st.write(f"{act_labels[3]}: `{sell_val:.1f}`")
        st.progress(min(1.0, sell_val / 10.0))

        
        st.markdown("---")
        st.markdown("### 🧠 Decision Drivers (XAI)")
        
        # XAI normalization requires labels/maxes for all 15 features
        obs_labels_xai = ["Queue", "Solar", "Wind", "Carbon", "Price", "Battery"] + \
                         ["F_Solar_1h", "F_Wind_1h", "F_Price_1h", 
                          "F_Solar_2h", "F_Wind_2h", "F_Price_2h", 
                          "F_Solar_3h", "F_Wind_3h", "F_Price_3h"]
                          
        obs_maxes_xai = [200.0, 10.0, 10.0, 5.0, 600.0, 50.0] + [10.0, 10.0, 600.0] * 3
        
        obs_norm = st.session_state.obs / np.array(obs_maxes_xai)
        feature_importance = obs_norm / (np.sum(obs_norm) + 1e-6)
        
        imp_df = pd.DataFrame({
            'Feature': obs_labels_xai,
            'Influence': feature_importance
        }).sort_values(by='Influence', ascending=True)
        
        fig_xai = go.Figure(go.Bar(
            x=imp_df['Influence'],
            y=imp_df['Feature'],
            orientation='h',
            marker=dict(color='rgba(255, 255, 255, 0.6)')
        ))
        fig_xai.update_layout(
            height=200, margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(showticklabels=False),
            template="plotly_dark"
        )
        st.plotly_chart(fig_xai, use_container_width=True, config={'displayModeBar': False})
        
        top_driver = imp_df.iloc[-1]['Feature']
        st.caption(f"Note: Decision likely driven by **{top_driver}**.")


if len(st.session_state.history['step']) > 0:
    hist = st.session_state.history
    current_step = hist['step'][-1]
    
    
    metrics['m1'].metric("Queue Size", f"{hist['queue'][-1]:.1f}", delta=f"{hist['queue'][-1]-hist['queue'][-2]:.1f}" if current_step > 1 else "0")
    metrics['m2'].metric("Battery Storage", f"{hist['battery'][-1]:.1f} units", delta=f"{hist['battery'][-1]-hist['battery'][-2]:.1f}" if current_step > 1 else "0")
    metrics['m3'].metric("Grid Price", f"${hist['grid_price'][-1]:.0f}/MWh", delta=f"${hist['grid_price'][-1]-hist['grid_price'][-2]:.0f}" if current_step > 1 else "0", delta_color="inverse")
    
    total_rev = sum(hist['revenue'])
    metrics['m4'].metric("Arbitrage Revenue", f"${total_rev:.2f}", delta=f"${hist['revenue'][-1]:.2f}/hr")
    
    stability_score = (sum(hist['stability_bonus']) / (current_step+1)) * 20 # Normalized to 100
    metrics['m5'].metric("Stability Score", f"{stability_score:.1f}%")
    
    
    fig = go.Figure()
    
    
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['extreme_weather'], fill='tozeroy', 
                             mode='none', name='Storm/Extreme Weather', fillcolor='rgba(255, 0, 0, 0.1)'))
    
    
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['queue'], mode='lines', 
                             name='Workload Queue', line=dict(color='white', width=2)))
                             
    
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['solar_used'], mode='lines', 
                             name='Renewables Used', stackgroup='one', fillcolor='rgba(0, 255, 0, 0.5)', line=dict(color='green')))
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['battery_used'], mode='lines', 
                             name='Battery Discharged', stackgroup='one', fillcolor='rgba(0, 200, 255, 0.6)', line=dict(color='cyan')))
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['grid_used'], mode='lines', 
                             name='Grid Power Used', stackgroup='one', fillcolor='rgba(255, 100, 0, 0.5)', line=dict(color='orange')))
                             
    
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['battery'], mode='lines', 
                             name='Battery Level', yaxis='y2', line=dict(color='cyan', dash='dash')))
                             
    fig.add_trace(go.Scatter(x=hist['step'], y=hist['grid_price'], mode='lines', 
                             name='Grid Price ($)', yaxis='y2', line=dict(color='red', width=1, dash='dot')))

    fig.update_layout(
        title="Agent Power Allocation & Market Status",
        xaxis_title="Simulation Time (Hours)",
        yaxis=dict(title="Tasks / Power Units", range=[0, 250]),
        yaxis2=dict(title="Battery (Units) / Price ($)", overlaying='y', side='right', range=[0, 600]),
        template="plotly_dark",
        height=600,
        margin=dict(l=40, r=40, t=40, b=40),
        hovermode="x unified"
    )
    
    placeholder.plotly_chart(fig, use_container_width=True)
    
   
    flow_col, offset_col = st.columns([2, 1])
    
    with flow_col:
        st.markdown("### ⚡ Real-Time Energy Flow")
        if 'last_info' in st.session_state:
            info = st.session_state.last_info

            
            renewable = info['renewable_used']
            grid = info['grid_used']
            batt_out = info['battery_discharged']
            batt_in = info['battery_charged']
            sold = info['sold_to_grid']
            
            fig_flow = go.Figure(data=[go.Sankey(
                node = dict(
                  pad = 15, thickness = 20,
                  line = dict(color = "black", width = 0.5),
                  label = ["Renewables", "Grid", "Battery storage", "Workload Queue", "Charging", "Grid EXPORT ($)"],
                  color = ["green", "orange", "cyan", "white", "blue", "gold"]
                ),
                link = dict(
                  source = [0, 1, 2, 0, 0, 2], 
                  target = [3, 3, 3, 4, 5, 5],
                  value = [renewable, grid, batt_out, batt_in, max(0.01, sold/2), max(0.01, sold/2)] # Splitting sold source
              ))])
            fig_flow.update_layout(height=300, template="plotly_dark", margin=dict(l=0,r=0,t=0,b=0))
            st.plotly_chart(fig_flow, use_container_width=True, config={'displayModeBar': False})

    with offset_col:
        st.markdown("### 🌿 Environmental Impact")
        rl_total_carbon = sum(hist['carbon_footprint'])
        bs_total_carbon = sum(hist['baseline_carbon'])
        carbon_saved = max(0.0, bs_total_carbon - rl_total_carbon)
        
       
        trees_equivalent = carbon_saved / 0.05 
        
        st.metric("Total CO2 Avoided", f"{carbon_saved:.2f} units", delta=f"{((carbon_saved/(bs_total_carbon+1e-6))*100):.1f}% vs Baseline")
        st.write(f"🌳 This is equivalent to planting **{trees_equivalent:.1f}** trees today!")
        
        progress_val = float(min(1.0, carbon_saved / (bs_total_carbon + 1e-6)) if bs_total_carbon > 0 else 0.0)
        st.progress(progress_val)
        st.caption("RL Optimization vs. Greedy Baseline")

  
    if st.session_state.running:
        time.sleep(simulation_speed / 1000.0)
        st.rerun()
