import gymnasium as gym
from gymnasium import spaces
import numpy as np

class ClimateAwareResourceEnv(gym.Env):
    """
    Advanced Custom Environment for Climate-Aware Task Allocation.
    Now includes a Battery Energy Storage System (BESS) and Market Price penalties.
    """
    metadata = {'render_modes': ['console']}

    def __init__(self, generative_model, max_steps=1000, reward_weights=None):
        super(ClimateAwareResourceEnv, self).__init__()
        self.generative_model = generative_model
        self.max_steps = max_steps
        self.current_step = 0
        
        # Default weights: [speed, carbon, cost, queue, profit, stability]
        self.reward_weights = reward_weights if reward_weights is not None else [1.0, 0.5, 0.2, 0.1, 0.3, 0.5]
        
        # New Feature: Battery Capacity (max 50 units)
        self.max_battery = 50.0
        self.battery_level = 0.0
        
        # State mapping: 
        # [queue_size, solar, wind, grid_carbon, grid_price, battery_level, 
        #  f_solar_1, f_wind_1, f_price_1, f_solar_2, f_wind_2, f_price_2, f_solar_3, f_wind_3, f_price_3]
        
        # We add 9 features (3 hours * 3 predicted metrics)
        low_obs = [0.0]*15
        high_obs = [200.0, 10.0, 10.0, 6.0, 600.0, self.max_battery] + [10.0, 10.0, 600.0]*3
        
        self.observation_space = spaces.Box(
            low=np.array(low_obs, dtype=np.float32),
            high=np.array(high_obs, dtype=np.float32),
            dtype=np.float32
        )
        
        # Action mapping: 
        # [renewables_to_queue, grid_to_queue, battery_action, sell_to_grid]
        # sell_to_grid limits: [0.0 to 10.0 units]
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, -10.0, 0.0], dtype=np.float32),
            high=np.array([20.0, 20.0, 10.0, 10.0], dtype=np.float32),
            dtype=np.float32
        )
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
            
        self.current_step = 0
        self.queue_size = np.random.uniform(10.0, 50.0)
        self.battery_level = 0.0
        
        climate_state = self.generative_model.generate_state()
        self.solar_power = climate_state['solar']
        self.wind_power = climate_state['wind']
        self.grid_carbon = climate_state['grid_carbon']
        self.grid_price = climate_state['grid_price']
        
        forecast = self.generative_model.get_forecast(steps=3)
        self.forecast_obs = []
        for f in forecast:
            self.forecast_obs.extend([f['solar'], f['wind'], f['grid_price']])
            
        observation = np.array([self.queue_size, self.solar_power, self.wind_power, 
                               self.grid_carbon, self.grid_price, self.battery_level] + self.forecast_obs, dtype=np.float32)
        info = {}
        return observation, info

    def step(self, action):
        self.current_step += 1
        
        renewable_action = np.clip(action[0], 0.0, 20.0)
        grid_action = np.clip(action[1], 0.0, 20.0)
        battery_action = np.clip(action[2], -10.0, 10.0) 
        sell_to_grid_action = np.clip(action[3], 0.0, 10.0)
        
        available_renewable = self.solar_power + self.wind_power
        
        # 1. Process Battery actions
        actual_charge = 0.0
        actual_discharge = 0.0
        
        if battery_action > 0: # Charge from renewables
            space_left = self.max_battery - self.battery_level
            charge_attempt = min(battery_action, available_renewable)
            actual_charge = min(charge_attempt, space_left)
            self.battery_level += actual_charge
            available_renewable -= actual_charge 
            
        elif battery_action < 0: # Discharge to queue
            discharge_attempt = abs(battery_action)
            actual_discharge = min(discharge_attempt, self.battery_level)
            self.battery_level -= actual_discharge
            
        # 2. Process Queue Allocation
        actual_renewable_used = min(renewable_action, available_renewable)
        actual_grid_used = grid_action
        
        # Total power allocated to process tasks
        power_for_tasks = actual_renewable_used + actual_grid_used + actual_discharge
        tasks_processed = min(power_for_tasks, self.queue_size)
        
        # Scale back grid usage if we over-allocated compared to queue size
        if power_for_tasks > self.queue_size:
            overage = power_for_tasks - self.queue_size
            # Cut grid first
            grid_reduction = min(actual_grid_used, overage)
            actual_grid_used -= grid_reduction
            overage -= grid_reduction
            
            # If still over, cut discharge (return to battery)
            if overage > 0.0:
                  returned_to_battery = min(actual_discharge, overage)
                  self.battery_level += returned_to_battery
                  actual_discharge -= returned_to_battery
                  overage -= returned_to_battery
            
            # If still over, cut renewables (return to available pool for selling)
            if overage > 0.0:
                renewable_reduction = min(actual_renewable_used, overage)
                actual_renewable_used -= renewable_reduction
                # available_renewable remains reduced by actual_renewable_used already
            
            tasks_processed = self.queue_size
            
        self.queue_size -= tasks_processed
        available_renewable -= actual_renewable_used # Actually deduct what was used
        
        # 3. Process Sell-to-Grid (Arbitrage of SURPLUS)
        actual_sold = 0.0
        if sell_to_grid_action > 0:
            potential_sell = min(sell_to_grid_action, available_renewable + self.battery_level)
            
            # Deduct from renewable pool first
            from_renewable = min(potential_sell, available_renewable)
            available_renewable -= from_renewable
            remaining_to_sell = potential_sell - from_renewable
            
            # Then from battery
            from_battery = min(remaining_to_sell, self.battery_level)
            self.battery_level -= from_battery
            
            actual_sold = from_renewable + from_battery
        
        # New workload generation
        new_workload = self.generative_model.generate_workload()
        self.queue_size += new_workload
        self.queue_size = min(max(self.queue_size, 0.0), 200.0)
        
        # 4. Multi-Objective Reward scaling
        carbon_emitted = actual_grid_used * self.grid_carbon
        financial_cost = actual_grid_used * (self.grid_price / 100.0) 
        revenue = actual_sold * (self.grid_price / 100.0)
        
        # Stabilization Bonus: Reward for NOT using grid when prices are high (Demand Response)
        stabilization_bonus = 0.0
        if self.grid_price > 120.0 and actual_grid_used < 1.0:
            stabilization_bonus = 5.0 # Bonus for grid support
        
        queue_penalty = self.queue_size
        
        # Weighted Reward Formula
        w_speed, w_carbon, w_cost, w_queue, w_profit, w_stability = self.reward_weights
        reward = float(
            (w_speed * tasks_processed) - 
            (w_carbon * carbon_emitted) - 
            (w_cost * financial_cost) - 
            (w_queue * queue_penalty) +
            (w_profit * revenue) +
            (w_stability * stabilization_bonus)
        )
        
        # 5. Next state representation
        climate_state = self.generative_model.generate_state()
        self.solar_power = climate_state['solar']
        self.wind_power = climate_state['wind']
        self.grid_carbon = climate_state['grid_carbon']
        self.grid_price = climate_state['grid_price']
        
        forecast = self.generative_model.get_forecast(steps=3)
        self.forecast_obs = []
        for f in forecast:
            self.forecast_obs.extend([f['solar'], f['wind'], f['grid_price']])
            
        observation = np.array([self.queue_size, self.solar_power, self.wind_power, 
                               self.grid_carbon, self.grid_price, self.battery_level] + self.forecast_obs, dtype=np.float32)
        
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        info = {
            'tasks_processed': tasks_processed,
            'grid_used': actual_grid_used,
            'renewable_used': actual_renewable_used,
            'battery_discharged': actual_discharge,
            'battery_charged': actual_charge,
            'sold_to_grid': actual_sold,
            'carbon_emission': carbon_emitted,
            'financial_cost': financial_cost,
            'revenue': revenue,
            'stabilization_bonus': stabilization_bonus,
            'queue_size': self.queue_size,
            'price': self.grid_price,
            'is_extreme_weather': climate_state['is_extreme_weather']
        }
        
        return observation, reward, terminated, truncated, info
