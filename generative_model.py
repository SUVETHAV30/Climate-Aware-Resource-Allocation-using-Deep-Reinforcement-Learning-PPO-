import torch
import torch.nn as nn
import numpy as np
import re

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

class QuantizedLLMGenerativeModel:
    """Uses a local quantized LLM (Hugging Face Transformers) to suggest climate metrics.

    If transformer/quantized model loading fails, it falls back to random generation.
    """
    def __init__(self, profile='Standard', model_name_or_path=None, device=None):
        self.profile = profile
        self.time_of_day = 0
        self.is_extreme_weather = False
        self.extreme_weather_duration = 0

        self.model_name_or_path = model_name_or_path or "TheBloke/vicuna-7B-1.1-HF"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

        self._load_model()

    def _load_model(self):
        if not TRANSFORMERS_AVAILABLE:
            print("quantized model path disabled: transformers/bitsandbytes not installed. Using random fallback.")
            return

        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, use_fast=False)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
            self.model.eval()
            print(f"Loaded quantized model {self.model_name_or_path} on {self.device}.")
        except Exception as e:
            print(f"Failed to load quantized model ({e}), using random fallback.")
            self.model = None

    def _parse_numbers(self, text):
        parsed = {}
        keys = ["solar", "wind", "grid_carbon", "grid_price", "is_extreme_weather"]
        for key in keys:
            m = re.search(fr"{key}\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", text, re.IGNORECASE)
            if m:
                try:
                    parsed[key] = float(m.group(1))
                except ValueError:
                    parsed[key] = None
            else:
                parsed[key] = None
        return parsed

    def generate_state(self):
        # Advance time and extreme weather per the same internal clock as RandomGenerativeModel.
        self.time_of_day = (self.time_of_day + 1) % 24
        if not self.is_extreme_weather and np.random.random() < 0.02:
            self.is_extreme_weather = True
            self.extreme_weather_duration = np.random.randint(4, 12)
        if self.is_extreme_weather:
            self.extreme_weather_duration -= 1
            if self.extreme_weather_duration <= 0:
                self.is_extreme_weather = False

        if self.model is None or self.tokenizer is None:
            # Fallback direct simple pseudo generation, same as RandomGenerativeModel.
            from .generative_model import RandomGenerativeModel  # avoid circular at import
            return RandomGenerativeModel(profile=self.profile).generate_state()

        prompt = (
            f"Generate climate state for profile {self.profile}, hour {self.time_of_day}. "
            "Return values as solar=.., wind=.., grid_carbon=.., grid_price=.., is_extreme_weather=.."
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        try:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                top_p=0.92,
                temperature=0.75,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            output_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            parsed = self._parse_numbers(output_text)

            values = {
                'solar': float(np.clip(parsed.get('solar', 0.0) or 0.0, 0.0, 10.0)),
                'wind': float(np.clip(parsed.get('wind', 0.0) or 0.0, 0.0, 10.0)),
                'grid_carbon': float(np.clip(parsed.get('grid_carbon', 2.5) or 2.5, 0.0, 6.0)),
                'grid_price': float(np.clip(parsed.get('grid_price', 100.0) or 100.0, 10.0, 600.0)),
                'is_extreme_weather': float(1.0 if (parsed.get('is_extreme_weather', 0.0) or 0.0) >= 0.5 else 0.0)
            }
            return values
        except Exception as e:
            print(f"Quantized generation failed: {e}. Falling back to random state.")
            from .generative_model import RandomGenerativeModel
            return RandomGenerativeModel(profile=self.profile).generate_state()

    def get_forecast(self, steps=3):
        """Returns a deterministic forecast based on current trends/time."""
        # For simplicity, fallback to RandomGenerativeModel's forecast logic
        from .generative_model import RandomGenerativeModel
        temp_gen = RandomGenerativeModel(profile=self.profile)
        temp_gen.time_of_day = self.time_of_day
        temp_gen.is_extreme_weather = self.is_extreme_weather
        return temp_gen.get_forecast(steps=steps)


class SimpleVAE(nn.Module):
    """
    A simple Variational Autoencoder that can be trained on real climate data 
    and workload traces to generate synthetic scenarios.
    """
    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=2):
        super(SimpleVAE, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid() 
        )
        
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def decode(self, z):
        return self.decoder(z)
        
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class RandomGenerativeModel:
    """
    A simulation class wrapping the generative state process with advanced features.
    Simulates: Climate, Workload, Grid Cost, and Extreme Weather Events.
    Supports Multiple Profiles: 
    - 'Standard': Balanced solar and wind.
    - 'Solar City': High solar, low wind.
    - 'Windy Ridge': High wind, low solar.
    - 'Industrial Grid': High carbon grid, consistent power.
    """
    def __init__(self, profile='Standard'):
        self.time_of_day = 0 # 0 to 23
        self.is_extreme_weather = False
        self.extreme_weather_duration = 0
        self.profile = profile
        
    def generate_state(self):
        self.time_of_day = (self.time_of_day + 1) % 24
        
        # Check for Extreme Weather Events (e.g., storms that destroy solar/wind)
        if not self.is_extreme_weather and np.random.random() < 0.02: # 2% chance per hour
            self.is_extreme_weather = True
            self.extreme_weather_duration = np.random.randint(4, 12) # Lasts 4-12 hours
            
        if self.is_extreme_weather:
            self.extreme_weather_duration -= 1
            if self.extreme_weather_duration <= 0:
                self.is_extreme_weather = False
        
        # Solar logic based on profile
        solar_scale = 1.0
        if self.profile == 'Solar City': solar_scale = 1.6
        elif self.profile == 'Windy Ridge': solar_scale = 0.4
        elif self.profile == 'Industrial Grid': solar_scale = 0.2

        # Solar is high during day, 0 at night
        if 6 <= self.time_of_day <= 18 and not self.is_extreme_weather:
            base_solar = 10.0 * np.sin(np.pi * (self.time_of_day - 6) / 12) * solar_scale
        else:
            base_solar = 0.0
            
        noise_solar = np.random.normal(0, 1.0)
        solar = np.clip(base_solar + noise_solar, 0.0, 10.0 * solar_scale) if not self.is_extreme_weather else 0.0
        
        # Wind logic based on profile
        wind_mean = 5.0
        if self.profile == 'Windy Ridge': wind_mean = 8.5
        elif self.profile == 'Solar City': wind_mean = 2.0
        elif self.profile == 'Industrial Grid': wind_mean = 1.0

        wind = np.clip(np.random.normal(wind_mean, 2.0), 0.0, 10.0) if not self.is_extreme_weather else 0.0
        
        # Grid price and carbon intensity peak during evening (18-22)
        if 18 <= self.time_of_day <= 22:
            base_carbon = 4.0 if self.profile != 'Industrial Grid' else 5.5
            base_price = 150.0 # $150 per MWh during peak
        else:
            base_carbon = 2.0 if self.profile != 'Industrial Grid' else 3.5
            base_price = 50.0 # $50 per MWh off-peak
            
        # If there's extreme weather, grid price skyrockets due to scarcity
        if self.is_extreme_weather:
            base_price *= 3.0
            
        carbon = np.clip(base_carbon + np.random.normal(0, 0.5), 0.0, 6.0)
        grid_price = np.clip(base_price + np.random.normal(0, 10.0), 10.0, 600.0)
        
        return {
            'solar': float(solar),
            'wind': float(wind),
            'grid_carbon': float(carbon),
            'grid_price': float(grid_price),
            'is_extreme_weather': float(self.is_extreme_weather)
        }

    def get_forecast(self, steps=3):
        """
        Calculates a 'predicted' future state for the next N steps.
        This provides expected values (smooth curves) rather than the stochastic reality.
        """
        forecasts = []
        future_time = self.time_of_day
        
        solar_scale = 1.0
        if self.profile == 'Solar City': solar_scale = 1.6
        elif self.profile == 'Windy Ridge': solar_scale = 0.4
        elif self.profile == 'Industrial Grid': solar_scale = 0.2

        wind_mean = 5.0
        if self.profile == 'Windy Ridge': wind_mean = 8.5
        elif self.profile == 'Solar City': wind_mean = 2.0
        elif self.profile == 'Industrial Grid': wind_mean = 1.0

        for _ in range(steps):
            future_time = (future_time + 1) % 24
            
            # Future Solar (Expected)
            if 6 <= future_time <= 18 and not self.is_extreme_weather:
                f_solar = 10.0 * np.sin(np.pi * (future_time - 6) / 12) * solar_scale
            else:
                f_solar = 0.0
            
            # Future Wind (Expected)
            f_wind = wind_mean
            
            # Future Price (Expected)
            if 18 <= future_time <= 22:
                f_price = 150.0
            else:
                f_price = 50.0
            
            if self.is_extreme_weather:
                f_price *= 3.0
                f_solar = 0.0
                f_wind = 0.0
                
            forecasts.append({
                'solar': float(f_solar),
                'wind': float(f_wind),
                'grid_price': float(f_price)
            })
            
        return forecasts
        
    def generate_workload(self):
        # Generate new queue arrivals based on time of day (e.g. users online)
        if 9 <= self.time_of_day <= 17:
            arrival_rate = 15.0 # Working hours peak
        else:
            arrival_rate = 5.0 # Off hours low
            
        return float(np.random.poisson(arrival_rate))
