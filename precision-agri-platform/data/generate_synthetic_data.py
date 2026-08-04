"""
generate_synthetic_data.py

Generates a realistic synthetic dataset of soil, weather, and crop-yield
records for the AI-Driven Precision Agriculture Platform.

In a real deployment this script would be replaced by ingestion from:
  - Soil sensors (IoT / Databricks Autoloader streaming)
  - Weather APIs (e.g. OpenWeatherMap, NASA POWER)
  - Historical yield records from farm management systems

Run:
    python data/generate_synthetic_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_SAMPLES = 5000

CROPS = ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane", "Soybean"]
REGIONS = ["North", "South", "East", "West", "Central"]


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    crop = rng.choice(CROPS, size=n_samples)
    region = rng.choice(REGIONS, size=n_samples)

    # --- Soil features ---
    soil_ph = np.clip(rng.normal(6.5, 0.8, n_samples), 3.5, 9.5)
    soil_moisture = np.clip(rng.normal(35, 12, n_samples), 2, 100)          # %
    soil_nitrogen = np.clip(rng.normal(50, 20, n_samples), 0, 140)          # kg/ha
    soil_phosphorus = np.clip(rng.normal(40, 15, n_samples), 0, 120)        # kg/ha
    soil_potassium = np.clip(rng.normal(45, 18, n_samples), 0, 140)         # kg/ha
    soil_organic_carbon = np.clip(rng.normal(1.2, 0.4, n_samples), 0.1, 3)  # %

    # --- Weather features ---
    avg_temp_c = np.clip(rng.normal(26, 6, n_samples), 5, 45)
    rainfall_mm = np.clip(rng.gamma(2.0, 60, n_samples), 0, 500)
    humidity_pct = np.clip(rng.normal(60, 15, n_samples), 10, 100)
    sunlight_hours = np.clip(rng.normal(7, 1.8, n_samples), 1, 13)

    # --- Derived "true" yield signal with noise (kg per hectare) ---
    base = {
        "Wheat": 3200, "Rice": 4200, "Maize": 5200,
        "Cotton": 1800, "Sugarcane": 65000, "Soybean": 2600,
    }
    crop_base = np.array([base[c] for c in crop])

    ph_factor = 1 - np.abs(soil_ph - 6.5) / 6.5
    moisture_factor = 1 - np.abs(soil_moisture - 45) / 100
    nutrient_factor = (soil_nitrogen + soil_phosphorus + soil_potassium) / 300
    rain_factor = 1 - np.abs(rainfall_mm - 120) / 400
    temp_factor = 1 - np.abs(avg_temp_c - 25) / 40
    sun_factor = sunlight_hours / 10

    yield_multiplier = np.clip(
        0.35
        + 0.20 * ph_factor
        + 0.15 * moisture_factor
        + 0.15 * nutrient_factor
        + 0.10 * rain_factor
        + 0.10 * temp_factor
        + 0.10 * sun_factor,
        0.15,
        1.25,
    )

    noise = rng.normal(1.0, 0.08, n_samples)
    crop_yield_kg_per_ha = crop_base * yield_multiplier * noise

    # --- Crop health label (classification target) ---
    health_score = yield_multiplier * noise
    crop_health = pd.cut(
        health_score,
        bins=[-np.inf, 0.55, 0.80, np.inf],
        labels=["Poor", "Moderate", "Healthy"],
    )

    df = pd.DataFrame({
        "region": region,
        "crop_type": crop,
        "soil_ph": soil_ph.round(2),
        "soil_moisture_pct": soil_moisture.round(2),
        "soil_nitrogen_kg_ha": soil_nitrogen.round(2),
        "soil_phosphorus_kg_ha": soil_phosphorus.round(2),
        "soil_potassium_kg_ha": soil_potassium.round(2),
        "soil_organic_carbon_pct": soil_organic_carbon.round(2),
        "avg_temp_c": avg_temp_c.round(2),
        "rainfall_mm": rainfall_mm.round(2),
        "humidity_pct": humidity_pct.round(2),
        "sunlight_hours": sunlight_hours.round(2),
        "crop_yield_kg_per_ha": crop_yield_kg_per_ha.round(1),
        "crop_health": crop_health.astype(str),
    })
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = Path(__file__).parent / "agri_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} rows -> {out_path}")
    print(df.head())
