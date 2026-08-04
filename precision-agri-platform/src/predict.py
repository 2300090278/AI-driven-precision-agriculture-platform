"""
predict.py

Small helper layer so the Streamlit app doesn't need to know model internals.
"""

from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


@lru_cache(maxsize=1)
def load_models():
    yield_model = joblib.load(MODELS_DIR / "crop_yield_regressor.pkl")
    health_model = joblib.load(MODELS_DIR / "crop_health_classifier.pkl")
    return yield_model, health_model


def engineer_features(row: dict) -> pd.DataFrame:
    row = dict(row)
    row["npk_index"] = (row["soil_nitrogen_kg_ha"] + row["soil_phosphorus_kg_ha"] + row["soil_potassium_kg_ha"]) / 3
    row["temp_humidity_index"] = row["avg_temp_c"] * row["humidity_pct"] / 100
    return pd.DataFrame([row])


def predict_yield_and_health(row: dict):
    """
    row: dict with keys region, crop_type, soil_ph, soil_moisture_pct,
    soil_nitrogen_kg_ha, soil_phosphorus_kg_ha, soil_potassium_kg_ha,
    soil_organic_carbon_pct, avg_temp_c, rainfall_mm, humidity_pct, sunlight_hours
    """
    yield_model, health_model = load_models()
    X = engineer_features(row)

    predicted_yield = float(yield_model.predict(X)[0])
    predicted_health = str(health_model.predict(X)[0])
    health_proba = dict(zip(health_model.classes_, health_model.predict_proba(X)[0].round(3)))

    return {
        "predicted_yield_kg_per_ha": round(predicted_yield, 1),
        "predicted_health": predicted_health,
        "health_probabilities": health_proba,
    }
