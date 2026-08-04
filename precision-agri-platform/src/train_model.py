"""
train_model.py

Local/offline equivalent of notebooks/databricks_training_notebook.py.
Trains a crop-yield regressor and a crop-health classifier on the synthetic
dataset and saves them for the Streamlit dashboard to load.

Run:
    python src/train_model.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "agri_dataset.csv"
MODELS_DIR = ROOT / "models"

NUMERIC_FEATURES = [
    "soil_ph", "soil_moisture_pct", "soil_nitrogen_kg_ha", "soil_phosphorus_kg_ha",
    "soil_potassium_kg_ha", "soil_organic_carbon_pct", "avg_temp_c", "rainfall_mm",
    "humidity_pct", "sunlight_hours", "npk_index", "temp_humidity_index",
]
CATEGORICAL_FEATURES = ["region", "crop_type"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["npk_index"] = (df["soil_nitrogen_kg_ha"] + df["soil_phosphorus_kg_ha"] + df["soil_potassium_kg_ha"]) / 3
    df["temp_humidity_index"] = df["avg_temp_c"] * df["humidity_pct"] / 100
    return df


def build_pipeline(estimator) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python data/generate_synthetic_data.py` first."
        )

    df = pd.read_csv(DATA_PATH)
    df = engineer_features(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_yield = df["crop_yield_kg_per_ha"]
    y_health = df["crop_health"]

    X_train, X_test, y_yield_train, y_yield_test, y_health_train, y_health_test = train_test_split(
        X, y_yield, y_health, test_size=0.2, random_state=42
    )

    print("Training crop yield regressor...")
    yield_model = build_pipeline(RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1))
    yield_model.fit(X_train, y_yield_train)
    preds = yield_model.predict(X_test)
    print(f"  MAE: {mean_absolute_error(y_yield_test, preds):.1f} kg/ha")
    print(f"  R2:  {r2_score(y_yield_test, preds):.3f}")

    print("Training crop health classifier...")
    health_model = build_pipeline(RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1))
    health_model.fit(X_train, y_health_train)
    preds = health_model.predict(X_test)
    print(f"  Accuracy: {accuracy_score(y_health_test, preds):.3f}")
    print(f"  F1 (weighted): {f1_score(y_health_test, preds, average='weighted'):.3f}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(yield_model, MODELS_DIR / "crop_yield_regressor.pkl")
    joblib.dump(health_model, MODELS_DIR / "crop_health_classifier.pkl")
    print(f"Saved models to {MODELS_DIR}")


if __name__ == "__main__":
    main()
