# Databricks notebook source
# MAGIC %md
# MAGIC # AI-Driven Precision Agriculture — Model Training Pipeline
# MAGIC
# MAGIC This notebook is written in **Databricks source format** (`# COMMAND ----------`
# MAGIC cell markers) and is designed to be imported directly into a Databricks
# MAGIC workspace, or run as a Databricks Job on a job cluster.
# MAGIC
# MAGIC **Pipeline stages**
# MAGIC 1. Ingest soil / weather / crop data (Delta Lake table or CSV in DBFS/Volumes)
# MAGIC 2. Clean + feature-engineer with PySpark
# MAGIC 3. Train a regression model (crop yield) and a classification model (crop health)
# MAGIC    using scikit-learn, tracked with **MLflow**
# MAGIC 4. Register the best model to the **MLflow Model Registry**
# MAGIC 5. Export the model so the Streamlit app can load it for real-time inference

# COMMAND ----------

# MAGIC %pip install scikit-learn mlflow pandas numpy

# COMMAND ----------

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# COMMAND ----------

# MAGIC %md ## 1. Ingest data
# MAGIC In production this reads from a Delta table (e.g. `agri.bronze.sensor_readings`)
# MAGIC populated by a streaming Autoloader job. For local/demo runs it falls back to
# MAGIC the CSV produced by `data/generate_synthetic_data.py`.

# COMMAND ----------

DELTA_TABLE = "agri.silver.soil_weather_crop"
CSV_FALLBACK = "/dbfs/FileStore/agri_dataset.csv"  # or a Unity Catalog Volume path

try:
    sdf = spark.table(DELTA_TABLE)
    df = sdf.toPandas()
    print(f"Loaded {len(df):,} rows from Delta table {DELTA_TABLE}")
except Exception as e:
    print(f"Delta table not found ({e}); falling back to CSV at {CSV_FALLBACK}")
    df = pd.read_csv(CSV_FALLBACK)

df.head()

# COMMAND ----------

# MAGIC %md ## 2. Feature engineering (Spark)
# MAGIC Demonstrates a distributed cleaning step even though the demo dataset is small —
# MAGIC this is the pattern used for full-scale sensor data in production.

# COMMAND ----------

sdf = spark.createDataFrame(df)

sdf_clean = (
    sdf.dropna(subset=["soil_ph", "soil_moisture_pct", "crop_yield_kg_per_ha"])
    .withColumn("npk_index", (F.col("soil_nitrogen_kg_ha") + F.col("soil_phosphorus_kg_ha") + F.col("soil_potassium_kg_ha")) / 3)
    .withColumn("temp_humidity_index", F.col("avg_temp_c") * F.col("humidity_pct") / 100)
)

df_features = sdf_clean.toPandas()
df_features.head()

# COMMAND ----------

# MAGIC %md ## 3. Train / test split

# COMMAND ----------

NUMERIC_FEATURES = [
    "soil_ph", "soil_moisture_pct", "soil_nitrogen_kg_ha", "soil_phosphorus_kg_ha",
    "soil_potassium_kg_ha", "soil_organic_carbon_pct", "avg_temp_c", "rainfall_mm",
    "humidity_pct", "sunlight_hours", "npk_index", "temp_humidity_index",
]
CATEGORICAL_FEATURES = ["region", "crop_type"]

X = df_features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y_yield = df_features["crop_yield_kg_per_ha"]
y_health = df_features["crop_health"]

X_train, X_test, y_yield_train, y_yield_test, y_health_train, y_health_test = train_test_split(
    X, y_yield, y_health, test_size=0.2, random_state=42
)

# COMMAND ----------

# MAGIC %md ## 4. Build preprocessing + model pipelines

# COMMAND ----------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

yield_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)),
])

health_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)),
])

# COMMAND ----------

# MAGIC %md ## 5. Train + track with MLflow

# COMMAND ----------

mlflow.set_experiment("/Shared/precision-agriculture/crop-models")

with mlflow.start_run(run_name="yield_regressor") as run:
    yield_pipeline.fit(X_train, y_yield_train)
    preds = yield_pipeline.predict(X_test)

    mae = mean_absolute_error(y_yield_test, preds)
    r2 = r2_score(y_yield_test, preds)

    mlflow.log_params({"n_estimators": 300, "max_depth": 12})
    mlflow.log_metrics({"mae": mae, "r2": r2})
    mlflow.sklearn.log_model(yield_pipeline, "yield_model", registered_model_name="crop_yield_regressor")

    print(f"Yield model — MAE: {mae:.1f} kg/ha | R2: {r2:.3f}")
    yield_run_id = run.info.run_id

with mlflow.start_run(run_name="health_classifier") as run:
    health_pipeline.fit(X_train, y_health_train)
    preds = health_pipeline.predict(X_test)

    acc = accuracy_score(y_health_test, preds)
    f1 = f1_score(y_health_test, preds, average="weighted")

    mlflow.log_params({"n_estimators": 300, "max_depth": 12})
    mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1})
    mlflow.sklearn.log_model(health_pipeline, "health_model", registered_model_name="crop_health_classifier")

    print(f"Health model — Accuracy: {acc:.3f} | F1: {f1:.3f}")
    health_run_id = run.info.run_id

# COMMAND ----------

# MAGIC %md ## 6. Export models for the Streamlit app
# MAGIC The dashboard loads these artifacts directly (via `mlflow.sklearn.load_model`
# MAGIC or a plain joblib dump) for real-time inference.

# COMMAND ----------

import joblib

joblib.dump(yield_pipeline, "/dbfs/FileStore/models/crop_yield_regressor.pkl")
joblib.dump(health_pipeline, "/dbfs/FileStore/models/crop_health_classifier.pkl")

print("Models exported to /dbfs/FileStore/models/")
print(f"MLflow run IDs — yield: {yield_run_id}, health: {health_run_id}")
