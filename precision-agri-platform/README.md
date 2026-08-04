# 🌾 AI-Driven Precision Agriculture Platform

An AI-powered precision agriculture platform that analyzes soil, weather, and
crop data to predict crop yield and crop health, with an interactive
**Streamlit** dashboard for real-time prediction and visualization. Model
training is designed for **Databricks** (PySpark feature engineering +
MLflow-tracked scikit-learn models), with a local runner included so the
whole pipeline works without a Databricks workspace too.

## ✨ Features

- **Synthetic data generator** for soil (pH, N-P-K, moisture, organic carbon),
  weather (temperature, rainfall, humidity, sunlight), and crop yield/health
  across 6 crop types and 5 regions.
- **Databricks training notebook** (`notebooks/databricks_training_notebook.py`)
  — PySpark feature engineering + MLflow-tracked RandomForest models,
  registered to the MLflow Model Registry.
- **Local training script** (`src/train_model.py`) — same modeling approach,
  runnable anywhere with plain scikit-learn for development/demo purposes.
- **Streamlit dashboard** (`app.py`) with three views:
  - **Overview** — pipeline architecture & summary metrics
  - **Explore Data** — interactive charts (yield distributions, correlation
    heatmap, moisture/rainfall vs. yield) with region/crop filters
  - **Predict** — real-time crop yield (regression) and crop health
    (classification) prediction from user-entered field conditions

## 🏗️ Architecture

```
Soil sensors ─┐
Weather API   ├─▶ Databricks (Delta Lake + Autoloader) ─▶ PySpark feature engineering
Yield records ┘                                              │
                                                               ▼
                                        scikit-learn models (RandomForest)
                                        tracked & registered via MLflow
                                                               │
                                                               ▼
                                        Streamlit dashboard (real-time inference)
```

## 📁 Project structure

```
precision-agri-platform/
├── app.py                              # Streamlit dashboard
├── requirements.txt
├── data/
│   └── generate_synthetic_data.py      # Synthetic soil/weather/crop dataset
├── notebooks/
│   └── databricks_training_notebook.py # Databricks source-format notebook
├── src/
│   ├── train_model.py                  # Local training (mirrors the notebook)
│   └── predict.py                      # Inference helper used by app.py
└── models/                             # Trained model artifacts (generated)
```

## 🚀 Getting started

```bash
# 1. Clone and set up an environment
git clone <your-repo-url>
cd precision-agri-platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate the dataset
python data/generate_synthetic_data.py

# 3. Train the models
python src/train_model.py

# 4. Launch the dashboard
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## ☁️ Running the training pipeline on Databricks

1. Import `notebooks/databricks_training_notebook.py` into your Databricks
   workspace (**Workspace → Import → File**).
2. Point `DELTA_TABLE` at your Delta table, or upload `agri_dataset.csv` to
   DBFS/a Unity Catalog Volume and update `CSV_FALLBACK`.
3. Attach to a cluster with `scikit-learn` and `mlflow` installed and run all
   cells. Models are logged to MLflow and registered in the Model Registry.
4. Export the trained pipelines (the notebook does this in the final cell)
   and copy them into `models/` for the Streamlit app to consume, or point
   `src/predict.py` at `mlflow.sklearn.load_model` for a live registry lookup.

## 🧠 Models

| Model | Type | Target | Algorithm |
|---|---|---|---|
| Yield regressor | Regression | `crop_yield_kg_per_ha` | RandomForestRegressor |
| Health classifier | Classification | `crop_health` (Poor / Moderate / Healthy) | RandomForestClassifier |

Both share a `ColumnTransformer` preprocessing pipeline (standard scaling for
numeric features, one-hot encoding for `region` and `crop_type`), so they can
be swapped for gradient-boosted trees or a neural net without changing the
serving code.

## 📌 Notes

- The dataset shipped by `generate_synthetic_data.py` is synthetic but built
  with realistic agronomic relationships (pH/moisture/nutrient optima,
  rainfall and temperature effects) so the models learn meaningful patterns.
- `data/agri_dataset.csv` and `models/*.pkl` are git-ignored by default to
  keep the repo lightweight — regenerate them with the two commands above
  after cloning.

## 📄 License

MIT — see [LICENSE](LICENSE).
