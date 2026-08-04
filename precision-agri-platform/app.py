"""
app.py — AI-Driven Precision Agriculture Platform
Interactive Streamlit dashboard for real-time crop yield / health prediction
and exploratory visualization of soil & weather data.

Run:
    streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from src.predict import predict_yield_and_health, load_models  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "agri_dataset.csv"
MODELS_DIR = ROOT / "models"

REGIONS = ["North", "South", "East", "West", "Central"]
CROPS = ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane", "Soybean"]

st.set_page_config(
    page_title="Precision Agriculture Platform",
    page_icon="🌾",
    layout="wide",
)

# ---------------------------------------------------------------- utilities

@st.cache_data
def load_dataset() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


def models_ready() -> bool:
    return (MODELS_DIR / "crop_yield_regressor.pkl").exists() and (
        MODELS_DIR / "crop_health_classifier.pkl"
    ).exists()


# ---------------------------------------------------------------- sidebar

st.sidebar.title("🌾 Precision Agriculture")
page = st.sidebar.radio("Navigate", ["Overview", "Explore Data", "Predict"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built with Databricks + scikit-learn for training, "
    "and Streamlit for real-time inference & visualization."
)

df = load_dataset()

if not models_ready():
    st.sidebar.warning(
        "⚠️ Models not found.\n\nRun:\n"
        "`python data/generate_synthetic_data.py`\n"
        "`python src/train_model.py`"
    )

# ---------------------------------------------------------------- Overview

if page == "Overview":
    st.title("AI-Driven Precision Agriculture Platform")
    st.markdown(
        "An end-to-end pipeline that analyzes **soil**, **weather**, and "
        "**crop** data to predict yield and crop health in real time."
    )

    col1, col2, col3, col4 = st.columns(4)
    if not df.empty:
        col1.metric("Records analyzed", f"{len(df):,}")
        col2.metric("Regions covered", df["region"].nunique())
        col3.metric("Crop types", df["crop_type"].nunique())
        col4.metric(
            "Avg. yield (kg/ha)",
            f"{df['crop_yield_kg_per_ha'].mean():,.0f}",
        )
    else:
        st.info("No dataset found yet — generate one from the sidebar instructions.")

    st.markdown("### Architecture")
    st.markdown(
        """
1. **Ingestion** — Soil sensor readings, weather API data, and historical
   yield records land in Databricks (Delta Lake, streamed via Autoloader).
2. **Feature engineering** — PySpark jobs clean and enrich the raw signals
   (NPK index, temperature-humidity index, etc.).
3. **Training** — scikit-learn RandomForest models (yield regression +
   crop-health classification), tracked and versioned with MLflow.
4. **Serving** — This Streamlit dashboard loads the trained models for
   real-time, on-demand prediction and exploratory visualization.
        """
    )

# ---------------------------------------------------------------- Explore

elif page == "Explore Data":
    st.title("📊 Explore Soil, Weather & Crop Data")

    if df.empty:
        st.warning("No dataset found. Run `python data/generate_synthetic_data.py` first.")
    else:
        c1, c2 = st.columns(2)
        region_filter = c1.multiselect("Region", REGIONS, default=REGIONS)
        crop_filter = c2.multiselect("Crop type", CROPS, default=CROPS)

        filtered = df[df["region"].isin(region_filter) & df["crop_type"].isin(crop_filter)]
        st.caption(f"Showing {len(filtered):,} of {len(df):,} records")

        col1, col2 = st.columns(2)

        with col1:
            fig = px.box(
                filtered, x="crop_type", y="crop_yield_kg_per_ha", color="crop_type",
                title="Yield distribution by crop",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.histogram(
                filtered, x="crop_health", color="crop_health",
                category_orders={"crop_health": ["Poor", "Moderate", "Healthy"]},
                title="Crop health distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)

        with col3:
            fig = px.scatter(
                filtered, x="soil_moisture_pct", y="crop_yield_kg_per_ha",
                color="crop_type", trendline="lowess",
                title="Soil moisture vs. yield",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            fig = px.scatter(
                filtered, x="rainfall_mm", y="crop_yield_kg_per_ha",
                color="region", title="Rainfall vs. yield",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Correlation heatmap")
        numeric_cols = [
            "soil_ph", "soil_moisture_pct", "soil_nitrogen_kg_ha", "soil_phosphorus_kg_ha",
            "soil_potassium_kg_ha", "soil_organic_carbon_pct", "avg_temp_c", "rainfall_mm",
            "humidity_pct", "sunlight_hours", "crop_yield_kg_per_ha",
        ]
        corr = filtered[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdYlGn")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw data"):
            st.dataframe(filtered, use_container_width=True)

# ---------------------------------------------------------------- Predict

elif page == "Predict":
    st.title("🔮 Real-Time Yield & Health Prediction")

    if not models_ready():
        st.error(
            "Models not found. Train them first:\n\n"
            "```\npython data/generate_synthetic_data.py\npython src/train_model.py\n```"
        )
    else:
        st.markdown("Enter field conditions to get an instant yield and health prediction.")

        c1, c2, c3 = st.columns(3)
        region = c1.selectbox("Region", REGIONS)
        crop_type = c2.selectbox("Crop type", CROPS)
        st.empty()

        st.markdown("#### Soil conditions")
        s1, s2, s3 = st.columns(3)
        soil_ph = s1.slider("Soil pH", 3.5, 9.5, 6.5, 0.1)
        soil_moisture_pct = s2.slider("Soil moisture (%)", 2, 100, 40)
        soil_organic_carbon_pct = s3.slider("Organic carbon (%)", 0.1, 3.0, 1.2, 0.1)

        n1, n2, n3 = st.columns(3)
        soil_nitrogen_kg_ha = n1.slider("Nitrogen (kg/ha)", 0, 140, 50)
        soil_phosphorus_kg_ha = n2.slider("Phosphorus (kg/ha)", 0, 120, 40)
        soil_potassium_kg_ha = n3.slider("Potassium (kg/ha)", 0, 140, 45)

        st.markdown("#### Weather conditions")
        w1, w2, w3, w4 = st.columns(4)
        avg_temp_c = w1.slider("Avg temperature (°C)", 5, 45, 26)
        rainfall_mm = w2.slider("Rainfall (mm)", 0, 500, 120)
        humidity_pct = w3.slider("Humidity (%)", 10, 100, 60)
        sunlight_hours = w4.slider("Sunlight (hrs/day)", 1.0, 13.0, 7.0, 0.5)

        if st.button("Predict", type="primary"):
            row = dict(
                region=region, crop_type=crop_type,
                soil_ph=soil_ph, soil_moisture_pct=soil_moisture_pct,
                soil_nitrogen_kg_ha=soil_nitrogen_kg_ha,
                soil_phosphorus_kg_ha=soil_phosphorus_kg_ha,
                soil_potassium_kg_ha=soil_potassium_kg_ha,
                soil_organic_carbon_pct=soil_organic_carbon_pct,
                avg_temp_c=avg_temp_c, rainfall_mm=rainfall_mm,
                humidity_pct=humidity_pct, sunlight_hours=sunlight_hours,
            )
            result = predict_yield_and_health(row)

            r1, r2 = st.columns(2)
            r1.metric("Predicted yield", f"{result['predicted_yield_kg_per_ha']:,.0f} kg/ha")
            r2.metric("Predicted crop health", result["predicted_health"])

            proba_df = pd.DataFrame(
                result["health_probabilities"].items(), columns=["Health", "Probability"]
            )
            fig = px.bar(
                proba_df, x="Health", y="Probability", color="Health",
                category_orders={"Health": ["Poor", "Moderate", "Healthy"]},
                title="Health class probabilities",
            )
            st.plotly_chart(fig, use_container_width=True)
