"""UNMA Rainfall Decision Support - Streamlit prototype (group B35097_B40339).
Run:  streamlit run app.py
Loads the recommended model package (Optimised Random Forest) from data/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st

MODEL_PATH = Path(__file__).parent / "data" / "B35097_B40339_recommended_model.pkl"

st.set_page_config(page_title="UNMA Rainfall Decision Support", page_icon="🌦️", layout="centered")
st.title("🌦️ Next-Day Rainfall Prediction and Decision Support")
st.subheader("Uganda National Meteorological Authority (UNMA) - prototype")
st.write("Enter yesterday's observations for Kampala to estimate tomorrow's rainfall. "
         "Defaults are typical values from the 2015-2025 training data.")


@st.cache_resource
def load_package():
    return joblib.load(MODEL_PATH)


package = load_package()
model, features = package["model"], package["features"]
st.caption(f"Model: {package.get('model_name', 'Recommended model')} | target: {package.get('target')} | "
           f"trained {package['training_period']['start'][:10]} to {package['training_period']['end'][:10]}")

st.header("Meteorological inputs")
c1, c2 = st.columns(2)
with c1:
    temp = st.number_input("Temperature (°C, daily mean)", -10.0, 45.0, 21.5)
    hum = st.number_input("Relative humidity (%)", 0.0, 100.0, 81.0)
    wind = st.number_input("Wind speed (km/h, daily mean)", 0.0, 60.0, 7.1)
    wdir = st.number_input("Wind direction (degrees, 0-360)", 0.0, 360.0, 150.0)
with c2:
    press = st.number_input("Surface pressure (hPa)", 800.0, 1100.0, 885.5)
    cloud = st.number_input("Cloud cover (%)", 0.0, 100.0, 74.0)
    rain1 = st.number_input("Rainfall yesterday (mm)", 0.0, 300.0, 2.1)
    rain7 = st.number_input("Rainfall over the previous 7 days (mm)", 0.0, 1000.0, 20.0)
month = st.selectbox("Month being forecast", list(range(1, 13)), index=3,
                     format_func=lambda m: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m - 1])

values = {
    "temperature_lag1": temp, "humidity_lag1": hum, "wind_speed_lag1": wind, "pressure_lag1": press,
    "cloud_cover_lag1": cloud, "rainfall_lag1": rain1, "rainfall_previous_7days": rain7,
    "wind_sin_lag1": float(np.sin(np.radians(wdir))), "wind_cos_lag1": float(np.cos(np.radians(wdir))),
    "month_sin": float(np.sin(2 * np.pi * month / 12)), "month_cos": float(np.cos(2 * np.pi * month / 12)),
}

if st.button("Predict next-day rainfall"):
    X = pd.DataFrame([values], columns=features)
    pred = max(0.0, float(model.predict(X)[0]))
    st.header("Prediction")
    st.metric("Estimated next-day rainfall", f"{pred:.2f} mm")
    st.header("Decision-support recommendation")
    if pred < 1:
        st.success("Very low rainfall expected. Monitor soil moisture and consider water-conservation measures.")
    elif pred < 10:
        st.info("Light rainfall expected. Monitor local conditions; supplementary irrigation may be needed.")
    elif pred < 30:
        st.warning("Moderate rainfall expected. Farmers should check field drainage and plan field activities accordingly.")
    else:
        st.error("Heavy rainfall expected. Review drainage, watch flood-prone locations and issue advisories.")
    st.caption("The model explains only about 12% of day-to-day rainfall variation on unseen data (test R² = 0.12), "
               "so treat results as a rough guide and use them alongside official UNMA forecasts. "
               "Thresholds (1, 10, 30 mm) are illustrative.")
