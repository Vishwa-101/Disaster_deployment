import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Disaster Severity Prediction",
    page_icon="🌍",
    layout="centered"
)

# Load model (same folder as this file). Create it with: python disaster_pipeline_tracking.py
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    st.title("🌍 Disaster Severity Prediction App")
    st.error("model.pkl could not be loaded. Run `python disaster_pipeline_tracking.py` once "
             "to create it, then refresh this page.")
    st.caption(f"Details: {e}")
    st.stop()

st.title("🌍 Disaster Severity Prediction App")

st.write("Will this disaster become a **major disaster**? Enter the event details below:")

# Inputs
severity_level = st.slider(
    "Severity level (1 = minor, 10 = extreme)",
    min_value=1,
    max_value=10,
    value=5
)

affected_population = st.number_input(
    "Affected population",
    min_value=0,
    value=25000,
    step=1000
)

estimated_economic_loss_usd = st.number_input(
    "Estimated economic loss (USD)",
    min_value=0.0,
    value=4000000.0,
    step=100000.0
)

infrastructure_damage_index = st.slider(
    "Infrastructure damage index (0 = none, 1 = total)",
    min_value=0.0,
    max_value=1.0,
    value=0.55,
    step=0.01
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "severity_level": [severity_level],
        "affected_population": [affected_population],
        "estimated_economic_loss_usd": [estimated_economic_loss_usd],
        "infrastructure_damage_index": [infrastructure_damage_index]
    })

    prediction = int(model.predict(input_data)[0])

    classes = {
        0: "Not a Major Disaster",
        1: "Major Disaster"
    }

    if prediction == 1:
        st.error(f"🚨 Prediction: {classes[prediction]}")
    else:
        st.success(f"✅ Prediction: {classes[prediction]}")

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(input_data)[0][1])
        st.write(f"Probability of major disaster: **{prob:.1%}**")
        st.progress(min(max(prob, 0.0), 1.0))
