import streamlit as st
import joblib
import numpy as np

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Perfume Longevity Predictor", page_icon="🌸")

st.title("🌸 Perfume Longevity Predictor")
st.write("Select perfume details below to predict how long it will last.")

# ── Load model + encoders ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("../model.joblib")

try:
    bundle   = load_model()
    model    = bundle["model"]
    encoders = bundle["encoders"]
except FileNotFoundError:
    st.error("❌ model.joblib not found. Please run `python train.py` first.")
    st.stop()

# ── Helper: get sorted list of known labels for a column ─────────────────────
def get_options(col):
    return sorted(encoders[col].classes_.tolist())

# ── Dropdowns ─────────────────────────────────────────────────────────────────
brand    = st.selectbox("Brand",           get_options("brand"))
ptype    = st.selectbox("Type",            get_options("type"))
category = st.selectbox("Category",        get_options("category"))
audience = st.selectbox("Target Audience", get_options("target_audience"))

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("👉 Predict Longevity"):
    # Encode inputs the same way training did
    encoded = np.array([[
        encoders["brand"].transform([brand])[0],
        encoders["type"].transform([ptype])[0],
        encoders["category"].transform([category])[0],
        encoders["target_audience"].transform([audience])[0],
    ]])

    pred_encoded = model.predict(encoded)[0]
    pred_label   = encoders["longevity"].inverse_transform([pred_encoded])[0]

    st.success(f"✨ Predicted Longevity: **{pred_label}**")