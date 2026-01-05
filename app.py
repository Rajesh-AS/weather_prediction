import streamlit as st
import numpy as np
import joblib
import os

st.set_page_config(page_title="Weather Prediction", page_icon="🌦️")
st.title("🌦️ Weather Prediction System")
st.write("Random Forest Regression Model")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "weather_model.pkl")

# Load model
try:
    model = joblib.load(MODEL_PATH)
    st.success("✅ Model loaded successfully")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

st.sidebar.header("Enter Weather Details")

sunlight = st.sidebar.number_input("Hours of Sunlight", value=0.0)
humidity = st.sidebar.number_input("Humidity Level", value=0.0)

if st.button("🔮 Predict Temperature"):
    input_data = np.array([[sunlight, humidity]])
    prediction = model.predict(input_data)

    st.success(f"🌡️ Predicted Temperature: **{prediction[0]:.2f} °C**")
