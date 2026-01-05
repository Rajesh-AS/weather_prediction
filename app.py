import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("weather_model.pkl")

st.set_page_config(page_title="Weather Prediction (Naive Bayes)", page_icon="🌦️")

st.title("🌦️ Weather Prediction System")
st.write("Naive Bayes Classification Model (2 Features Only)")

st.sidebar.header("Enter Weather Details")

# ✅ ONLY TWO INPUTS
feature1 = st.sidebar.number_input("Feature 1 (e.g. Humidity)", step=1.0)
feature2 = st.sidebar.number_input("Feature 2 (e.g. Pressure)", step=1.0)

if st.button("🔮 Predict"):
    input_data = np.array([[feature1, feature2]])
    prediction = model.predict(input_data)

    st.success(f"✅ Prediction Result: **{prediction[0]}**")
