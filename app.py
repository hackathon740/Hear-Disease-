import streamlit as st
import pandas as pd
import joblib
import numpy as np
import traceback

# --- Load artifacts ---
model_data = joblib.load("heart_disease_models(SVC).pkl")

# If your pickle is a dict, extract its parts
if isinstance(model_data, dict):
    model = model_data.get("model", None)
    scaler = model_data.get("scaler", None)
else:
    model = model_data
    scaler = joblib.load("scaler.pkl")  # fallback

columns = joblib.load("columns.pkl")

if model is None:
    st.error("Model not found inside the pickle file.")


st.title("❤️ Heart Disease Prediction App")
st.write("Enter the following details to predict the presence of heart disease:")

# --- Inputs ---
Age = st.number_input("Age", 1, 120, 30)
Sex = st.selectbox("Sex", options=["M", "F"])
ChestPainType = st.selectbox("Chest Pain Type", options=["ATA", "NAP", "TA", "ASY"])
RestingBP = st.number_input("Resting Blood Pressure (mm Hg)", 50, 250, 120)
Cholesterol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
FastingBS = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1])
RestingECG = st.selectbox("Resting ECG Results", options=["Normal", "ST", "LVH"])
MaxHR = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
ExerciseAngina = st.selectbox("Exercise Induced Angina", options=["Y", "N"])
Oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, step=0.1)
ST_Slope = st.selectbox("ST Slope", options=["Up", "Flat", "Down"])

# --- Build dataframe ---
raw = pd.DataFrame({
    "Age": [Age],
    "RestingBP": [RestingBP],
    "Cholesterol": [Cholesterol],
    "FastingBS": [FastingBS],
    "MaxHR": [MaxHR],
    "Oldpeak": [Oldpeak],
    "Sex": [Sex],
    "ChestPainType": [ChestPainType],
    "RestingECG": [RestingECG],
    "ExerciseAngina": [ExerciseAngina],
    "ST_Slope": [ST_Slope],
})

st.write("Raw Input:")
st.write(raw)

# --- Encoding + Scaling + Prediction ---
try:
    encoded = pd.get_dummies(raw, drop_first=True)
    encoded = encoded.reindex(columns=columns, fill_value=0)

    st.write("Encoded Input:")
    st.write(encoded)

    X_scaled = scaler.transform(encoded)

    if st.button("Predict"):
        pred = model.predict(X_scaled)
        if pred[0] == 1:
            st.error("⚠️ The model predicts that you have heart disease.")
        else:
            st.success("✅ The model predicts that you do not have heart disease.")
            st.balloons()

except Exception as e:
    st.error("Error occurred while making prediction:")
    st.text(traceback.format_exc())

     