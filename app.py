import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("heart_model.pkl")

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction System")
st.write("Enter the patient's details below.")

# -----------------------------
# User Inputs
# -----------------------------
age = st.number_input("Age", 1, 120, 30)

gender = st.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender == "Male" else 0

cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120)

chol = st.number_input("Cholesterol", 100, 600, 200)

fbs = st.selectbox("Fasting Blood Sugar", [0, 1])

restecg = st.selectbox("Rest ECG", [0, 1, 2])

thalach = st.number_input("Maximum Heart Rate", 50, 250, 150)

exang = st.selectbox("Exercise Induced Angina", [0, 1])

oldpeak = st.number_input("Old Peak", 0.0, 10.0, 1.0)

slope = st.selectbox("Slope", [0, 1, 2])

ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])

thal = st.selectbox("Thal", [0, 1, 2, 3])

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    input_data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "cp": [cp],
        "trestbps": [trestbps],
        "chol": [chol],
        "fbs": [fbs],
        "restecg": [restecg],
        "thalach": [thalach],
        "exang": [exang],
        "oldpeak": [oldpeak],
        "slope": [slope],
        "ca": [ca],
        "thal": [thal]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ No Heart Disease Detected")

st.markdown("---")
st.caption("Developed using Streamlit & Machine Learning")