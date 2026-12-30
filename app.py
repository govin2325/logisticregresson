import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")
st.title("Diabetes Prediction – Logistic Regression")
st.warning("Educational demonstration only. This tool does not provide a medical diagnosis.")

@st.cache_resource
def load_model():
    return joblib.load("diabetes_logistic_model.pkl")

model = load_model()

st.subheader("Enter patient measurements")
with st.form("prediction_form"):
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0)
    blood_pressure = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)
    skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
    insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])
    probability = model.predict_proba(input_data)[0, 1]
    prediction = int(probability >= 0.5)
    st.metric("Estimated probability for Outcome = 1", f"{probability:.1%}")
    if prediction == 1:
        st.error("Model prediction: positive class (Outcome = 1)")
    else:
        st.success("Model prediction: negative class (Outcome = 0)")
    st.caption("The probability is a model estimate, not a clinical risk assessment.")
