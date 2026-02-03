import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="LOS Prediction", layout="centered")

st.title("📅 Length of Stay (LOS) Prediction")
st.write("Estimate a patient’s **expected hospital stay duration** using clinical and demographic inputs.")

MODEL_DIR = Path("models")
model = joblib.load(MODEL_DIR / "ridge_los_model.pkl")
scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")

TRAIN_FEATURES = [
    'age', 'severity_score', 'complications', 'comorbidity_count',
    'bmi', 'procedures_count', 'admission_type_emergency',
    'age_severity_interaction', 'complications_comorbidity',
    'high_risk_patient', 'total_health_burden'
]

def feature_engineering(input_df: pd.DataFrame) -> pd.DataFrame:
    input_df['admission_type_emergency'] = (input_df['admission_type'] == 'Emergency').astype(int)
    input_df.drop(columns=['admission_type'], inplace=True)
    input_df['age_severity_interaction'] = input_df['age'] * input_df['severity_score']
    input_df['complications_comorbidity'] = input_df['complications'] * input_df['comorbidity_count']
    input_df['high_risk_patient'] = ((input_df['age'] > 65) & (input_df['severity_score'] > 7)).astype(int)
    input_df['total_health_burden'] = input_df['complications'] + input_df['comorbidity_count']
    return input_df

st.subheader("🧍 Patient Information")
age = st.number_input("Age", 0, 120, 50)
severity_score = st.number_input("Severity Score", 0.0, 10.0, 5.0)
complications = st.number_input("Complications", 0, 10, 0)
comorbidity_count = st.number_input("Comorbidities", 0, 10, 0)
bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
procedures_count = st.number_input("Procedures", 0, 20, 0)
admission_type = st.selectbox("Admission Type", ["Emergency", "Elective", "Other"])

if st.button("🔍 Predict LOS"):
    input_df = pd.DataFrame([{
        "age": age,
        "severity_score": severity_score,
        "complications": complications,
        "comorbidity_count": comorbidity_count,
        "bmi": bmi,
        "procedures_count": procedures_count,
        "admission_type": admission_type
    }])

    input_df = feature_engineering(input_df)
    X_input_scaled = scaler.transform(input_df[TRAIN_FEATURES])
    prediction = model.predict(X_input_scaled)[0]

    st.success(f"🩺 Estimated Length of Stay: **{prediction:.2f} days**")
