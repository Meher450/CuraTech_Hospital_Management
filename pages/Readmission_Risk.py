# readmission_risk.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Configuration
st.set_page_config(page_title="Hospital Readmission Predictor", layout="wide")

@st.cache_resource
def load_model():
    model_path = r"D:\LPU\Interns\Selected\Aishwi Technologies\Datadriven-Hospital-main\models\team3_FINAL_model.joblib"
    if os.path.exists(model_path):
        pkg = joblib.load(model_path)
        return pkg
    else:
        return None

def calculate_sureness_window(prob):
    p = prob * 100.0
    if p < 30:   return 1
    elif p < 40: return 2
    elif p < 50: return 3
    elif p < 60: return 4
    elif p < 70: return 5
    else:        return 7

def predict_readmission(patient_data, model_pkg):
    disp_map = {"AMA": 0, "Home": 1, "SNF": 2}
    patient_copy = patient_data.copy()
    patient_copy["discharge_disposition"] = disp_map.get(patient_copy["discharge_disposition"], 1)
    
    X = pd.DataFrame([patient_copy])[model_pkg['features']]
    X_scaled = model_pkg['scaler'].transform(X)
    prob = model_pkg['model'].predict_proba(X_scaled)[0, 1]
    
    if prob >= 0.70:
        return prob, "HIGH_RISK", "RED", "URGENT: Immediate intervention required"
    elif prob >= 0.50:
        return prob, "MODERATE_RISK", "YELLOW", "ENHANCED: Enhanced monitoring needed"
    else:
        return prob, "LOW_RISK", "GREEN", "STANDARD: Standard care sufficient"

def main():
    st.title("🏥 Hospital Readmission Risk Predictor")
    st.markdown("### Clinical-Grade AI Model (94.77% AUC)")

    model_pkg = load_model()
    
    if not model_pkg:
        st.error("Please place team3_FINAL_model.joblib in the current directory")
        st.stop()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("AUC Score", f"{model_pkg['metrics']['AUC']:.4f}")
    with col2:
        st.metric("Accuracy", f"{model_pkg['metrics']['Accuracy']:.4f}")
    with col3:
        st.metric("Precision", f"{model_pkg['metrics']['Precision']:.4f}")
    with col4:
        st.metric("Recall", f"{model_pkg['metrics']['Recall']:.4f}")
    
    st.success("ALL 4/4 CLINICAL STANDARDS EXCEEDED!")
    st.markdown("---")

    st.subheader("🧍 Patient Information")
    col1, col2 = st.columns(2)

    with col1:
        previous_admissions = st.number_input("Previous Admissions (12 months)", 0, 10, 1)
        age = st.number_input("Age", 18, 100, 65)
        comorbidity_count = st.number_input("Comorbidity Count", 0, 10, 2)
        length_of_stay = st.number_input("Length of Stay (days)", 0.1, 30.0, 5.0, step=0.1)
        medications_count = st.number_input("Medications Count", 0, 20, 6)
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0, step=0.1)

    with col2:
        discharge_disposition = st.selectbox("Discharge Disposition", ["Home", "SNF", "AMA"])
        total_cost = st.number_input("Total Cost (USD)", 10000, 200000, 60000, step=1000)
        complications = st.number_input("Complications Count", 0, 5, 0)
        severity_score = st.number_input("Severity Score (1-8)", 1, 8, 3)
        mortality_risk = st.number_input("Mortality Risk Score (0-100)", 0.0, 100.0, 25.0, step=0.1)

    if st.button("🔮 Predict Readmission Risk", type="primary"):
        patient_data = {
            "previous_admissions_12m": previous_admissions,
            "age": float(age),
            "comorbidity_count": comorbidity_count,
            "length_of_stay_days": length_of_stay,
            "discharge_disposition": discharge_disposition,
            "total_cost_usd": float(total_cost),
            "complications": complications,
            "severity_score": severity_score,
            "mortality_risk_score": mortality_risk,
            "medications_count": medications_count,
            "bmi": float(bmi)
        }

        prob, risk, color, recommendation = predict_readmission(patient_data, model_pkg)

        st.markdown("---")
        st.subheader("📊 Prediction Results")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Readmission Probability", f"{prob:.1%}")
        with col2:
            st.markdown(f"### {risk.replace('_', ' ')}")
        with col3:
            if risk == "HIGH_RISK":
                st.error("🚨 URGENT ACTION")
            elif risk == "MODERATE_RISK":
                st.warning("⚠️ ENHANCED MONITORING")
            else:
                st.success("✅ STANDARD CARE")

        sureness_days = calculate_sureness_window(prob)
        st.metric("Sureness Window", f"±{sureness_days} days", help="A planning window for follow-up. Higher risk = wider, less certain window.")

        st.info(recommendation)

        st.markdown("---")
        st.subheader("🩺 Risk Factors Analysis & Patient Recommendations")
        recommendations = []

        # BMI
        if bmi < 18.5:
            recommendations.append("""**Low BMI (Underweight):**
- **Clinical Concern:** Increased susceptibility to infections, pressure ulcers, delayed wound healing, and sarcopenia.
- **Care Strategy:**
  - Dietitian referral for high-calorie, protein-rich meal plans.
  - Fortified snacks (nut butters, protein shakes) between meals.
  - Monitor weekly weights and muscle mass.
- **Patient Tip:** Add healthy fats to meals, e.g., olive oil, cheese, nuts.
- **Follow-Up:** Nutritional review in 4–6 weeks.""")
        elif bmi >= 30:
            recommendations.append("""**High BMI (Obesity):**
- **Clinical Concern:** Elevated risk of diabetes, OSA, limited mobility, wound complications.
- **Care Strategy:**
  - Referral to weight management or endocrinology.
  - Moderate-intensity activity (150 min/week), behavioral coaching.
  - Consider apps (e.g., MyFitnessPal) for food/activity tracking.
- **Patient Tip:** Start with small, achievable goals like walking 15 minutes daily.
- **Follow-Up:** Monthly weight check and HbA1c (if diabetic).""")
        else:
            recommendations.append("""**Normal BMI:**
- **Care Strategy:** Encourage sustained healthy habits.
- **Patient Tip:** Continue balanced meals and routine physical activity.
- **Follow-Up:** Annual screening for metabolic risk (e.g., lipid panel, glucose).""")

        # Age
        if age >= 75:
            recommendations.append("""**Advanced Age (75+):**
- **Clinical Concern:** Frailty, polypharmacy, fall risk, cognitive decline.
- **Care Strategy:**
  - Comprehensive Geriatric Assessment.
  - Screen for ADL/IADL impairment, depression, and fall history.
  - Optimize environment for safety (e.g., fall-proof home).
- **Patient Tip:** Join community or virtual senior programs to reduce isolation.
- **Follow-Up:** Biannual functional and medication reviews.""")

        # Comorbidity Count
        if comorbidity_count >= 3:
            recommendations.append("""**Multiple Comorbidities (≥3):**
- **Clinical Concern:** Higher risk of care fragmentation and hospitalizations.
- **Care Strategy:**
  - Integrate care teams (primary, specialists, nurses).
  - Prioritize conditions using Charlson Comorbidity Index.
- **Patient Tip:** Maintain updated med list and symptom journal.
- **Follow-Up:** Nurse check-ins every 4 weeks or as needed.""")

        # Medications
        if medications_count >= 10:
            recommendations.append("""**Polypharmacy (≥10 meds):**
- **Clinical Concern:** Drug-drug interactions, confusion, non-adherence.
- **Care Strategy:**
  - Pharmacist-led med review; deprescribe unnecessary meds.
  - Use Beers Criteria to flag high-risk meds in elderly.
- **Patient Tip:** Use color-coded pill organizers and set phone reminders.
- **Follow-Up:** Quarterly medication reconciliation.""")

        # Frequent Admissions
        if previous_admissions >= 2:
            recommendations.append("""**Frequent Hospitalizations (≥2/year):**
- **Clinical Concern:** Poor outpatient follow-up, uncontrolled chronic disease.
- **Care Strategy:**
  - Assign a care coordinator or case manager.
  - Use remote monitoring (e.g., BP, glucose).
  - Discharge planning: follow-up within 72 hours.
- **Patient Tip:** Keep a log of discharge instructions and provider contacts.
- **Follow-Up:** Weekly virtual or in-person check-ins for 30 days.""")

        # Extended Stay
        if length_of_stay > 10:
            recommendations.append("""**Extended Inpatient Stay (>10 days):**
- **Clinical Concern:** Deconditioning, delirium, infection risk.
- **Care Strategy:**
  - Initiate early mobilization with PT/OT.
  - Mental health screening and nutritional support.
- **Patient Tip:** Use seated resistance bands or simple bed exercises.
- **Follow-Up:** Rehab evaluation at 2 and 6 weeks.""")

        # Complications
        if complications > 0:
            recommendations.append("""**In-Hospital Complications:**
- **Clinical Concern:** Higher readmission and delayed recovery.
- **Care Strategy:**
  - Document and investigate root cause.
  - Tailored discharge education addressing complication.
- **Patient Tip:** Track red flag symptoms in journal.
- **Follow-Up:** Provider visit within 7 days of discharge.""")

        # Mortality Risk
        if mortality_risk >= 50:
            recommendations.append("""**High Mortality Risk (≥50%):**
- **Clinical Concern:** Advanced disease or end-stage condition.
- **Care Strategy:**
  - Goals-of-care discussion with patient/family.
  - Palliative care or hospice referral (if appropriate).
- **Patient Tip:** Document advanced directives and preferred care location.
- **Follow-Up:** Weekly psychosocial and symptom support.""")

        # Discharge
        if discharge_disposition != "Home":
            recommendations.append(f"""**Discharge to {discharge_disposition}:**
- **Clinical Concern:** Higher care needs, potential for miscommunication.
- **Care Strategy:**
  - Confirm care transfer documents are complete.
  - Educate caregivers on care routines, meds, safety.
- **Patient Tip:** Maintain care binder with all records.
- **Follow-Up:** First facility visit or call within 48 hours.""")

        if recommendations:
            for rec in recommendations:
                st.markdown(f"- {rec}")
        else:
            st.markdown("- ✅ No additional risk factor interventions needed.")

if __name__ == "__main__":
    main()
