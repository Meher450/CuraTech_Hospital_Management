import streamlit as st

st.set_page_config(
    page_title="Hospital Intelligence Suite",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Hospital Intelligence Suite")
st.markdown("""
Welcome to the **Hospital Intelligence Dashboard** — an integrated AI platform for 
clinical decision support.

### 📋 Available Tools:
1. **LOS Prediction** – Estimate patient **Length of Stay** using regression modeling.  
2. **Readmission Risk** – Predict likelihood of **hospital readmission** and get clinical recommendations.  
3. **Discharge Readiness** – Assess patient readiness for discharge and receive detailed improvement suggestions.  
4. **Bed Forecasting** – Predict future bed occupancy across departments using XGBoost, optimizing staffing and capacity planning.

---

Please use the sidebar to switch between pages.
""")

