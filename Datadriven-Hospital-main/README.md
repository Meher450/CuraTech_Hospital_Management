# Data-Driven Hospital Operation Management

## 📘 Overview
This project focuses on optimizing hospital operations through **data-driven predictive modeling** and **capacity planning**. It integrates machine learning models for forecasting patient demand, predicting length of stay, assessing readmission risks, and generating actionable staffing recommendations.  

The system empowers healthcare administrators to make informed decisions, balance workloads, and improve patient care outcomes.

---

## ⚙️ Functional Requirements

### 1. **Predictive Models (LOS & Readmission)**
- **LOS Prediction** – Estimate patient **Length of Stay** using regression modeling.  
- **Readmission Risk** – Predict likelihood of **hospital readmission** and get clinical recommendations.  
- **Discharge Readiness** – Assess patient readiness for discharge and receive detailed improvement suggestions.  
- **Bed Forecasting** – Predict future **bed occupancy** across departments using **XGBoost**, optimizing **staffing and capacity planning**.

### 2. **Capacity Planning Module**
- Forecasts **daily hospital bed demand** by department and bed type.  
- Suggests **nurse and staff allocation** based on predicted occupancy.  
- Incorporates **safety buffers and shift-hour logic** for realistic workforce planning.

### 3. **Quality & Safety Monitors**
- Tracks patient satisfaction, infection risks, and readmission trends.  
- Enables proactive identification of **outliers and performance gaps** across departments.  
- Provides interpretable insights using **SHAP-based explainability**.

---

## 🧩 Technologies Used

**Programming & Modeling**  
- Python (Pandas, NumPy, Scikit-learn, XGBoost, Statsmodels)

**Visualization & Dashboards**  
- Power BI  
- Streamlit  

**Deployment & Utilities**  
- Joblib / Pickle for model serialization  
- Git & GitHub for version control  

---

## 💡 How It Works

1. **Data Sources**  
   - `merged_hospital_data.csv`: Patient-level data (admissions, discharges, departments, etc.)  
   - `daily_bed_occupancy.csv`: Daily occupancy data for forecasting module  

2. **Model Building**  
   - Uses Ridge Regression for LOS prediction  
   - Logistic Regression for Readmission risk  
   - XGBoost for Bed Forecasting  

3. **Deployment**  
   - **Streamlit** web app for real-time prediction and visualization  
   - **Power BI** dashboard for advanced analytics and reporting  

---
This GitHub repository contains the **frontend part** of the project.

1. Run the following command to start the app:
   ```bash
   streamlit run app.py

2. Upload the required datasets inside the app interface:
    - Upload daily_bed_occupancy.csv in the Bed Forecasting module.
    - Upload merged_hospital_data.csv in the second file uploader.
   (Both files are located inside the dataset folder.)

3. Proceed to the next step and enter your desired input values to generate predictions.   

---
### 🧭 Getting Started

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt

3. **Launch the Streamlit App**
   ```bash
   streamlit run app.py

---

## 🔗 Repository Link

[Curatech Backend Repository](https://github.com/GarlicDeveloper/curatech.git)

---

## 📂 Contents

The backend includes the following components:

### 🧩 Model Training
- **Length of Stay (LOS) Prediction Model**
- **Readmission Prediction Model**
- **Bed Forecasting Model**

### ⚙️ Data Pipelines
- Scripts for **data preprocessing** and **feature engineering**
- Automated **data transformation workflows**
- Cleaned and structured **processed datasets**

### 📊 Power BI Dashboards
- Interactive **Power BI dashboard files**
- Visual insights for model outputs and hospital metrics

---
