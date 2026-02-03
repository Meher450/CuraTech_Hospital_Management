# Extended EDA — Hospital Data


![[plot1.png]]


![[plot2.png]]


![[plot3.png]]


![[plot4.png]]


![[plot5.png]]


![[plot6.png]]


![[plot7.png]]


![[plot8.png]]


![[plot9.png]]


![[plot10.png]]


![[plot11.png]]


![[plot12.png]]


![[plot13.png]]


![[plot14.png]]


# Extended EDA — Hospital Data

This report contains extended EDA tailored to project goals: LOS, readmission, capacity planning, quality & safety, and fairness.

Data: 40000 rows x 44 columns.

Key high-level numbers:

- Overall 30-day readmission rate: 0.149

- Hospital-acquired infection rate: 0.050

- Median LOS (days): 2.79

---

## Plots and interpretations

Daily admissions (all departments) — use this for short-term bed demand forecasting.

Daily admissions by top departments — shows which units drive volume and seasonality.

LOS by admission type — emergent vs elective patterns.

LOS by severity score — higher severity tends to longer LOS.

LOS by comorbidity count — more comorbidities → longer stays.

Readmission rate by department — target high-readmission units for interventions.

Readmission rate by discharge disposition — patients discharged to rehab/SNF may have higher readmission.

Readmission rate by gender — check fairness.

Readmission rate by age group — older groups often show higher readmission.

Hospital-acquired infection (overall rate) — quality & safety monitor.

Patient satisfaction trend over time — service quality indicator.

Median LOS by discharge disposition — useful for discharge planning.

Readmission rate by disposition — helps prioritize post-discharge follow-up.

Correlation among modeling features — used for feature selection and multicollinearity checks.

## Recommendations (next steps)

1. Use time-series models (Prophet/LightGBM) on daily admissions for 1-14 day forecasts; include day-of-week and monthly seasonality.

2. For LOS, consider survival models (Cox/RSF) or tree-based regressors with log-transform to handle skew.

3. For readmission, train calibrated classifiers (XGBoost/LightGBM) and check fairness by gender/age/insurance.

4. Build discharge readiness model using features: severity, comorbidities, vitals (if available), and nursing hours.

5. Integrate dashboards for near-real-time monitoring (admissions, infections, readmission risk).