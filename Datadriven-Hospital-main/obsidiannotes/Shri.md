## Formula

- Normalizes extreme outliers to prevent skewed predictions.
- Assigns weighted impact to clinically relevant features.
- Improves interpretability for stakeholders and developers.
- Clips probabilities to avoid unrealistic readmission rates.
- Enables realistic simulation for synthetic data modeling.

### Logic
 ```bash
# Readmission probability

readmission_prob=$(
  0.10
  + (df['previous_admissions_12m'] >= 2) * 0.35
  + (df['comorbidity_count'] >= 3) * 0.25
  + (df['age'] >= 70) * 0.20
  + (df['severity_score'] >= 7) * 0.25
  + (df['financial_hardship_score'] >= 7) * 0.20
  - (df['health_literacy_score'] >= 7) * 0.15
)

# Estimate Length of Stay (LOS)

los=$(
  2.0 + (df['severity_score'] - 1) * 0.8 + df['comorbidity_count'] * 0.6
  + (df['age'] - 50) * 0.03 + df['procedures_count'] * 0.4
  + (df['department'] == 'ICU') * 3.5 + (df['department'] == 'Surgery') * 2.8
  + (df['admission_type'] == 'Emergency') * 1.2 + df['complications'] * 1.8
  + np.random.normal(0, 0.8, len(df))
)

   ```   

### Output

```bash 
Readmission Accuracy: 0.687875
ROC AUC: 0.7561534208642726
              precision    recall  f1-score   support

           0       0.69      0.75      0.71      4195
           1       0.69      0.62      0.66      3805

    accuracy                           0.69      8000
   macro avg       0.69      0.68      0.69      8000
weighted avg       0.69      0.69      0.69      8000

[[3132 1063]
 [1434 2371]]
✅ Readmission model saved at C:/Users/talbh/Desktop/Aishwi/Stream/models/readmission_model.pkl
MAE: 0.6563860339660031
Median AE: 0.5643414180219795
RMSE: 0.8191542225042419
R²: 0.9426388237295558
```


# Final Model

![[1760364946943.jpg]]

