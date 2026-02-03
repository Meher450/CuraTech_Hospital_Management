import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import math
from datetime import timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error


# === Model Performance Summary ===
st.title("🏥 Hospital Capacity & Staffing Planner")
st.subheader("🧪 Clinical Model Performance")

metrics_all = {
    ("Cardiology", "General"): {"MAE": 0.657275, "RMSE": 1.029412},
    ("ICU", "Critical"): {"MAE": 0.927717, "RMSE": 1.071093},
    ("Medicine", "General"): {"MAE": 0.977511, "RMSE": 1.099581},
    ("Oncology", "Specialty"): {"MAE": 0.548687, "RMSE": 0.680087},
    ("Orthopedics", "Surgical"): {"MAE": 1.125968, "RMSE": 1.328004},
    ("Surgery", "Surgical"): {"MAE": 1.298721, "RMSE": 1.651900}
}

# === Average MAE and RMSE ===
mae_values = [metrics["MAE"] for metrics in metrics_all.values()]
rmse_values = [metrics["RMSE"] for metrics in metrics_all.values()]

avg_mae = sum(mae_values) / len(mae_values)
avg_rmse = sum(rmse_values) / len(rmse_values)

st.metric("Average MAE (beds/dept)", f"{avg_mae:.3f}")
st.metric("Average RMSE (beds/dept)", f"{avg_rmse:.3f}")


# -----------------------
# Configurations
# -----------------------
SHIFT_HOURS = 8
BUFFER = 0.10

patients_per_nurse = {
    'ICU': 1,
    'Cardiology': 3,
    'Surgery': 4,
    'Medicine': 5,
    'Oncology': 3,
    'Orthopedics': 5
}

# -----------------------
# Feature Engineering
# -----------------------
def create_features(df):
    df["dayofweek"] = df["admission_date"].dt.dayofweek
    df["month"] = df["admission_date"].dt.month
    df["year"] = df["admission_date"].dt.year
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df

def create_lag_features(df, lags=[1, 7, 14]):
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(["department","bed_type"])["occupancy_count"].shift(lag)
    return df

def create_rolling_features(df, windows=[7, 14]):
    for window in windows:
        df[f"rolling_mean_{window}"] = (
            df.groupby(["department","bed_type"])["occupancy_count"]
            .shift(1).rolling(window).mean()
        )
    return df

# -----------------------
# Model Training
# -----------------------
def train_xgboost(train_df, valid_df, features, target="occupancy_count"):
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(train_df[features], train_df[target])
    return model

# -----------------------
# Forecasting
# -----------------------
def forecast_future(df, model, start_date, horizon, features):
    results = []
    last_date = start_date - timedelta(days=1)
    history = df.copy()

    for i in range(1, horizon+1):
        forecast_date = start_date + timedelta(days=i-1)
        row = history[history["admission_date"] == last_date].copy()
        if row.empty:
            row = history.iloc[[-1]].copy()
        row["admission_date"] = forecast_date

        for lag in [1, 7, 14]:
            lag_date = forecast_date - timedelta(days=lag)
            lag_val = history.loc[history["admission_date"] == lag_date, "occupancy_count"]
            row[f"lag_{lag}"] = lag_val.values[0] if not lag_val.empty else np.nan

        for window in [7, 14]:
            past_vals = history.loc[
                (history["admission_date"] <= forecast_date - timedelta(days=1)),
                "occupancy_count"
            ].tail(window)
            row[f"rolling_mean_{window}"] = past_vals.mean() if len(past_vals) == window else np.nan

        row["dayofweek"] = forecast_date.dayofweek
        row["month"] = forecast_date.month
        row["year"] = forecast_date.year
        row["dow_sin"] = np.sin(2 * np.pi * row["dayofweek"] / 7)
        row["dow_cos"] = np.cos(2 * np.pi * row["dayofweek"] / 7)
        row["month_sin"] = np.sin(2 * np.pi * row["month"] / 12)
        row["month_cos"] = np.cos(2 * np.pi * row["month"] / 12)

        pred = model.predict(row[features].iloc[[0]])[0]
        row["occupancy_count"] = max(0, pred)
        history = pd.concat([history, row], ignore_index=True)
        results.append({
            "admission_date": row["admission_date"].values[0],
            "department": row["department"].values[0],
            "bed_type": row["bed_type"].values[0],
            "occupancy_count": row["occupancy_count"].values[0]
        })

        last_date = forecast_date

    return pd.DataFrame(results)

# -----------------------
# Staffing Calculation
# -----------------------
def compute_staff(forecasted_beds, nhppd, department):
    total_hours = forecasted_beds * nhppd
    nurses_by_nh = math.ceil((total_hours / SHIFT_HOURS) * (1 + BUFFER))
    ratio = patients_per_nurse.get(department, 5)
    nurses_by_ratio = math.ceil(forecasted_beds / ratio)
    return max(nurses_by_ratio, nurses_by_nh)

# -----------------------
# Streamlit UI
# -----------------------

uploaded_beds = st.file_uploader("Upload Daily Bed Occupancy CSV", type="csv")
uploaded_nh = st.file_uploader("Upload Merged Hospital Data CSV", type="csv")

if uploaded_beds and uploaded_nh:
    df = pd.read_csv(uploaded_beds)
    df["admission_date"] = pd.to_datetime(df["admission_date"])
    df = df[df["admission_date"] <= pd.to_datetime("2024-08-30")]
    df = df.sort_values(["department", "bed_type", "admission_date"])
    df = create_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)

    forecast_start = st.date_input(
    "Select Forecast Start Date",
    value=pd.to_datetime("2024-09-01"),
    max_value=pd.to_datetime("2024-09-13")
    )

    horizon = st.slider("Forecast Horizon (days)", min_value=1, max_value=14, value=14)

    if pd.to_datetime(forecast_start) <= df["admission_date"].max():
        st.error("Forecast start date must be after the last available data date.")
    else:
        results_all = []
        for (dept, bed), group in df.groupby(["department", "bed_type"]):
            group = group.dropna().copy()
            train_df = group[group["admission_date"] < pd.to_datetime(forecast_start) - timedelta(days=14)]
            valid_df = group[(group["admission_date"] >= pd.to_datetime(forecast_start) - timedelta(days=14)) &
                             (group["admission_date"] < pd.to_datetime(forecast_start))]
            if train_df.empty or valid_df.empty:
                continue

            features = [c for c in group.columns if c not in ["admission_date", "department", "bed_type", "occupancy_count"]]
            model = train_xgboost(train_df, valid_df, features)
            future_forecast = forecast_future(group, model, pd.to_datetime(forecast_start), horizon, features)
            results_all.append(future_forecast)

        forecast_df = pd.concat(results_all)
        nh_df = pd.read_csv(uploaded_nh)
        nh_df["admission_date"] = pd.to_datetime(nh_df["admission_date"])
        avg_nh = nh_df.groupby(["department", "bed_type"])["nursing_hours_per_day"].mean().reset_index()
        forecast_with_nh = forecast_df.merge(avg_nh, on=["department", "bed_type"], how="left")

        staffing_plan = []
        for _, row in forecast_with_nh.iterrows():
            staff_required = compute_staff(
                forecasted_beds=row["occupancy_count"],
                nhppd=row["nursing_hours_per_day"],
                department=row["department"]
            )
            staffing_plan.append({
                "Date": row["admission_date"],
                "Department": row["department"],
                "Bed Type": row["bed_type"],
                "Forecasted Beds": round(row["occupancy_count"], 0),
                "NHPPD": round(row["nursing_hours_per_day"], 0),
                "Staff Required": staff_required
            })

        result_df = pd.DataFrame(staffing_plan)
        st.success("✅ Forecast & Staffing Plan Generated")
        st.dataframe(result_df)

        st.metric("Total Staff Required", int(result_df["Staff Required"].sum()))
        st.metric("Total Forecasted Patients", int(result_df["Forecasted Beds"].sum()))
        
        total_staff = int(result_df["Staff Required"].sum())
        total_patients = int(result_df["Forecasted Beds"].sum())

        st.markdown(f"""
        ### 🧮 Staffing Summary
        
        - **Total Staff Shifts Required**: `{total_staff}`
        - **Total Forecasted Patients**: `{total_patients}`  
        
        This means that across all departments and bed types, you'll need a combined total of **{total_staff} staff shifts** to cover the entire forecast period.  
        It assumes consistent daily staffing levels and includes all shifts over the selected **{horizon}-day** horizon.
        """)
