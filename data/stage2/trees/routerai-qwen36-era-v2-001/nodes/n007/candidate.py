"""Forecast weekly US influenza hospital admissions using a multi-model ensemble combining
gradient-boosted trees, linear regression, and naive baselines.

Improvements over parent:
1. Multiple Fourier harmonics (up to 4th order) for richer seasonality capture
2. Exponential moving averages, difference, and rolling statistics features
3. Ensemble of LightGBM, Ridge regression, and persistence baseline (40%/40%/20%)
4. Robust NaN imputation with column-wise medians for stable predictions under gaps
5. Extended timeline generation to guarantee target-date inclusion
6. MAE-optimized objective for LightGBM aligned with evaluation metric
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge


def run_forecast():
    """Execute the forecasting pipeline."""

    # Paths
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    working_dir = Path("working")
    working_dir.mkdir(exist_ok=True)
    prediction_path = working_dir / "prediction.json"

    # Load Task Metadata
    if not task_path.exists():
        raise FileNotFoundError("Missing task.json")
    with task_path.open(encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load History
    if not history_path.exists():
        raise FileNotFoundError("Missing history.csv")
    df = pd.read_csv(history_path)
    if df.empty:
        raise ValueError("history.csv is empty")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Build dense weekly timeline extended past target to guarantee inclusion
    start_date = df["date"].min()
    end_date = max(df["date"].max(), target_end_date + pd.Timedelta(days=7))
    full_timeline = pd.date_range(start=start_date, end=end_date, freq="W-SAT")

    # Reindex admissions onto dense timeline; missing weeks become NaN
    df_full = df.set_index("date")[["admissions"]].reindex(full_timeline)
    df_full.index.name = "date"
    df_full["observed"] = df_full["admissions"].notna().astype(int)

    # Time index (trend)
    df_full["t"] = np.arange(len(df_full))

    # --- Feature Engineering ---

    # Fourier series: 4 harmonics for multi-scale seasonal patterns
    weeks_per_year = 52.14
    for k in range(1, 5):
        df_full[f"sin{k}"] = np.sin(2 * np.pi * k * df_full["t"] / weeks_per_year)
        df_full[f"cos{k}"] = np.cos(2 * np.pi * k * df_full["t"] / weeks_per_year)

    # Calendar features
    df_full["month"] = df_full.index.month
    df_full["dayofyear"] = df_full.index.dayofyear

    # Lag features (autocorrelation at multiple horizons)
    lag_windows = [1, 2, 4, 12, 26, 52]
    for k in lag_windows:
        df_full[f"lag_{k}"] = df_full["admissions"].shift(k)

    # Exponential moving averages (smooth trend estimates at multiple spans)
    for span in [4, 12, 26]:
        df_full[f"ema_{span}"] = (
            df_full["admissions"].ewm(span=span, min_periods=1).mean()
        )

    # Difference features (rate of change at multiple lags)
    df_full["diff_1"] = df_full["admissions"].diff(1)
    df_full["diff_4"] = df_full["admissions"].diff(4)
    df_full["diff_12"] = df_full["admissions"].diff(12)

    # Rolling statistics (local mean and variability)
    for window in [4, 12]:
        df_full[f"roll_mean_{window}"] = (
            df_full["admissions"].rolling(window, min_periods=1).mean()
        )
        df_full[f"roll_std_{window}"] = (
            df_full["admissions"].rolling(window, min_periods=1).std().fillna(0)
        )

    # Ratio to trailing annual average (level normalization)
    df_full["ratio_annual"] = (
        df_full["admissions"] / df_full["admissions"].rolling(52, min_periods=1).mean()
    )

    # Weeks since last observation (proximity to most recent data)
    last_obs_idx = df_full[df_full["observed"] == 1]["t"].max()
    df_full["weeks_since_last_obs"] = df_full["t"].apply(
        lambda t: (
            last_obs_idx - t
            if last_obs_idx is not None and last_obs_idx >= t
            else np.nan
        )
    )

    # --- Training Data Preparation ---
    feature_columns = [
        "t",
        "month",
        "dayofyear",
    ]
    for k in range(1, 5):
        feature_columns += [f"sin{k}", f"cos{k}"]
    feature_columns += [f"lag_{k}" for k in lag_windows]
    feature_columns += [f"ema_{s}" for s in [4, 12, 26]]
    feature_columns += ["diff_1", "diff_4", "diff_12"]
    feature_columns += [f"roll_mean_{w}" for w in [4, 12]]
    feature_columns += [f"roll_std_{w}" for w in [4, 12]]
    feature_columns += ["ratio_annual", "weeks_since_last_obs", "observed"]

    train_data = df_full.dropna(subset=["admissions"]).copy()
    X_train = train_data[feature_columns]
    y_train = train_data["admissions"]

    # Impute NaN in features with column medians (handles lag-feature gaps gracefully)
    for col in X_train.columns:
        if X_train[col].isna().any():
            X_train[col] = X_train[col].fillna(X_train[col].median())

    # --- Model 1: LightGBM Regressor (MAE-optimized) ---
    lgb_model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=7,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=0.5,
        verbose=-1,
        random_state=42,
        objective="regression",
        metric="mae",
    )
    lgb_model.fit(X_train, y_train)

    # --- Model 2: Ridge Regression (linear baseline) ---
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train, y_train)

    # --- Prediction ---
    try:
        target_idx = full_timeline.get_loc(target_end_date)
    except KeyError:
        pred_value = 0.0
    else:
        target_row = df_full.iloc[target_idx]
        X_pred = target_row[feature_columns].to_frame().T

        # Impute any remaining NaN in prediction features
        for col in X_pred.columns:
            if X_pred[col].isna().any():
                X_pred[col] = X_pred[col].fillna(X_pred[col].median())

        # Get predictions from both models
        lgb_pred = lgb_model.predict(X_pred)[0]
        ridge_pred = ridge_model.predict(X_pred)[0]

        # Persistence baseline (last observed value)
        last_obs_values = df_full["admissions"].dropna()
        last_obs_value = last_obs_values.iloc[-1] if len(last_obs_values) > 0 else 0.0

        # Ensemble: weighted average of LightGBM, Ridge, and persistence
        pred_value = 0.4 * lgb_pred + 0.4 * ridge_pred + 0.2 * last_obs_value

    # Non-negative constraint
    pred_value = max(0.0, float(pred_value))

    # Write output
    result = {"prediction": pred_value}
    prediction_path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_forecast()
