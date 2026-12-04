```python
"""
Forecast one-week-ahead weekly US influenza hospital admissions using LightGBM.

This script repairs the execution failure of the parent by:
1. Excluding the 'date' column from the feature set (LightGBM cannot handle datetime64 dtypes).
2. Setting the MPLCONFIGDIR environment variable to suppress Matplotlib cache warnings.
The model utilizes lag features (1, 2, 4, 8, 13, 26, 52) and rolling statistics to capture
seasonality and autocorrelation.
"""

import json
import os
import pathlib
from datetime import datetime
import pandas as pd
import lightgbm as lgb
import numpy as np


def main():
    # Suppress Matplotlib cache warnings by setting a writable config dir
    os.environ['MPLCONFIGDIR'] = '/tmp'

    # Paths
    history_path = pathlib.Path("input/history.csv")
    task_path = pathlib.Path("input/task.json")
    prediction_path = pathlib.Path("working/prediction.json")

    # Load and parse data
    try:
        df = pd.read_csv(history_path, parse_dates=["date"])
        with open(task_path, "r") as f:
            task = json.load(f)
    except Exception as e:
        raise ValueError(f"Error loading input files: {e}")

    # Parse task dates
    reference_date = pd.to_datetime(task["reference_date"])
    target_end_date = pd.to_datetime(task["target_end_date"])

    # Filter history to available data only (ensure no future observations)
    df = df[df["date"] <= reference_date].sort_values("date").reset_index(drop=True)

    if df.empty:
        raise ValueError("No data available for forecasting.")

    # Feature Engineering
    # Create lag features to capture autocorrelation and seasonality
    lag_periods = [1, 2, 4, 8, 13, 26, 52]
    for lag in lag_periods:
        df[f"lag_{lag}"] = df["admissions"].shift(lag)

    # Create rolling mean features to smooth noise
    rolling_periods = [4, 8, 12]
    for w in rolling_periods:
        df[f"roll_{w}"] = df["admissions"].rolling(w).mean().shift(1)

    # Create date features
    df["dow"] = df["date"].dt.dayofweek
    df["woy"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month

    # Prepare training data
    target_col = "admissions"
    
    # FIX: Exclude 'date' from feature columns to prevent LightGBM DTypePromotionError
    exclude_cols = {target_col, 'date'}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols]
    y = df[target_col]

    # Drop NaNs created by shifting/rolling
    valid_indices = ~(X.isna().any(axis=1) | y.isna())
    X_train = X[valid_indices]
    y_train = y[valid_indices]

    if len(X_train) < 2:
        # Fallback to parent logic if insufficient data for model training
        prediction = int(df["admissions"].iloc[-1])
    else:
        # Train LightGBM Regressor
        model = lgb.LGBMRegressor(
            num_leaves=31,
            max_depth=5,
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        # Prepare prediction input
        # Use the last available row's features
        last_row_features = X_train.iloc[[-1]]

        # Predict
        prediction = model.predict(last_row_features)[0]

    # Ensure nonnegative prediction
    prediction = max(0.0, prediction)

    # Save result
    with open(prediction_path, "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```