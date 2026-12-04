```python
"""
Forecast one-week-ahead weekly US influenza hospital admissions.
Improves upon naive persistence using LightGBM with lag, rolling window,
and cyclical date features. Fixes data type errors by removing datetime
columns from the feature set.
"""

import json
import pathlib
from datetime import datetime
import pandas as pd
import lightgbm as lgb
import numpy as np


def main():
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

    # Filter history to available data only (never use future observations)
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
    # Target: 'admissions'
    # Features: all engineered columns. Excluding 'date' to prevent numpy DType promotion errors.
    target_col = "admissions"
    feature_cols = [c for c in df.columns if c not in [target_col, "date"]]

    X = df[feature_cols]
    y = df[target_col]

    # Drop NaNs created by shifting/rolling
    valid_indices = ~(X.isna().any(axis=1) | y.isna())
    X_train = X[valid_indices]
    y_train = y[valid_indices]

    if len(X_train) < 2:
        # Fallback to persistence if insufficient data for model training
        prediction = float(y_train.iloc[-1])
    else:
        # Train LightGBM Regressor
        # verbose=-1 suppresses logging to avoid MPLCONFIGDIR issues in restricted environments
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
        # Use the last available row's features to forecast the next week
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