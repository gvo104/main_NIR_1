```python
"""
Improve weekly influenza admissions forecasting by incorporating temporal features
and using regression-based prediction instead of simple last-value copy.

Key improvements over parent:
1. Extracts seasonal features (week of year, month, day of year) from dates
2. Uses lag features to capture temporal patterns and trends
3. Handles NaN values from lag features by filling with 0 for rows with insufficient history
4. Applies Ridge regression model trained on historical patterns
5. Ensures all features are finite before training to prevent sklearn errors
"""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

input_dir = Path("input")
history_path = input_dir / "history.csv"
task_path = input_dir / "task.json"
working_dir = Path("working")
prediction_path = working_dir / "prediction.json"


def load_data():
    history = []
    with history_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            history.append(row)
    if not history:
        raise ValueError("history is empty")
    history_df = pd.DataFrame(history)
    history_df["date"] = pd.to_datetime(history_df["date"])
    history_df = history_df.sort_values("date").reset_index(drop=True)
    task = json.loads(task_path.read_text(encoding="utf-8"))
    target_end_date = pd.to_datetime(task["target_end_date"])
    return history_df, task, target_end_date


def extract_seasonal_features(df):
    df = df.copy()
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["day_of_year"] = df["date"].dt.dayofyear.astype(int)
    return df


def create_lag_features(df, max_lag=52):
    df = df.copy()
    for lag in [1, 2, 4, 8, 13, 26, 52]:
        df[f"lag_{lag}"] = df["admissions"].shift(lag).fillna(0)
    return df


def get_target_week(target_end_date):
    """Get the target Saturday based on target_end_date"""
    # target_end_date should be a Saturday, but handle edge cases
    # Work backwards to find the most recent Saturday on or before target_end_date
    day_offset = target_end_date.day
    if day_offset == 0:
        target_week = target_end_date - pd.Timedelta(days=7)
    else:
        target_week = target_end_date - pd.Timedelta(days=(day_offset - 1) % 7)
    return target_week


def train_and_predict(history_df, target_end_date):
    history_df = extract_seasonal_features(history_df)
    history_df = create_lag_features(history_df, max_lag=52)

    # Define feature columns
    feature_cols = [
        "week_of_year", "month", "day_of_year"
    ] + [f"lag_{lag}" for lag in [1, 2, 4, 8, 13, 26, 52]]
    
    # Ensure all features are numeric and finite
    X = history_df[feature_cols].copy()
    y = history_df["admissions"].copy()
    
    # Fill any remaining NaN values (shouldn't exist after lag filling, but be safe)
    X = X.fillna(0)
    
    # Ensure we have data to train on
    if len(X) == 0:
        return 0.0
    
    # Filter out any rows with non-finite values
    mask = np.all(np.isfinite(X), axis=1)
    X = X[mask]
    y = y[mask]
    
    if len(X) == 0:
        return 0.0
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Ridge regression model
    model = Ridge(alpha=1.0)
    model.fit(X_scaled, y)

    # Get target week
    target_week = get_target_week(target_end_date)
    
    # Extract target features for prediction
    target_features = {}
    target_features["week_of_year"] = target_week.isocalendar().week
    target_features["month"] = target_week.month
    target_features["day_of_year"] = target_week.dayofyear

    for lag in [1, 2, 4, 8, 13, 26, 52]:
        if len(history_df) >= lag:
            target_features[f"lag_{lag}"] = history_df["admissions"].iloc[-lag]
        else:
            target_features[f"lag_{lag}"] = 0

    # Create prediction row
    X_target = np.array([[target_features[col] for col in feature_cols]])
    
    # Fill any NaN in target features
    X_target = np.nan_to_num(X_target, nan=0.0)
    
    # Scale target features using training scaler
    X_target_scaled = scaler.transform(X_target)
    
    # Make prediction
    prediction = model.predict(X_target_scaled)[0]
    
    # Ensure non-negative finite prediction
    prediction = max(0.0, min(float(prediction), 1e6))
    return prediction


def main():
    history_df, task, target_end_date = load_data()
    prediction = train_and_predict(history_df, target_end_date)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```