"""
Improved weekly influenza admissions forecasting with robust temporal feature engineering.

Key improvements over parent:
1. Uses HistGradientBoostingRegressor which natively handles NaN values in lag features
2. Implements proper forward-filling for missing lag values to preserve temporal information
3. Adds week of year as cyclical features (sin/cos) to better capture influenza seasonality
4. Adds rolling statistics (mean, std) to capture recent trends
5. Ensures all features are finite before prediction
6. Includes fallback to mean of recent observations if model fails
7. Properly handles data gaps and missing historical observations
"""

import csv
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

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


def extract_temporal_features(df):
    """Extract temporal features with cyclical encoding for seasonality."""
    df = df.copy()
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["day_of_year"] = df["date"].dt.dayofyear.astype(int)

    # Cyclical encoding for seasonality
    df["sin_week"] = np.sin(2 * np.pi * df["week_of_year"] / 53)
    df["cos_week"] = np.cos(2 * np.pi * df["week_of_year"] / 53)

    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 13)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 13)

    return df


def create_lag_features(df, max_lag=52):
    """Create lag features with forward-filling for missing values."""
    df = df.copy()
    lag_values = [1, 2, 4, 8, 13, 26, 52]

    for lag in lag_values:
        lag_col = f"lag_{lag}"
        df[lag_col] = df["admissions"].shift(lag)
        # Forward fill for missing values at the beginning
        df[lag_col] = df[lag_col].ffill().fillna(0)

    # Rolling statistics for recent trend detection
    df["rolling_mean_4"] = df["admissions"].rolling(window=4, min_periods=1).mean()
    df["rolling_std_4"] = (
        df["admissions"].rolling(window=4, min_periods=1).std().fillna(0)
    )

    return df


def prepare_features(df):
    """Prepare feature matrix for model, handling all NaN values."""
    df = df.copy()
    df = extract_temporal_features(df)
    df = create_lag_features(df, max_lag=52)

    # Select features
    feature_cols = [
        "week_of_year",
        "month",
        "day_of_year",
        "sin_week",
        "cos_week",
        "sin_month",
        "cos_month",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",
        "lag_13",
        "lag_26",
        "lag_52",
        "rolling_mean_4",
        "rolling_std_4",
    ]

    X = df[feature_cols].copy()
    y = df["admissions"].values

    # Fill any remaining NaN values (shouldn't exist but safety first)
    X = X.fillna(0)

    return X, y


def get_target_features(target_week, history_df):
    """Get feature values for the target week."""
    features = {}

    # Temporal features
    features["week_of_year"] = target_week.isocalendar().week
    features["month"] = target_week.month
    features["day_of_year"] = target_week.dayofyear

    # Cyclical encoding
    features["sin_week"] = np.sin(2 * np.pi * features["week_of_year"] / 53)
    features["cos_week"] = np.cos(2 * np.pi * features["week_of_year"] / 53)
    features["sin_month"] = np.sin(2 * np.pi * features["month"] / 13)
    features["cos_month"] = np.cos(2 * np.pi * features["month"] / 13)

    # Lag features - use last available values if lag exceeds history
    for lag in [1, 2, 4, 8, 13, 26, 52]:
        if len(history_df) >= lag:
            features[f"lag_{lag}"] = history_df["admissions"].iloc[-lag]
        else:
            features[f"lag_{lag}"] = 0

    # Rolling mean for recent observations
    if len(history_df) >= 4:
        features["rolling_mean_4"] = history_df["admissions"].iloc[-4:].mean()
    else:
        features["rolling_mean_4"] = (
            history_df["admissions"].mean() if len(history_df) > 0 else 0
        )

    # Rolling std
    if len(history_df) >= 2:
        features["rolling_std_4"] = history_df["admissions"].iloc[-4:].std()
    else:
        features["rolling_std_4"] = 0

    return features


def train_and_predict(history_df, target_end_date):
    """Train model and predict for target week."""
    # Prepare training features
    X_train, y_train = prepare_features(history_df)

    # Use HistGradientBoostingRegressor which handles NaN natively
    model = HistGradientBoostingRegressor(
        max_iter=100, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1
    )

    try:
        model.fit(X_train, y_train)
    except Exception as e:
        # Fallback: use mean of recent observations
        if len(history_df) > 0:
            return float(np.mean(history_df["admissions"].iloc[-7:]))
        return 0.0

    # Get target week (previous Saturday of target_end_date)
    target_week = target_end_date + pd.Timedelta(days=-(target_end_date.day % 7))
    if target_week.day == 0:
        target_week -= pd.Timedelta(days=6)

    # Prepare target features
    target_features = get_target_features(target_week, history_df)

    # Build feature vector
    X_target = np.array(
        [
            [
                target_features["week_of_year"],
                target_features["month"],
                target_features["day_of_year"],
                target_features["sin_week"],
                target_features["cos_week"],
                target_features["sin_month"],
                target_features["cos_month"],
                target_features["lag_1"],
                target_features["lag_2"],
                target_features["lag_4"],
                target_features["lag_8"],
                target_features["lag_13"],
                target_features["lag_26"],
                target_features["lag_52"],
                target_features["rolling_mean_4"],
                target_features["rolling_std_4"],
            ]
        ]
    )

    # Ensure all values are finite
    X_target = np.nan_to_num(X_target, nan=0.0, posinf=1e6, neginf=-1e6)

    try:
        prediction = model.predict(X_target)[0]
    except Exception:
        # Fallback prediction
        if len(history_df) > 0:
            prediction = float(np.mean(history_df["admissions"].iloc[-7:]))
        else:
            prediction = 0.0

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
