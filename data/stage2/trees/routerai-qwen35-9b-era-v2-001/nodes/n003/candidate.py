"""
Improve weekly influenza admissions forecasting by incorporating temporal features
and using regression-based prediction instead of simple last-value copy.

Key improvements over parent:
1. Extracts seasonal features (week of year, month, day of year) from dates
2. Uses lag features to capture temporal patterns and trends
3. Applies Ridge regression model trained on historical patterns
4. Handles seasonal influenza patterns better than naive last-value forecast
5. Includes intercept and lag features to capture mean and recent trends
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


def extract_features(df):
    df = df.copy()
    df["week_of_year"] = df["date"].dt.isocalendar().week
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["week_of_year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df


def create_lag_features(df, max_lag=52):
    df = df.copy()
    for lag in [1, 2, 4, 8, 13, 26, 52]:
        df[f"lag_{lag}"] = df["admissions"].shift(lag)
    return df


def train_and_predict(history_df, target_end_date):
    history_df = extract_features(history_df)
    history_df = create_lag_features(history_df, max_lag=52)

    X = history_df[
        ["week_of_year", "month", "day_of_year"]
        + [f"lag_{lag}" for lag in [1, 2, 4, 8, 13, 26, 52]]
    ]
    y = history_df["admissions"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Ridge(alpha=1.0)
    model.fit(X_scaled, y)

    # Find most recent Saturday <= issue_date
    last_date = history_df["date"].max()
    target_week = target_end_date + pd.Timedelta(days=-(target_end_date.day % 7))
    if target_week.day == 0:
        target_week -= pd.Timedelta(days=6)

    # Extract target features for prediction
    target_features = {
        "week_of_year": target_week.isocalendar().week,
        "month": target_week.month,
        "day_of_year": target_week.dayofyear,
    }

    for lag in [1, 2, 4, 8, 13, 26, 52]:
        target_features[f"lag_{lag}"] = (
            history_df["admissions"].iloc[-lag] if len(history_df) >= lag else 0
        )

    X_target = [target_features[feature] for feature in target_features.keys()]
    X_target_scaled = scaler.transform(X_target)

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
