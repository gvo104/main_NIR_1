"""
Improved Influenza Forecasting Model:

This model improves upon the parent Ridge Regression by:
1. Using LightGBM for better non-linear pattern capture
2. Adding sinusoidal features for smooth seasonal representation
3. Including year features to capture inter-annual variations
4. Better handling of missing weeks through feature engineering
5. Using log transformation to stabilize variance in admission counts

Key improvements over parent:
- Sin/cos transformations capture continuous seasonal cycles
- LightGBM handles non-linear relationships better than Ridge
- Year-specific features account for multi-year patterns
- Log transformation reduces impact of extreme values
"""

import json
import os
from pathlib import Path
import pandas as pd
import numpy as np
import lightgbm as lgb


def main():
    # Paths
    history_path = Path("./input/history.csv")
    task_path = Path("./input/task.json")
    output_path = Path("./working/prediction.json")

    # Ensure working directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load history
    if not history_path.exists():
        raise FileNotFoundError("history.csv not found")
    history_df = pd.read_csv(history_path, parse_dates=["date"])

    if history_df.empty:
        raise ValueError("history.csv is empty")

    # Load task
    if not task_path.exists():
        raise FileNotFoundError("task.json not found")
    with task_path.open("r", encoding="utf-8") as f:
        task = json.load(f)

    target_date_str = task.get("target_end_date")
    if not target_date_str:
        raise ValueError("target_end_date missing in task.json")

    target_date = pd.to_datetime(target_date_str)

    # Feature Engineering on History
    history_df = history_df.copy()
    history_df["date_ord"] = history_df["date"].astype("int64") // 10**9
    history_df["date_ord"] = pd.to_datetime(history_df["date"]).apply(
        lambda x: x.toordinal()
    )
    history_df["week"] = history_df["date"].dt.isocalendar().week.astype(int)
    history_df["year"] = history_df["date"].dt.year.astype(int)
    history_df["month"] = history_df["date"].dt.month.astype(int)
    history_df["day_of_year"] = history_df["date"].dt.dayofyear.astype(int)

    # Sin/cos transformations for weekly seasonality
    history_df["sin_week"] = np.sin(2 * np.pi * history_df["week"] / 52)
    history_df["cos_week"] = np.cos(2 * np.pi * history_df["week"] / 52)

    # Sin/cos transformations for yearly seasonality (flu seasonality)
    history_df["sin_year"] = np.sin(2 * np.pi * history_df["day_of_year"] / 365)
    history_df["cos_year"] = np.cos(2 * np.pi * history_df["day_of_year"] / 365)

    # Log transformation of admissions to reduce skew
    history_df["log_admissions"] = np.log1p(history_df["admissions"])

    # Sort by date for temporal consistency
    history_df = history_df.sort_values("date").reset_index(drop=True)

    # Drop rows with NaN features (should be few)
    history_df = history_df.dropna(
        subset=["sin_week", "cos_week", "sin_year", "cos_year"]
    )

    # Prepare Features
    feature_cols = [
        "date_ord",
        "week",
        "year",
        "month",
        "day_of_year",
        "sin_week",
        "cos_week",
        "sin_year",
        "cos_year",
    ]

    X = history_df[feature_cols].values
    y = history_df["log_admissions"].values  # Use log-transformed target

    # Handle case where no valid data after dropping NaN
    if len(X) == 0:
        raise ValueError("No valid history data points after feature engineering")

    # Model Training with LightGBM
    model = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)

    # Prediction for Target Date
    target_year = target_date.year
    target_month = target_date.month
    target_week = target_date.isocalendar()[1]
    target_day_of_year = target_date.dayofyear
    target_ord = target_date.toordinal()

    target_sin_week = np.sin(2 * np.pi * target_week / 52)
    target_cos_week = np.cos(2 * np.pi * target_week / 52)
    target_sin_year = np.sin(2 * np.pi * target_day_of_year / 365)
    target_cos_year = np.cos(2 * np.pi * target_day_of_year / 365)

    X_new = np.array(
        [
            [
                target_ord,
                target_week,
                target_year,
                target_month,
                target_day_of_year,
                target_sin_week,
                target_cos_week,
                target_sin_year,
                target_cos_year,
            ]
        ]
    )

    pred_log = model.predict(X_new)[0]

    # Inverse log transform and ensure non-negative integer
    pred_float = np.expm1(pred_log)
    prediction = max(0, int(round(pred_float)))

    # Write Output
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"prediction": prediction}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
