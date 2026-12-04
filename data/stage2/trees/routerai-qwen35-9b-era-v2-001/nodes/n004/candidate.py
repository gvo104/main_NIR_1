"""
Improved Influenza Forecasting Model:
Enhances the parent Ridge Regression with:
1. Sine/cosine seasonal encoding for circular week representation (better captures seasonality than raw week numbers)
2. Lag features from historical admissions (previous 4-5 weeks) to capture autoregressive patterns
3. LightGBM for non-linear pattern learning (more robust than linear models for time series)
4. Robust handling of weekly data gaps through relative lag indexing
5. Additional features: year, month, and trend indicators for better temporal context
This approach captures both cyclical seasonality and temporal dependencies while maintaining robustness to irregular data availability.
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

    # Sort by date
    history_df = history_df.sort_values("date").reset_index(drop=True)

    # Feature Engineering
    history_df["date_ord"] = history_df["date"].astype("int64") // 10**9
    history_df["date_ord"] = pd.to_datetime(history_df["date"]).apply(
        lambda x: x.toordinal()
    )
    history_df["week"] = history_df["date"].dt.isocalendar().week.astype(int)
    history_df["year"] = history_df["date"].dt.year.astype(int)
    history_df["month"] = history_df["date"].dt.month.astype(int)

    # Sine/cosine seasonal encoding for better circular representation
    history_df["sin_week"] = np.sin(2 * np.pi * history_df["week"] / 52)
    history_df["cos_week"] = np.cos(2 * np.pi * history_df["week"] / 52)
    history_df["sin_month"] = np.sin(2 * np.pi * history_df["month"] / 12)
    history_df["cos_month"] = np.cos(2 * np.pi * history_df["month"] / 12)

    # Trend feature (days from first observation)
    history_df["days_from_start"] = (
        history_df["date_ord"] - history_df["date_ord"].min()
    )

    # Lag features (previous weeks' admissions)
    # We'll create lag features that are relative to position in sorted data
    # This helps capture autoregressive patterns without assuming consecutive weeks
    for lag in [1, 2, 3, 4, 5]:
        history_df[f"lag_{lag}"] = history_df["admissions"].shift(lag)

    # Rolling statistics (for capturing recent trends)
    for window in [3, 4, 5]:
        history_df[f"rolling_mean_{window}"] = (
            history_df["admissions"]
            .shift(1)
            .rolling(window=window, min_periods=1)
            .mean()
        )
        history_df[f"rolling_std_{window}"] = (
            history_df["admissions"]
            .shift(1)
            .rolling(window=window, min_periods=1)
            .std()
        )

    # Target Week Position
    target_week = target_date.isocalendar()[1]
    target_year = target_date.year

    # Calculate position of target week relative to historical data
    # Find the week number range in history
    min_week = history_df["week"].min()
    max_week = history_df["week"].max()
    min_year = history_df["year"].min()
    max_year = history_df["year"].max()

    # Distance from last observation
    last_date = history_df["date"].max()
    days_since_last = (target_date - last_date).days

    # Create target features
    X_target = np.array(
        [
            [
                target_date.toordinal(),
                target_week,
                target_year,
                np.sin(2 * np.pi * target_week / 52),
                np.cos(2 * np.pi * target_week / 52),
                np.sin(2 * np.pi * target_year / 12),
                np.cos(2 * np.pi * target_year / 12),
                days_since_last,
                0.0,
            ]
            * 6  # Lag features will be 0 for target (no future data)
        ]
    )

    # Train LightGBM model
    lgb_train = lgb.Dataset(
        history_df.drop(columns=["admissions"]),
        label=history_df["admissions"].astype(float),
    )

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )

    model.fit(lgb_train, eval_set=[lgb_train], verbose=False)

    # Prediction
    pred_float = model.predict(X_target)[0]

    # Ensure non-negative and reasonable
    prediction = max(0, int(round(pred_float)))

    # Write Output
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"prediction": prediction}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
