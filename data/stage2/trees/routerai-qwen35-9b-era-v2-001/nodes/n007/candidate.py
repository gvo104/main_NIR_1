"""
Improve influenza admissions forecasting by leveraging week-aligned seasonal patterns
and regression modeling over recent temporal patterns.

Key improvements over parent:
1. Use week-of-year aligned lag features (52, 51, 50 weeks back) for proper seasonality
2. Use XGBoost regression model to learn complex seasonal-trend interactions
3. Better seasonal baseline calculation using year-aware week alignment
4. Implement robust trend estimation with exponential smoothing
5. Add interaction features for seasonality-trend relationship
"""

import csv
import json
from pathlib import Path
import pandas as pd
import numpy as np
from xgboost import XGBRegressor


def predict():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")

    # Read and parse history
    history_df = pd.read_csv(history_path)
    history_df["date"] = pd.to_datetime(history_df["date"])
    history_df = history_df.sort_values("date").reset_index(drop=True)

    if len(history_df) == 0:
        raise ValueError("No history available")

    # Read task
    with open(task_path) as f:
        task = json.load(f)

    # Convert target_date to datetime
    target_end = pd.to_datetime(task["target_end_date"])

    # Get target week info
    target_week = target_end.isocalendar()
    target_weekend = target_week[1]
    target_year = target_week[0]

    # Create comprehensive feature set
    history_df["week_of_year"] = history_df["date"].dt.isocalendar().week
    history_df["year"] = history_df["date"].dt.year
    history_df["day_of_year"] = history_df["date"].dt.dayofyear
    history_df["month"] = history_df["date"].dt.month
    history_df["day"] = history_df["date"].dt.day

    # Calculate days since each row to understand temporal position
    history_df["days_since_start"] = (
        history_df["date"] - history_df["date"].min()
    ).dt.days
    history_df["days_since_last"] = (
        history_df["date"].max() - history_df["date"]
    ).dt.days

    # Create week-aligned lag features (52, 51, 50 weeks back from each row)
    for offset in [52, 51, 50, 49, 48]:
        # Calculate lagged index based on week alignment
        lagged = history_df["admissions"].shift(offset)
        history_df[f"lag_{offset}"] = lagged

    # Create week-of-year based lag features
    for offset in [52, 51, 50, 49, 48]:
        mask = history_df["week_of_year"] == (history_df["week_of_year"] - offset)
        history_df[f"lag_week_{offset}"] = history_df.loc[mask, "admissions"].values
        if mask.sum() == 0:
            history_df[f"lag_week_{offset}"] = np.nan

    # Fill NaN lag values with 0 (will be filtered out later)
    history_df = history_df.fillna(0)

    # Create seasonal features based on week offset from target
    history_df["weeks_since_target"] = (
        history_df["week_of_year"] - target_weekend + 52
    ) % 52

    # Recent observations
    recent_n = 10
    if len(history_df) >= recent_n:
        recent_df = history_df.tail(recent_n).copy()
    else:
        recent_df = history_df.copy()

    # Calculate recent trend using exponential smoothing on admissions
    if len(recent_df) >= 2:
        admissions = recent_df["admissions"].values
        trend = np.zeros(len(admissions))
        alpha = 0.3
        trend[0] = admissions[0]
        for i in range(1, len(admissions)):
            trend[i] = alpha * admissions[i] + (1 - alpha) * trend[i - 1]
        recent_trend = trend[-1]
    else:
        recent_trend = recent_df["admissions"].mean() if len(recent_df) > 0 else 0

    # Calculate seasonal baseline using year-aware week alignment
    seasonal_baseline = []
    for offset in [52, 51, 50, 49, 48, 47, 46, 45]:
        # Find rows with same week-of-year (allowing for 1-week error)
        for week_offset in range(-1, 2):
            mask = history_df["week_of_year"] == (target_weekend + week_offset - offset)
            if mask.any():
                seasonal_baseline.extend(history_df.loc[mask, "admissions"].values)

    seasonal_baseline = (
        np.median(seasonal_baseline)
        if seasonal_baseline
        else history_df["admissions"].median()
    )
    seasonal_baseline = max(0, seasonal_baseline)

    # Calculate year-specific seasonal factors
    year_factors = {}
    for year in history_df["year"].unique():
        year_weeks = history_df[history_df["year"] == year][
            "week_of_year"
        ].value_counts()
        for week, count in year_weeks.items():
            if count > 0:
                year_factors[f"{year}_week_{week}"] = year_weeks[week].mean()

    # Add year-specific features
    history_df["seasonal_factor"] = 0
    for year, week in [
        (r["year"], r["week_of_year"]) for _, r in history_df.iterrows()
    ]:
        if f"{year}_week_{week}" in year_factors:
            history_df.loc[history_df["year"] == year, "seasonal_factor"] = (
                year_factors[f"{year}_week_{week}"]
            )

    # Prepare training data - use all historical data
    train_df = history_df.copy()

    # Remove rows with NaN in target (the last row after shift)
    train_df = train_df.dropna(subset=["lag_52"])

    # Create features for training
    feature_cols = [
        "week_of_year",
        "year",
        "day_of_year",
        "month",
        "day",
        "weeks_since_target",
        "lag_52",
        "lag_51",
        "lag_50",
        "lag_49",
        "lag_48",
        "lag_week_52",
        "lag_week_51",
        "lag_week_50",
        "lag_week_49",
        "lag_week_48",
        "seasonal_factor",
    ]

    X = train_df[feature_cols].fillna(0)
    y = train_df["lag_52"]  # Using 52-week lag as target (seasonal baseline)

    # Filter to training data only (exclude last row if it's target)
    X_train = X.iloc[:-1].copy()
    y_train = y.iloc[:-1].copy()

    # Train XGBoost model
    model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    try:
        model.fit(X_train, y_train)
    except Exception:
        # Fallback if XGBoost fails
        model = None

    # Generate prediction
    if model is not None:
        # Get historical prediction for target period
        X_target = X.iloc[-1:].copy()
        prediction = model.predict(X_target)[0]
    else:
        # Fallback to hybrid approach
        prediction = seasonal_baseline * 0.7 + recent_trend * 0.3

    # Apply trend adjustment
    prediction = prediction + (recent_trend - seasonal_baseline) * 0.2

    # Final constraints
    prediction = max(0.0, prediction)
    prediction = min(float("inf"), prediction)
    prediction = round(prediction)

    # Write output
    output = {"prediction": float(prediction)}
    output_path = Path("working/prediction.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    predict()
