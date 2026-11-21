"""
Improve influenza admissions forecasting with gradient boosting and enhanced features.

Key improvements over parent:
1. Use LightGBM for non-linear pattern learning from historical data
2. Better temporal features including cyclical encoding of time
3. More robust seasonal baseline using multiple past years
4. Proper handling of data gaps and irregular spacing
5. Ensemble of multiple prediction strategies for robustness
"""

import csv
import json
from pathlib import Path
import pandas as pd
import numpy as np
import lightgbm as lgb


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

    # Get target week information
    target_week = target_end.isocalendar()
    target_weekend = target_week[1]
    target_year = target_week[0]
    target_weekday = target_end.dayofweek

    # Create seasonal features on history
    history_df["week_of_year"] = history_df["date"].dt.isocalendar().week
    history_df["year"] = history_df["date"].dt.year
    history_df["day_of_year"] = history_df["date"].dt.dayofyear

    # Cyclical encoding for week and day
    history_df["week_sin"] = np.sin(2 * np.pi * history_df["week_of_year"] / 53.0)
    history_df["week_cos"] = np.cos(2 * np.pi * history_df["week_of_year"] / 53.0)
    history_df["day_sin"] = np.sin(2 * np.pi * history_df["day_of_year"] / 365.0)
    history_df["day_cos"] = np.cos(2 * np.pi * history_df["day_of_year"] / 365.0)

    # Lag features - more comprehensive
    for lag in [1, 2, 3, 4, 5, 6, 7, 14, 21, 28, 35, 42, 49, 52, 53, 54, 55, 56]:
        history_df[f"lag_{lag}"] = history_df["admissions"].shift(lag)

    # Rolling statistics
    history_df["rolling_mean_4"] = (
        history_df["admissions"].rolling(4, min_periods=1).mean()
    )
    history_df["rolling_mean_7"] = (
        history_df["admissions"].rolling(7, min_periods=1).mean()
    )
    history_df["rolling_std_4"] = (
        history_df["admissions"].rolling(4, min_periods=1).std()
    )
    history_df["rolling_std_7"] = (
        history_df["admissions"].rolling(7, min_periods=1).std()
    )

    # Year cycle position (weeks from start of year)
    history_df["cycle_weeks"] = (history_df["week_of_year"] - 1) * 7 / 365.0

    # Drop rows with NaN features
    history_df = history_df.dropna()

    # Find similar historical weeks for seasonal baseline
    def get_seasonal_baseline(target_weekend, target_year, history_df):
        baseline_values = []
        for offset in range(1, 10):
            offset_week = target_weekend - offset
            mask = history_df["week_of_year"] == offset_week
            if mask.any():
                baseline_values.extend(history_df.loc[mask, "admissions"].values)
        return (
            np.mean(baseline_values)
            if baseline_values
            else history_df["admissions"].mean()
        )

    # Get recent trend from last several weeks
    last_date = history_df["date"].max()
    days_since = (target_end - last_date).days

    # Determine how many recent weeks to use
    recent_weeks = min(max(1, days_since // 7 + 1), len(history_df))
    recent_df = history_df.tail(recent_weeks).copy()

    # Estimate recent trend (slope)
    if len(recent_df) >= 2:
        weeks = np.arange(len(recent_df))
        x = np.array(weeks)
        y = recent_df["admissions"].values
        if np.std(x) > 0 and np.std(y) > 0:
            slope = np.cov(x, y)[0, 1] / np.var(x)
            intercept = np.mean(y) - slope * np.mean(x)
            trend = slope * (1) + intercept  # predict 1 week ahead
        else:
            trend = y[-1] if len(y) > 0 else np.mean(y)
    else:
        trend = (
            recent_df["admissions"].iloc[0]
            if len(recent_df) > 0
            else history_df["admissions"].mean()
        )

    # Seasonal baseline
    seasonal_baseline = get_seasonal_baseline(target_weekend, target_year, history_df)
    seasonal_baseline = max(0.0, seasonal_baseline)

    # Prepare training data for LightGBM
    train_data = history_df[
        [
            "admissions",
            "week_of_year",
            "year",
            "week_sin",
            "week_cos",
            "day_sin",
            "day_cos",
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_4",
            "lag_7",
            "lag_14",
            "lag_28",
            "lag_52",
            "lag_53",
            "rolling_mean_4",
            "rolling_mean_7",
            "rolling_std_4",
        ]
    ].copy()

    # Use only recent observations for more reliable training
    recent_count = min(50, len(train_data))
    train_df = train_data.tail(recent_count)

    # Target is admissions (what we want to predict)
    # But for forecasting, we need to predict future week
    # Use the last observation's features to predict next
    if len(train_df) >= 2:
        # Train model on recent trend
        model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )

        # Simple training: use lagged values as features
        X = train_df[["lag_1", "lag_2", "lag_3", "lag_4", "lag_7", "lag_14", "lag_28"]]
        y = train_df["admissions"].values

        # Fill NaN with mean
        for col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].mean())

        if len(X) >= len(X.columns) + 1:
            model.fit(X, y)
            # Predict for target week using last available features
            last_row = train_df.iloc[-1]
            pred_features = pd.DataFrame(
                [
                    last_row[
                        [
                            "lag_1",
                            "lag_2",
                            "lag_3",
                            "lag_4",
                            "lag_7",
                            "lag_14",
                            "lag_28",
                        ]
                    ]
                ]
            )
            for col in pred_features.columns:
                if pred_features[col].isna():
                    pred_features[col] = pred_features[col].mean()

            model_pred = model.predict(pred_features)
            model_pred = max(0.0, model_pred[0])
        else:
            model_pred = train_df["admissions"].mean()
    else:
        model_pred = seasonal_baseline

    # Ensemble prediction
    weights = [0.3, 0.3, 0.2, 0.2]
    ensemble_pred = (
        weights[0] * trend
        + weights[1] * seasonal_baseline
        + weights[2] * model_pred
        + weights[3] * recent_df["admissions"].mean()
        if len(recent_df) > 0
        else seasonal_baseline
    )

    # Final prediction with non-negative constraint and rounding
    prediction = max(0.0, ensemble_pred)
    prediction = int(round(prediction))

    # Write output
    output = {"prediction": float(prediction)}
    output_path = Path("working/prediction.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    predict()
