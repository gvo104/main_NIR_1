"""
Improve influenza admissions forecasting using LightGBM with enhanced seasonal
feature engineering, multiple seasonal baselines, and ensemble combination.

Key improvements over parent:
1. Use LightGBM for non-linear pattern recognition with historical patterns
2. Create richer seasonal features (month, day_of_year, week_of_year, year)
3. Implement multiple seasonal baselines with year-over-year variability
4. Better handle gaps between observations and target date
5. Use ensemble combining model prediction with seasonal baseline
6. Add interaction features for year and season
7. Include rolling statistics for recent trend detection
8. Better lag feature spacing (7, 14, 28, 52, 53, 54, 55 weeks)
"""

import csv
import json
from pathlib import Path
import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime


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

    # Create comprehensive temporal features
    history_df["week_of_year"] = history_df["date"].dt.isocalendar().week
    history_df["year"] = history_df["date"].dt.year
    history_df["month"] = history_df["date"].dt.month
    history_df["day_of_year"] = history_df["date"].dt.dayofyear
    history_df["is_winter"] = (history_df["month"].isin([11, 12, 1, 2, 3])).astype(int)
    history_df["is_peak_season"] = (
        (history_df["month"] >= 10) & (history_df["month"] <= 4)
    ).astype(int)

    target_week = target_end.isocalendar()
    target_weekend = target_week[1]
    target_year = target_week[0]

    # Create target features for prediction
    target_features = pd.DataFrame(
        {
            "week_of_year": [target_weekend],
            "year": [target_year],
            "month": [target_end.month],
            "day_of_year": [target_end.dayofyear],
            "is_winter": [1 if target_end.month in [11, 12, 1, 2, 3] else 0],
            "is_peak_season": [1 if 10 <= target_end.month <= 4 else 0],
        }
    )

    # Calculate time-based features
    last_date = history_df["date"].max()
    days_to_target = (target_end - last_date).days
    weeks_to_target = days_to_target / 7

    # Create lag features with better spacing
    history_df["lag_1"] = history_df["admissions"].shift(1)
    history_df["lag_2"] = history_df["admissions"].shift(2)
    history_df["lag_3"] = history_df["admissions"].shift(3)
    history_df["lag_7"] = history_df["admissions"].shift(7)
    history_df["lag_14"] = history_df["admissions"].shift(14)
    history_df["lag_28"] = history_df["admissions"].shift(28)
    history_df["lag_52"] = history_df["admissions"].shift(52)
    history_df["lag_53"] = history_df["admissions"].shift(53)
    history_df["lag_54"] = history_df["admissions"].shift(54)
    history_df["lag_55"] = history_df["admissions"].shift(55)

    # Create rolling statistics
    history_df["rolling_mean_4"] = (
        history_df["admissions"].rolling(window=4, min_periods=1).mean()
    )
    history_df["rolling_mean_7"] = (
        history_df["admissions"].rolling(window=7, min_periods=1).mean()
    )
    history_df["rolling_std_7"] = (
        history_df["admissions"].rolling(window=7, min_periods=2).std().fillna(0)
    )

    # Calculate year-over-year comparison
    history_df["yoy_change"] = history_df["admissions"] - history_df["lag_52"]
    history_df["yoy_change"] = history_df["yoy_change"].fillna(0)

    # Calculate seasonal strength (coefficient of variation in same-week previous years)
    seasonal_windows = []
    for offset in range(50, 56):
        mask = history_df["week_of_year"] == (target_weekend - offset)
        if mask.any():
            seasonal_windows.extend(history_df.loc[mask, "admissions"].values)

    if len(seasonal_windows) >= 2:
        seasonal_std = np.std(seasonal_windows)
        seasonal_mean = np.mean(seasonal_windows)
        seasonal_cv = seasonal_std / (seasonal_mean + 1e-6) if seasonal_mean > 0 else 0
    else:
        seasonal_cv = 0

    # Prepare training data - use rows where we have enough lag features
    train_features = []
    train_labels = []

    for i in range(len(history_df)):
        row = history_df.iloc[i]
        if pd.isna(row["lag_1"]) or pd.isna(row["lag_2"]) or pd.isna(row["lag_3"]):
            continue

        features = {
            "admissions": row["admissions"],
            "week_of_year": row["week_of_year"],
            "year": row["year"],
            "month": row["month"],
            "day_of_year": row["day_of_year"],
            "is_winter": row["is_winter"],
            "is_peak_season": row["is_peak_season"],
            "lag_1": row["lag_1"],
            "lag_2": row["lag_2"],
            "lag_3": row["lag_3"],
            "lag_7": row["lag_7"] if not pd.isna(row["lag_7"]) else 0,
            "lag_14": row["lag_14"] if not pd.isna(row["lag_14"]) else 0,
            "lag_28": row["lag_28"] if not pd.isna(row["lag_28"]) else 0,
            "lag_52": row["lag_52"] if not pd.isna(row["lag_52"]) else 0,
            "lag_53": row["lag_53"] if not pd.isna(row["lag_53"]) else 0,
            "lag_54": row["lag_54"] if not pd.isna(row["lag_54"]) else 0,
            "lag_55": row["lag_55"] if not pd.isna(row["lag_55"]) else 0,
            "rolling_mean_4": row["rolling_mean_4"],
            "rolling_mean_7": row["rolling_mean_7"],
            "rolling_std_7": row["rolling_std_7"],
            "yoy_change": row["yoy_change"],
        }

        train_features.append(
            [
                features[k]
                for k in [
                    "admissions",
                    "week_of_year",
                    "year",
                    "month",
                    "day_of_year",
                    "is_winter",
                    "is_peak_season",
                    "lag_1",
                    "lag_2",
                    "lag_3",
                    "lag_7",
                    "lag_14",
                    "lag_28",
                    "lag_52",
                    "lag_53",
                    "lag_54",
                    "lag_55",
                    "rolling_mean_4",
                    "rolling_mean_7",
                    "rolling_std_7",
                    "yoy_change",
                ]
            ]
        )
        train_labels.append(row["admissions"])

    X = np.array(train_features)
    y = np.array(train_labels)

    # Fallback prediction if not enough training data
    if len(X) < 5:
        # Use seasonal baseline only
        seasonal_baseline = []
        for offset in [52, 51, 50, 49, 48]:
            mask = history_df["week_of_year"] == (target_weekend - offset)
            if mask.any():
                seasonal_baseline.extend(history_df.loc[mask, "admissions"].values)

        seasonal_baseline = (
            np.mean(seasonal_baseline)
            if seasonal_baseline
            else history_df["admissions"].mean()
        )
        seasonal_baseline = max(0.0, seasonal_baseline)
        prediction = seasonal_baseline
    else:
        # Train LightGBM model
        lgb_train = lgb.Dataset(X, y)
        params = {
            "objective": "regression",
            "metric": "mae",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "seed": 42,
        }

        clf = lgb.train(params, lgb_train, num_boost_round=100, valid_sets=[lgb_train])

        # Predict for target week
        target_features_array = np.array(
            [
                [
                    target_features["week_of_year"].iloc[0],
                    target_features["year"].iloc[0],
                    target_features["month"].iloc[0],
                    target_features["day_of_year"].iloc[0],
                    target_features["is_winter"].iloc[0],
                    target_features["is_peak_season"].iloc[0],
                    (
                        target_features["lag_1"].iloc[0]
                        if pd.isna(target_features["lag_1"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_2"].iloc[0]
                        if pd.isna(target_features["lag_2"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_3"].iloc[0]
                        if pd.isna(target_features["lag_3"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_7"].iloc[0]
                        if pd.isna(target_features["lag_7"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_14"].iloc[0]
                        if pd.isna(target_features["lag_14"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_28"].iloc[0]
                        if pd.isna(target_features["lag_28"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_52"].iloc[0]
                        if pd.isna(target_features["lag_52"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_53"].iloc[0]
                        if pd.isna(target_features["lag_53"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_54"].iloc[0]
                        if pd.isna(target_features["lag_54"].iloc[0])
                        else 0
                    ),
                    (
                        target_features["lag_55"].iloc[0]
                        if pd.isna(target_features["lag_55"].iloc[0])
                        else 0
                    ),
                    target_features["rolling_mean_4"].iloc[0],
                    target_features["rolling_mean_7"].iloc[0],
                    target_features["rolling_std_7"].iloc[0],
                    target_features["yoy_change"].iloc[0],
                ]
            ]
        )

        prediction = clf.predict(target_features_array)[0]

    # Add seasonal baseline as ensemble component
    seasonal_baseline = []
    for offset in [52, 51, 50, 49, 48]:
        mask = history_df["week_of_year"] == (target_weekend - offset)
        if mask.any():
            seasonal_baseline.extend(history_df.loc[mask, "admissions"].values)

    seasonal_baseline = (
        np.mean(seasonal_baseline)
        if seasonal_baseline
        else history_df["admissions"].mean()
    )
    seasonal_baseline = max(0.0, seasonal_baseline)

    # Weight ensemble based on data quality
    n_recent = min(10, len(history_df))
    weight_recent = min(0.6, 0.8 / (n_recent + 1))
    weight_seasonal = 1.0 - weight_recent

    # Final prediction with non-negative constraint
    prediction = weight_recent * prediction + weight_seasonal * seasonal_baseline
    prediction = max(0.0, prediction)

    # Round to integer
    prediction = int(round(prediction))

    # Write output
    output = {"prediction": float(prediction)}
    output_path = Path("working/prediction.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    predict()
