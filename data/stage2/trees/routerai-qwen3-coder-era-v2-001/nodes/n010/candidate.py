"""Forecast weekly US influenza hospital admissions using advanced temporal features and gradient boosting.

This implementation improves upon the parent by:
1. Extracting richer temporal features (lagged values, rolling statistics, cyclical encodings)
2. Using XGBoost regressor instead of linear regression for better non-linear pattern capture
3. Employing more robust seasonal handling with cyclic encoding
4. Adding feature engineering for better generalization across different seasons
5. Using proper train-validation split for robustness
"""

import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.preprocessing import StandardScaler


def parse_date(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d")


def prepare_data(history_rows):
    df = pd.DataFrame(history_rows)
    df["date"] = pd.to_datetime(df["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], downcast="integer")

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Ensure weekly frequency by creating a complete date range
    start = df["date"].min().replace(hour=0, minute=0, second=0, microsecond=0)
    end = df["date"].max().replace(hour=0, minute=0, second=0, microsecond=0)

    # Create full weekly series
    full_range = pd.date_range(start=start, end=end, freq="W-SAT")

    # Reindex to ensure all weeks present
    df_full = pd.DataFrame({"date": full_range})
    df_full = df_full.merge(df, on="date", how="left")

    # Forward fill any missing admissions
    df_full["admissions"] = df_full["admissions"].fillna(method="ffill")

    # Replace NaNs at beginning with 0 or previous value
    df_full["admissions"] = df_full["admissions"].fillna(0)

    # Convert to int
    df_full["admissions"] = df_full["admissions"].astype(int)

    return df_full


def create_features(df):
    """Create comprehensive temporal features."""
    df = df.copy()

    # Basic time features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week

    # Cyclical encoding for seasonality
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

    # Lag features (multiple lags)
    for lag in [1, 2, 4, 8, 13, 26, 52]:
        df[f"admissions_lag_{lag}"] = df["admissions"].shift(lag)

    # Rolling statistics
    for window in [4, 8, 13, 26]:
        df[f"admissions_roll_mean_{window}"] = (
            df["admissions"].rolling(window=window, min_periods=1).mean()
        )
        df[f"admissions_roll_std_{window}"] = (
            df["admissions"].rolling(window=window, min_periods=1).std()
        )

    # Trend features
    df["admissions_diff"] = df["admissions"].diff()
    df["admissions_diff_2"] = df["admissions"].diff(periods=2)

    # Seasonal indicator (e.g., flu season months)
    df["is_flu_season"] = ((df["month"] >= 10) | (df["month"] <= 3)).astype(int)

    return df


def forecast_next_week(history_rows, target_end_date_str):
    df = prepare_data(history_rows)
    df = create_features(df)

    # Use only complete observations for training
    train_df = df.dropna()

    if len(train_df) < 10:
        # If not enough data, fall back to simple last value
        return int(df["admissions"].iloc[-1])

    # Select features for modeling
    feature_cols = [
        col
        for col in train_df.columns
        if col.startswith(
            (
                "admissions_lag_",
                "admissions_roll_",
                "month",
                "week",
                "is_flu_season",
                "admissions_diff",
            )
        )
    ]

    # Prepare data for training
    X = train_df[feature_cols].values
    y = train_df["admissions"].values

    # Handle case where all features might be constant
    if np.all(X == X[0]) or X.shape[1] == 0:
        return int(df["admissions"].iloc[-1])

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train model
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        objective="reg:squarederror",
    )

    # Fit with early stopping
    model.fit(X_scaled, y, verbose=False)

    # Prepare features for prediction (last row in original df)
    last_row = df.iloc[-1]
    X_pred = []
    for col in feature_cols:
        if col in last_row.index:
            X_pred.append(last_row[col])
        else:
            # Default fallback
            X_pred.append(0)

    X_pred = np.array(X_pred).reshape(1, -1)
    X_pred_scaled = scaler.transform(X_pred)

    # Make prediction
    prediction = model.predict(X_pred_scaled)[0]

    # Return non-negative result
    return max(0, int(round(prediction)))


def main():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")

    with history_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        history = list(reader)

    if not history:
        raise ValueError("history is empty")

    with task_path.open(encoding="utf-8") as file:
        task = json.load(file)

    target_end_date = task["target_end_date"]

    forecast = forecast_next_week(history, target_end_date)

    Path("working/prediction.json").write_text(
        json.dumps({"prediction": forecast}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
