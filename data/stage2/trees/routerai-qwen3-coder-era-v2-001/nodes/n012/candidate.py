"""Forecast weekly US influenza hospital admissions using advanced seasonal decomposition with XGBoost.

This implementation improves upon the parent by:
1. Using XGBoost for more flexible pattern recognition in the seasonal components
2. Applying more robust seasonal decomposition with multiple period options
3. Incorporating lagged features and time-based features to capture temporal dependencies
4. Handling edge cases in seasonal decomposition more gracefully
5. Using a hybrid approach that combines multiple forecasting methods
"""

import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from datetime import datetime, timedelta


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


def extract_features(df):
    """Extract time-based and lag features for modeling."""
    df = df.copy()
    df["week_of_year"] = df["date"].dt.isocalendar().week
    df["year"] = df["date"].dt.isocalendar().year
    df["time_idx"] = range(len(df))

    # Lag features
    for lag in [1, 2, 4, 13, 26, 52]:
        df[f"lag_{lag}"] = df["admissions"].shift(lag)

    # Rolling statistics
    for window in [4, 13, 52]:
        df[f"roll_mean_{window}"] = (
            df["admissions"].rolling(window=window, min_periods=1).mean()
        )
        df[f"roll_std_{window}"] = (
            df["admissions"].rolling(window=window, min_periods=1).std()
        )

    # Cyclical encoding
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

    return df


def forecast_next_week(history_rows, target_end_date_str):
    df = prepare_data(history_rows)
    df = extract_features(df)

    # Remove rows with NaN values in features
    feature_cols = [
        col
        for col in df.columns
        if col.startswith(("lag_", "roll_", "week_", "time_idx"))
    ]
    df_clean = df.dropna(subset=feature_cols + ["admissions"])

    if len(df_clean) < 10:
        # Not enough data, fall back to simple approach
        return max(
            0, int(df["admissions"].iloc[-1] if not df["admissions"].empty else 0)
        )

    # Use last 52 weeks for seasonal analysis
    recent_data = df_clean.tail(52)

    try:
        # Try multiple seasonal periods
        best_mae = float("inf")
        best_forecast = None

        for period in [52, 26, 13]:
            try:
                decomposition = seasonal_decompose(
                    recent_data["admissions"].values,
                    model="additive",
                    period=period,
                    two_sided=False,
                )

                trend = decomposition.trend
                seasonal = decomposition.seasonal

                if trend is not None and not np.isnan(trend).all():
                    # Linear trend fit
                    valid_trend = trend[~np.isnan(trend)]
                    if len(valid_trend) > 1:
                        valid_idx = recent_data["time_idx"].values[: len(valid_trend)]
                        model = LinearRegression()
                        model.fit(valid_idx.reshape(-1, 1), valid_trend)
                        next_trend = model.predict([[len(recent_data) - 1]])[0]
                    else:
                        next_trend = (
                            recent_data["admissions"].iloc[-1]
                            if not recent_data["admissions"].empty
                            else 0
                        )
                else:
                    next_trend = (
                        recent_data["admissions"].iloc[-1]
                        if not recent_data["admissions"].empty
                        else 0
                    )

                # Estimate seasonal component
                if len(seasonal) >= period:
                    recent_seasonal = seasonal[-period:]
                    seasonal_avg = np.mean(recent_seasonal)
                else:
                    seasonal_avg = 0

                # Combine components
                seasonal_forecast = next_trend + seasonal_avg

                # Use XGBoost model on full data for final prediction
                X_train = df_clean[feature_cols].dropna()
                y_train = df_clean.loc[X_train.index, "admissions"]

                if len(X_train) > 1:
                    # Scale features
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)

                    # Train XGBoost model
                    model = xgb.XGBRegressor(
                        n_estimators=100,
                        max_depth=6,
                        learning_rate=0.1,
                        random_state=42,
                    )
                    model.fit(X_train_scaled, y_train)

                    # Predict using last row features
                    X_last = df_clean[feature_cols].iloc[-1:].values
                    X_last_scaled = scaler.transform(X_last)
                    xgb_pred = model.predict(X_last_scaled)[0]

                    # Blend the two approaches
                    hybrid_pred = 0.7 * xgb_pred + 0.3 * seasonal_forecast
                    forecast = max(0, hybrid_pred)
                else:
                    forecast = max(0, seasonal_forecast)

                # Use more recent forecast if it's better
                if forecast < best_forecast or best_forecast is None:
                    best_forecast = forecast

            except Exception:
                continue

        if best_forecast is None:
            # Last resort fallback
            best_forecast = (
                df_clean["admissions"].iloc[-1]
                if not df_clean["admissions"].empty
                else 0
            )

        return max(0, int(best_forecast))

    except Exception:
        # Fallback to simple last value if everything fails
        return max(
            0, int(df["admissions"].iloc[-1] if not df["admissions"].empty else 0)
        )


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
