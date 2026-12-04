"""Forecast using seasonal ARIMA with exogenous variables and ensemble averaging."""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from scipy.optimize import minimize_scalar

history_path = Path("input/history.csv")
with history_path.open(newline="", encoding="utf-8") as file:
    history = list(csv.DictReader(file))

if not history:
    raise ValueError("history is empty")

# Convert to DataFrame
df = pd.DataFrame(history)
df["date"] = pd.to_datetime(df["date"])
df["admissions"] = df["admissions"].astype(int)
df = df.sort_values("date").reset_index(drop=True)


def get_seasonal_lag_features(df, lags=[1, 2, 3, 4, 5, 6, 7]):
    """Create lagged features for seasonal patterns."""
    features = df[["admissions"]].copy()
    for lag in lags:
        features[f"lag_{lag}"] = df["admissions"].shift(lag)
    return features


def get_time_features(df):
    """Create time-based features for trend modeling."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["week"] = df["date"].dt.isocalendar().week
    df["isoweek"] = df["date"].dt.isocalendar().week
    return df


def fit_arima_model(X, y, order=(1, 1, 1)):
    """Fit ARIMA model with exogenous variables."""
    try:
        model = ARIMA(y, exog=X, order=order, seasonal_order=(1, 1, 1, 52))
        fitted_model = model.fit(disp=False)
        return fitted_model
    except Exception:
        return None


def forecast_with_arima(model, exog_future, steps=1):
    """Forecast using fitted ARIMA model."""
    try:
        forecast = model.forecast(steps=steps, exog=exog_future)
        return forecast.iloc[0]
    except Exception:
        return None


# Determine model approach based on data availability
min_seasons = 2
weeks_per_year = 52
required_length = min_seasons * weeks_per_year

# Prepare features
df_featurized = get_time_features(df)
features = get_seasonal_lag_features(df, lags=[1, 2, 3, 4, 5, 6, 7])

# Combine features
all_features = pd.concat([df_featurized, features], axis=1).dropna()
target = df_featurized.loc[all_features.index, "admissions"]

# Ensure sufficient data for modeling
if len(all_features) >= required_length:
    # Fit multiple models with different parameters
    models = []

    # Try several ARIMA orders
    orders = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]
    seasonal_orders = [(1, 1, 1, 52), (0, 1, 1, 52), (1, 1, 0, 52)]

    for i, (order, seasonal_order) in enumerate(zip(orders, seasonal_orders)):
        try:
            model = ARIMA(
                target,
                exog=all_features.drop(columns=["admissions"]).iloc[: len(target)],
                order=order,
                seasonal_order=seasonal_order,
            )
            fitted_model = model.fit(disp=False)
            models.append(fitted_model)
        except Exception:
            continue

    if models:
        predictions = []
        for model in models:
            try:
                # Predict next value using same exogenous variables for the future
                exog_future = all_features.drop(columns=["admissions"]).iloc[-1:].values
                pred = model.forecast(steps=1, exog=exog_future)
                predictions.append(pred.iloc[0])
            except Exception:
                continue

        if predictions:
            prediction = int(np.mean(predictions))
        else:
            prediction = int(df.iloc[-1]["admissions"])
    else:
        # Fallback to last observation if no models work
        prediction = int(df.iloc[-1]["admissions"])
else:
    # Fallback to simple last value if insufficient data
    prediction = int(df.iloc[-1]["admissions"])

# Ensure non-negative prediction
prediction = max(0, prediction)

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
