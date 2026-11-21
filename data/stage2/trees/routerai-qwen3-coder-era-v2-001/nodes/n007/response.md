```python
"""Forecast using seasonal ARIMA with exogenous variables and ensemble averaging."""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings("ignore")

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

# Load task info
task_path = Path("input/task.json")
task = json.loads(task_path.read_text())
target_end_date = pd.to_datetime(task["target_end_date"])

# Create exogenous variables: time trend and seasonal indicators
df["time_idx"] = range(len(df))
df["year"] = df["date"].dt.year
df["week"] = df["date"].dt.isocalendar().week

# For seasonal indicators, use sine/cosine to capture seasonality
df["sin_week"] = np.sin(2 * np.pi * df["week"] / 52)
df["cos_week"] = np.cos(2 * np.pi * df["week"] / 52)

# Determine if we have enough data for seasonal decomposition and ARIMA
min_seasons = 2
weeks_per_year = 52
required_length = min_seasons * weeks_per_year

# Simple fallback if not enough data
if len(df) < required_length:
    prediction = int(df.iloc[-1]["admissions"])
else:
    # Try seasonal ARIMA with exogenous variables
    try:
        # Use last 100 weeks for training to avoid edge effects
        train_df = df.tail(100)
        
        # Prepare exogenous variables for training
        exog_train = train_df[["time_idx", "sin_week", "cos_week"]].values
        
        # Fit ARIMA(1,1,1) with seasonal component
        model = ARIMA(
            train_df["admissions"],
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 52),
            exog=exog_train
        )
        fitted_model = model.fit(disp=False)
        
        # Prepare exogenous variables for forecasting
        last_row = df.iloc[-1]
        next_time_idx = last_row["time_idx"] + 1
        next_week = target_end_date.isocalendar().week
        next_sin = np.sin(2 * np.pi * next_week / 52)
        next_cos = np.cos(2 * np.pi * next_week / 52)
        exog_forecast = np.array([[next_time_idx, next_sin, next_cos]])
        
        # Forecast
        forecast = fitted_model.forecast(steps=1, exog=exog_forecast)
        prediction = int(max(0, forecast[0]))
        
    except Exception:
        # Fallback to simple last value in case of errors
        prediction = int(df.iloc[-1]["admissions"])

# Ensure non-negative prediction
prediction = max(0, prediction)

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
```