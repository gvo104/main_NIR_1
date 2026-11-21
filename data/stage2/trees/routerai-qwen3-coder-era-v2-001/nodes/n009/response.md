```python
"""Forecast using seasonal ARIMA with exogenous variables and robust seasonal decomposition."""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from scipy import stats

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

# Determine if we have at least 2 years of data for seasonal decomposition
min_seasons = 2
weeks_per_year = 52
required_length = min_seasons * weeks_per_year

# Get task information
task_path = Path("input/task.json")
task = json.loads(task_path.read_text())
target_end_date = pd.to_datetime(task["target_end_date"])

# If not enough data, fall back to simple last value
if len(df) < required_length:
    prediction = int(df.iloc[-1]["admissions"])
else:
    # Perform seasonal decomposition (additive model)
    try:
        # Use 52-week seasonal period
        decomposition = seasonal_decompose(
            df["admissions"], model="additive", period=52, two_sided=False
        )

        # Extract trend and seasonal components
        trend = decomposition.trend.dropna()
        seasonal = decomposition.seasonal.dropna()
        residual = decomposition.resid.dropna()

        # Create exogenous variables for the model
        # Use time index and seasonal indicators
        n = len(df)
        time_idx = np.arange(n)
        seasonal_idx = time_idx % 52  # 52-week seasonality

        # Create exogenous features
        exog_vars = pd.DataFrame({
            "time": time_idx,
            "seasonal_idx": seasonal_idx
        })

        # Fit SARIMA model on the trend component
        try:
            # Try a simple SARIMA model
            model = SARIMAX(
                trend,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted_model = model.fit(disp=False, maxiter=100)
            
            # Forecast one step ahead
            forecast = fitted_model.forecast(steps=1)
            trend_forecast = forecast.iloc[0]
            
            # Use seasonal and residual components from last known values
            seasonal_forecast = seasonal.iloc[-1]
            residual_forecast = residual.iloc[-1]
            
            # Combine components
            prediction = int(trend_forecast + seasonal_forecast + residual_forecast)
            
        except Exception:
            # Fallback to seasonal decomposition with last known values
            last_trend = trend.iloc[-1]
            last_seasonal = seasonal.iloc[-1]
            last_residual = residual.iloc[-1]
            
            # Simple forecast using last trend value plus seasonal adjustment
            prediction = int(last_trend + last_seasonal + last_residual)
            
    except Exception:
        # Fallback to simple last value in case of decomposition errors
        prediction = int(df.iloc[-1]["admissions"])

# Ensure non-negative prediction
prediction = max(0, prediction)

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
```