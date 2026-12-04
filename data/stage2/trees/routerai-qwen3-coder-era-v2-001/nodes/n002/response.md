```python
"""Forecast using seasonal decomposition and linear trend extrapolation."""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

history_path = Path("input/history.csv")
with history_path.open(newline="", encoding="utf-8") as file:
    history = list(csv.DictReader(file))

if not history:
    raise ValueError("history is empty")

# Convert to DataFrame
df = pd.DataFrame(history)
df['date'] = pd.to_datetime(df['date'])
df['admissions'] = df['admissions'].astype(int)
df = df.sort_values('date').reset_index(drop=True)

# Determine if we have at least 2 years of data for seasonal decomposition
# We need at least 2 full seasons (104 weeks) for robust seasonal decomposition
min_seasons = 2
weeks_per_year = 52
required_length = min_seasons * weeks_per_year

# If not enough data, fall back to simple last value
if len(df) < required_length:
    prediction = int(df.iloc[-1]['admissions'])
else:
    # Perform seasonal decomposition (additive model)
    try:
        # Use 52-week seasonal period
        decomposition = seasonal_decompose(
            df['admissions'], 
            model='additive', 
            period=52,
            two_sided=False
        )
        
        # Extract trend component
        trend = decomposition.trend.dropna()
        
        # Estimate trend slope using last half of available trend data
        if len(trend) >= 10:
            recent_trend = trend.tail(10)
            slope = np.polyfit(range(len(recent_trend)), recent_trend, 1)[0]
            
            # Forecast trend for next week
            last_trend_value = trend.iloc[-1]
            forecasted_trend = last_trend_value + slope
            
            # Get seasonal component for the next period
            seasonal_forecast = decomposition.seasonal.iloc[-1]  # Use last seasonal
            
            # Get residual for the next period
            residual_forecast = decomposition.resid.iloc[-1]  # Use last residual
            
            # Combine components
            prediction = int(forecasted_trend + seasonal_forecast + residual_forecast)
        else:
            # Fallback if insufficient trend data
            prediction = int(df.iloc[-1]['admissions'])

    except Exception:
        # Fallback to simple last value in case of decomposition errors
        prediction = int(df.iloc[-1]['admissions'])

# Ensure non-negative prediction
prediction = max(0, prediction)

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
```