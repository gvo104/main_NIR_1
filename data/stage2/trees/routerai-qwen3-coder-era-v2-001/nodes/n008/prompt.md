# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n008. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6477.657142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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
df["date"] = pd.to_datetime(df["date"])
df["admissions"] = df["admissions"].astype(int)
df = df.sort_values("date").reset_index(drop=True)

# Determine if we have at least 2 years of data for seasonal decomposition
# We need at least 2 full seasons (104 weeks) for robust seasonal decomposition
min_seasons = 2
weeks_per_year = 52
required_length = min_seasons * weeks_per_year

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
            prediction = int(df.iloc[-1]["admissions"])

    except Exception:
        # Fallback to simple last value in case of decomposition errors
        prediction = int(df.iloc[-1]["admissions"])

# Ensure non-negative prediction
prediction = max(0, prediction)

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
