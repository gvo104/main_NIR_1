

```python
"""
Volatility-adaptive blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28): take the last min(4, len(df)) admissions values.
     Compute CV = np.std(values) / np.mean(values) (population std).
     If CV > 0.5, set alpha = 0.5; else alpha = 0.8.
     Fallback: if fewer than 2 values or mean is zero, default alpha = 0.8.
  4. For long-lag (lag_days > 28): alpha = 0.2 (unchanged from parent).
  5. Find seasonal_analogue = row closest to (target_end_date - 364 days).
     If gap > 21 days, set seasonal_analogue = None.
  6. If seasonal_analogue is None: forecast = last_obs_val (pure persistence fallback).
  7. Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  8. Clip to [0, inf). Write to ./working/prediction.json.

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap) origins.
The key improvement over the parent is that when recent observations are highly volatile
(CV > 0.5), the last observation is a less reliable predictor and the seasonal analogue
should carry more weight (alpha reduced from 0.8 to 0.5).

Deviation from parent: The parent used a fixed alpha=0.8 for all short-lag origins.
This direction adapts alpha based on the coefficient of variation of the last 4 observations,
reducing the weight on the last observation when it appears to be an outlier relative
to the recent level.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 4: Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag and volatility
    if lag_days <= 28:
        # Short-lag: volatility-adaptive alpha
        n_vals = min(4, len(df))
        recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
        if len(recent_values) >= 2 and np.mean(recent_values) > 0:
            cv = np.std(recent_values) / np.mean(recent_values)  # population std
            if cv > 0.5:
                alpha = 0.5
            else:
                alpha = 0.8
        else:
            alpha = 0.8
    else:
        # Long-lag: fixed alpha
        alpha = 0.2

    # Step 6: Compute forecast
    if seasonal_gap > 21:
        # No reliable seasonal analogue, use pure persistence
        forecast = last_obs_val
    else:
        forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Step 7: Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```