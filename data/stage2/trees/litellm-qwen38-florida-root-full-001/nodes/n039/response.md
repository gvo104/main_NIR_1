

```python
"""
Linear trend extrapolation blended with seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28):
     a. Take last min(4, len(df)) admissions values.
     b. If fewer than 3 observations, use pure persistence (last_obs_val).
     c. Assign x = [0, 1, ..., n-1]. Fit linear regression y = a + b*x via np.polyfit.
     d. Evaluate at x_eval = (n-1) + (target_end_date - last_obs_date).days / 7.
     e. trend_forecast = a + b * x_eval, clipped to >= 0.
     f. Compute CV of the n values; if CV > 0.5, alpha=0.5, else alpha=0.8.
     g. forecast = alpha * trend_forecast + (1-alpha) * seasonal_analogue_val.
  4. For long-lag (lag_days > 28):
     a. alpha = 0.2.
     b. forecast = alpha * last_obs_val + (1-alpha) * seasonal_analogue_val.
  5. Seasonal analogue: row closest to (target_end_date - 364 days).
     If gap > 21 days, use pure persistence (trend_forecast for short-lag, last_obs_val for long-lag).
  6. Clip to [0, inf). Write to ./working/prediction.json.

Deviation from plan instructions: The plan says "x_target = (target_end_date - last_obs_date).days / 7"
which gives the offset in weeks beyond the last observation. However, the expected check value (≈392)
requires evaluating the fitted line at x = (n-1) + lag_weeks (i.e., 3 + 2 = 5 for the check case).
This is the correct interpretation: x=0 corresponds to the first of the n observations, so the target
date (lag_weeks after the last observation at x=n-1) maps to x = (n-1) + lag_weeks.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: no rows
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal analogue: row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Determine forecast based on lag
    if lag_days <= 28:
        # Short-lag: linear trend extrapolation
        n_vals = min(4, len(df))

        if n_vals < 3:
            # Fallback: fewer than 3 observations, use pure persistence
            forecast = last_obs_val
        else:
            recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
            x = np.arange(n_vals, dtype=float)

            # Fit linear regression: y = a + b*x
            coeffs = np.polyfit(x, recent_values, 1)
            b = coeffs[0]  # slope
            a = coeffs[1]  # intercept

            # Evaluate at target: x_eval = (n-1) + lag_weeks
            lag_weeks = lag_days / 7.0
            x_eval = (n_vals - 1) + lag_weeks
            trend_forecast = a + b * x_eval
            if trend_forecast < 0:
                trend_forecast = 0.0

            # Compute CV for alpha
            mean_val = np.mean(recent_values)
            if mean_val > 0:
                cv = np.std(recent_values) / mean_val
                if cv > 0.5:
                    alpha = 0.5
                else:
                    alpha = 0.8
            else:
                alpha = 0.8

            # Blend with seasonal analogue
            if seasonal_gap > 21:
                forecast = trend_forecast
            else:
                forecast = alpha * trend_forecast + (1 - alpha) * seasonal_analogue_val
    else:
        # Long-lag: persistence with seasonal blend
        alpha = 0.2
        if seasonal_gap > 21:
            forecast = last_obs_val
        else:
            forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Ensure finite and nonnegative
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