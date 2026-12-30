

```python
"""
Multi-week seasonal analogue averaging for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Compute seasonal_target = target_end_date - 364 days.
  4. Multi-week seasonal analogue: select all rows with dates in
     [seasonal_target - 14 days, seasonal_target + 14 days].
     - If count >= 2: seasonal_analogue = mean of their admissions.
     - If count == 1: seasonal_analogue = that single value.
     - If count == 0: find the single closest row; if gap > 21 days,
       set seasonal_gap_exceeded flag.
  5. For short-lag (lag_days <= 28):
     a. Take last min(4, len(df)) admissions values.
     b. If fewer than 3 observations, use pure persistence (last_obs_val).
     c. Fit linear regression y = a + b*x via np.polyfit.
     d. Evaluate at x_eval = (n-1) + lag_weeks.
     e. trend_forecast = a + b * x_eval, clipped to >= 0.
     f. Compute CV of the n values; if CV > 0.5, alpha=0.5, else alpha=0.8.
     g. forecast = alpha*trend_forecast + (1-alpha)*seasonal_analogue
        (or pure trend if seasonal_gap_exceeded).
  6. For long-lag (lag_days > 28):
     forecast = 0.2*last_obs_val + 0.8*seasonal_analogue
     (or pure last_obs if seasonal_gap_exceeded).
  7. Clip to [0, inf). Write to ./working/prediction.json.

Deviation from parent: Instead of using a single closest row as the seasonal
analogue, this implementation averages all rows within a +/-14-day window
around the year-ago target date. This reduces variance in the seasonal
component, especially beneficial for long-lag origins where the seasonal
analogue dominates the forecast (weight 0.8).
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

    # Multi-week seasonal analogue
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    window_start = seasonal_target - pd.Timedelta(days=14)
    window_end = seasonal_target + pd.Timedelta(days=14)

    mask = (df["date"] >= window_start) & (df["date"] <= window_end)
    window_rows = df[mask]

    seasonal_gap_exceeded = False

    if len(window_rows) >= 2:
        seasonal_analogue_val = float(window_rows["admissions"].mean())
    elif len(window_rows) == 1:
        seasonal_analogue_val = float(window_rows["admissions"].iloc[0])
    else:
        # No rows in window: find closest row
        date_diffs = (df["date"] - seasonal_target).abs()
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)
        if seasonal_gap > 21:
            seasonal_gap_exceeded = True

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
            if seasonal_gap_exceeded:
                forecast = trend_forecast
            else:
                forecast = alpha * trend_forecast + (1 - alpha) * seasonal_analogue_val
    else:
        # Long-lag: persistence with seasonal blend
        alpha = 0.2
        if seasonal_gap_exceeded:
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