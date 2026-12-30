

```python
"""
Same-Week-Last-Year (SWLY) with Lag-Adaptive Blending for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the row in history closest to swly_date (within ±7 days). If found, use its admissions as swly_value.
  3. Compute a recent linear trend forecast from the last min(4, n) observations, extrapolated to target_end_date.
  4. Blend based on lag_days = (target_end_date - last_obs_date).days:
     - lag_days <= 28: 0.5 * swly + 0.5 * trend
     - lag_days <= 60: 0.7 * swly + 0.3 * trend
     - lag_days > 60:  swly only
  5. If no SWLY value found, fall back to trend_forecast (or last observation if n < 3).
  6. Clamp to >= 0.

Applicability:
  - In long-lag regimes (spring-to-winter gap), linear trend extrapolation fails badly
    (predicts ~0 from a declining spring trend). SWLY provides the correct seasonal level.
  - In short-lag regimes, blending SWLY with recent trend captures both seasonal level and
    current momentum.
  - The 4-week trend window captures local slope more accurately during seasonal acceleration
    or deceleration, reducing systematic under-prediction during ramps and over-prediction
    during declines compared to a 6-week window.

Deviation from parent:
  - Changed n_use from min(6, n) to min(4, n) for the trend window.
  - Rationale: During seasonal acceleration (early flu ramp) or deceleration (post-peak decline),
    a 6-week linear fit averages over curvature and underestimates the current slope.
    A 4-week window captures the local trajectory more accurately.
  - All other logic (SWLY, blend weights, clamping, fallback) remains identical.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - swly_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        swly_value = float(history.loc[min_diff_idx, "admissions"])
    else:
        swly_value = None

    # Step 2: Compute trend forecast from last min(4, n) observations
    n_use = min(4, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        trend_forecast = last_obs_value
    else:
        y = recent["admissions"].values.astype(float)
        x = np.arange(n_use, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
            a = y_mean
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean

        weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
        trend_forecast = a + b * (n_use - 1 + weeks_ahead)
        trend_forecast = max(0.0, trend_forecast)

    # Step 3: Lag-adaptive blending
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is not None:
        if lag_days <= 28:
            forecast = 0.5 * swly_value + 0.5 * trend_forecast
        elif lag_days <= 60:
            forecast = 0.7 * swly_value + 0.3 * trend_forecast
        else:
            forecast = swly_value
    else:
        # Fallback: no SWLY available, use trend
        forecast = trend_forecast

    # Step 4: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```