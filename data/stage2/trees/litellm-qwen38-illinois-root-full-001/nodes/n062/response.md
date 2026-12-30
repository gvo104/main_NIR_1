

```python
"""
Lag-adaptive additive blend of SWLY and 4-week linear trend for weekly Illinois
influenza hospital admissions.

Mechanism:
  1. Read ./input/history.csv and ./input/task.json.
  2. Compute swly_date = target_end_date - 364 days. Find the row in history
     with date closest to swly_date within ±7 days. If found, swly = its admissions;
     else swly = None.
  3. Compute trend: take the last min(4, n) observations. Fit y = a + b*x where
     x = 0, 1, ..., n-1 using OLS. weeks_ahead = (target_end_date - last_obs_date).days / 7.0.
     trend = max(0.0, a + b*(n-1+weeks_ahead)). If n < 3, trend = last observation value.
  4. Compute lag_days = (target_end_date - last_obs_date).days.
     If lag_days <= 30: w_swly = 0.4, w_trend = 0.6.
     Else: w_swly = 0.8, w_trend = 0.2.
  5. If swly is not None: forecast = w_swly * swly + w_trend * trend.
     Else: forecast = trend.
  6. Clamp forecast = max(0.0, forecast).
  7. Write {"prediction": forecast} to ./working/prediction.json.
  Fallback: if history has fewer than 2 rows, forecast = 0.0.

Applicability:
  - In short-lag regimes (≤30 days), local 4-week trend captures momentum that
    the pure SWLY value misses. The 0.6 weight on trend lets the model respond
    to rapid seasonal ramps.
  - In long-lag regimes (>30 days, e.g., spring-to-winter gap), trend extrapolation
    over 20+ weeks is unreliable and SWLY should dominate. The 0.8 weight on SWLY
    anchors the forecast to the seasonal baseline.
  - This replaces the parent's multiplicative YoY ratio (MAE 438.50) with a
    simpler additive blend that avoids ratio amplification in long-lag and
    better captures local momentum in short-lag.

Deviation from parent:
  - Replaces the multiplicative seasonal ratio (swly * median_ratio) with a
    lag-adaptive additive blend. The ratio approach amplifies errors when the
    denominator is small or when the season is in a different phase. The additive
    blend is more robust and the lag-dependent weights adapt to forecast horizon.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, target_date, tolerance_days=7):
    """Find the index in history_dates closest to target_date within tolerance."""
    diffs = (history_dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs.loc[idx] <= pd.Timedelta(days=tolerance_days):
        return idx
    return None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    history_dates = history["date"]

    # Fallback for very short history
    if n < 2:
        forecast = 0.0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 1: Find SWLY target value
    swly_target_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest(history_dates, swly_target_date)

    if swly_idx is not None:
        swly = float(history["admissions"].iloc[swly_idx])
    else:
        swly = None

    # Step 2: Compute 4-week linear trend
    n_recent = min(4, n)
    recent = history.iloc[-n_recent:]
    last_obs_date = recent["date"].iloc[-1]

    if n_recent < 3:
        trend = float(recent["admissions"].iloc[-1])
    else:
        y = recent["admissions"].values.astype(float)
        x = np.arange(n_recent, dtype=float)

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

        weeks_ahead = (target_end_date - last_obs_date).days / 7.0
        trend = a + b * (n_recent - 1 + weeks_ahead)
        trend = max(0.0, trend)

    # Step 3: Compute lag-dependent weights
    lag_days = (target_end_date - last_obs_date).days

    if lag_days <= 30:
        w_swly = 0.4
        w_trend = 0.6
    else:
        w_swly = 0.8
        w_trend = 0.2

    # Step 4: Blend
    if swly is not None:
        forecast = w_swly * swly + w_trend * trend
    else:
        forecast = trend

    # Step 5: Clamp
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```