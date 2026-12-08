```python
"""
Linear trend extrapolation blended with 52-week seasonal for weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute lag_days = (target_end_date - last_date).days, clamped >= 0.
  4. If lag_days > 60 (long-lag path):
     - Use the parent's seasonal-dominant logic:
       weight = max(14/(14+lag), 0.5) if a distinct y52 exists, else 14/(14+lag)
       pred = (1-w)*last_val + w*y52
  5. If lag_days <= 60 (short-lag path):
     a. Find y52 as the nearest observation within 14 days of (target_end_date - 364 days);
        fallback y52 = last_val.
     b. Take the last K=8 observations (or all if fewer).
     c. Fit OLS linear regression: x = day-indices (0..K-1), y = admissions.
     d. Project to target: x_target = (target_end_date - date_of_first_fitted_obs).days / 7.0
        trend_pred = intercept + slope * x_target, clamped to >= 0.
     e. If K < 4, set trend_pred = last_val (fallback).
     f. pred = 0.5 * trend_pred + 0.5 * y52.
  6. Clamp final pred to non-negative finite.
  7. Write to ./working/prediction.json.

Rationale:
  For short-lag origins where the season is in a strong rising or falling phase,
  the last observation lags the trajectory by up to 2 weeks. A linear trend
  projected to target_end_date better represents the expected level. Blending
  this trend projection with the 52-week seasonal point should reduce MAE on
  the 28 short-lag origins.

Control trace (target_end_date=2024-11-23, last_date=2024-11-09, last_val=2516,
y52=4387 at 2023-11-25): lag_days=14 <= 60, short-lag path.
Last 8 obs (assuming first two ~50,100 from pre-season):
  x=[0..7], y=[50,100,287,261,548,1070,1440,2516]
  x_target = (2024-11-23 - 2024-09-21).days/7 = 63/7 = 9.0
  slope ≈ 316.6, intercept ≈ -324.2
  trend_pred = -324.2 + 316.6*9 ≈ 2525 > 2516
  pred = 0.5*2525 + 0.5*4387 ≈ 3456 > 3451.5 ✓
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute 52-week target
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find nearest observation to target_52w
    idx = dates.get_indexer([target_52w], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_52w).days)
        if diff_days <= 14:
            y52 = values[idx]
        else:
            y52 = last_val
    else:
        y52 = last_val

    # Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    if lag_days > 60:
        # Long-lag path: seasonal-dominant (parent logic)
        base_weight = 14.0 / (14.0 + lag_days)
        if abs(y52 - last_val) > 1e-9:
            weight = max(base_weight, 0.5)
        else:
            weight = base_weight
        pred = (1.0 - weight) * last_val + weight * y52
    else:
        # Short-lag path: linear trend + 52-week seasonal blend
        K = 8
        k = min(K, n)

        if k < 4:
            trend_pred = last_val
        else:
            # Take last k observations
            recent_dates = dates[-k:]
            recent_values = values[-k:]

            # OLS: x = 0..k-1, y = admissions
            x = np.arange(k, dtype=float)
            y = recent_values

            # Compute slope and intercept
            x_mean = x.mean()
            y_mean = y.mean()
            sxx = np.sum((x - x_mean) ** 2)

            if sxx < 1e-12:
                trend_pred = last_val
            else:
                sxy = np.sum((x - x_mean) * (y - y_mean))
                slope = sxy / sxx
                intercept = y_mean - slope * x_mean

                # Project to target_end_date
                first_fitted_date = recent_dates[0]
                x_target = (target_end_date - first_fitted_date).days / 7.0
                trend_pred = intercept + slope * x_target

                if trend_pred < 0:
                    trend_pred = 0.0

        pred = 0.5 * trend_pred + 0.5 * y52

    # Clamp to non-negative finite
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```