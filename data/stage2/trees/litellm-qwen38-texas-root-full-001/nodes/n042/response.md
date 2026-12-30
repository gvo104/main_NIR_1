

```python
"""
Multi-week OLS trend with seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins where recent data is from the same
  season): take the last min(6, n) rows, assign x = 0, 1, ..., k-1, fit OLS
  linear regression of admissions on x, and predict at x = k + weeks_to_target
  where weeks_to_target = target_lag_days / 7.0. Blend 50/50 with seasonal naive.
- If target_lag_days > 14 (long-lag origins where recent data is from a different
  season): use seasonal naive alone.

Applicability: During sustained seasonal transitions (autumn upturns), a multi-week
OLS slope captures the underlying trajectory while being less sensitive to anomalous
single weeks than a 2-point difference. Blending with the seasonal anchor prevents
over-extrapolation while the trend component captures momentum.

Control check: target_end_date=2024-11-23, last 6 rows:
  x = [0,1,2,3,4,5], y = [2,79,46,63,95,182]
  OLS slope ≈ 27.57/week, intercept ≈ 8.91
  weeks_to_target = 14/7 = 2.0, predict at x = 6+2 = 8
  trend_estimate ≈ 8.91 + 27.57*8 ≈ 229.5
  seasonal_naive = 534 (from 2023-11-25, closest to 2023-11-24)
  forecast = 0.5*229.5 + 0.5*534 ≈ 381.7 (below 445 as expected)
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: multi-week OLS trend + seasonal blend
            if n >= 2:
                k = min(6, n)
                recent = df.iloc[-k:]
                x = np.arange(k, dtype=np.float64)
                y = recent["admissions"].values.astype(np.float64)

                # Manual OLS: slope = Sxy / Sxx, intercept = mean_y - slope * mean_x
                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (y - y_mean))

                if Sxx > 0:
                    slope = Sxy / Sxx
                    intercept = y_mean - slope * x_mean
                else:
                    # All x values identical (shouldn't happen with k>=2)
                    slope = 0.0
                    intercept = y_mean

                weeks_to_target = max(0.0, float(target_lag_days)) / 7.0
                x_pred = float(k) + weeks_to_target
                trend_estimate = intercept + slope * x_pred
            else:
                # Fallback: if n < 2, use last_obs as trend_estimate
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)

            prediction = 0.5 * trend_estimate + 0.5 * seasonal_naive
        else:
            # Long-lag: seasonal naive only
            prediction = seasonal_naive

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```