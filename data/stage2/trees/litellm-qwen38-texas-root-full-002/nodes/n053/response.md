

```python
#!/usr/bin/env python3
"""
Trend-extrapolated short-lag (n025-d001).

Mechanism:
- Read task.json and history.csv. Sort by date, keep only rows with date <= target_end_date.
- If no rows remain, prediction = 0.0.
- Let last be the final row and lag = (target_end_date - last.date).days.
- If lag <= 28 (short-lag):
  1. Take the last min(6, n) rows.
  2. If fewer than 3 rows, prediction = last_admissions (fallback).
  3. Assign x = 0..k-1 (week indices) and y = admissions.
  4. Fit OLS linear regression to get slope.
  5. Compute weeks_ahead = target_lag_days / 7.0.
  6. trend_forecast = last_admissions + slope * weeks_ahead.
  7. Compute mean_level = mean(y).
  8. If abs(slope) > 0.1 * mean_level: prediction = trend_forecast.
     Else: prediction = last_admissions (persistence).
- If lag > 28 (long-lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row to anchor within 14 days (tie-break: earlier date).
  3. If found, seasonal = that row's admissions; otherwise seasonal = last.admissions.
  4. prediction = 0.9 * last.admissions + 0.1 * seasonal.
- Clip prediction to >= 0.

Deviation note: The rationale states slope ~51/week for the control example, but
the actual OLS slope on [2, 79, 46, 63, 95, 182] is ~27.6/week. The mechanism is
unchanged; the forecast still exceeds persistence (182) as required by the check.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short-lag: trend extrapolation
            n = len(df)
            k = min(6, n)

            if k < 3:
                # Fallback: not enough data for a meaningful slope
                prediction = last_admissions
            else:
                y = df["admissions"].iloc[-k:].values.astype(float)
                x = np.arange(k, dtype=float)

                # OLS linear regression: y = intercept + slope * x
                mean_x = x.mean()
                mean_y = y.mean()

                ss_xx = np.sum((x - mean_x) ** 2)
                ss_xy = np.sum((x - mean_x) * (y - mean_y))

                if ss_xx == 0:
                    slope = 0.0
                else:
                    slope = ss_xy / ss_xx

                weeks_ahead = target_lag_days / 7.0
                trend_forecast = last_admissions + slope * weeks_ahead

                mean_level = mean_y
                if abs(slope) > 0.1 * mean_level:
                    prediction = trend_forecast
                else:
                    prediction = last_admissions
        else:
            # Long-lag: 90/10 blend of persistence and prior-year seasonality
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                seasonal = float(candidate["admissions"])
            else:
                seasonal = last_admissions

            prediction = 0.9 * last_admissions + 0.1 * seasonal

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```