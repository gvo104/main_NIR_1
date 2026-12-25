

```python
"""
Single-Point Seasonal Naive for Long-Lag with Linear Trend for Short-Lag

Mechanism:
- Short-lag (target_lag_days <= 28): OLS linear regression on last 6 observations
  (minimum 3), extrapolated to the correct future position matching target_end_date.
  Specifically, steps = max(1, target_lag_days // 7), predict at x = n + (steps - 1).
- Long-lag (target_lag_days > 28): Compute anchor_date = target_end_date - 364 days.
  Find the row in df with date closest to anchor_date (minimum absolute day difference).
  Use that single row's admissions value as the prediction.
  If the closest row has a zero or negative value, use the mean of all positive admissions.
  If fewer than 3 rows total, use the overall mean of admissions.

Applicability:
- The single observation at the exact 52-week-prior anchor is a more accurate predictor
  than a ±7-day window average, because the window mixes weeks from different seasonal
  phases (ascending vs descending limb), diluting the signal.
- This is particularly beneficial for the 7 long-lag origins where seasonal phase matters.

Deviation from planner direction: None. The implementation follows the direction exactly.
The 'expand to nearest available row' clause is equivalent to always using the closest
row, since the nearest available row IS the closest row by definition.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: linear trend extrapolation on last 6 (or fewer, min 3)
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        prediction = intercept + slope * predict_x
    else:
        # Long-lag or insufficient data
        if len(df) < 3:
            prediction = float(df["admissions"].mean())
        else:
            anchor_date = target_end_date - timedelta(days=364)
            date_diff = (df["date"] - anchor_date).dt.days.abs()

            # Find the row with date closest to anchor_date
            closest_idx = date_diff.idxmin()
            prediction = float(df.loc[closest_idx, "admissions"])

            # Fallback: if the closest row has zero or negative value,
            # use the mean of all positive admissions
            if prediction <= 0:
                positive = df.loc[df["admissions"] > 0, "admissions"]
                if len(positive) > 0:
                    prediction = float(positive.mean())
                else:
                    prediction = 0.0

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```