```python
#!/usr/bin/env python3
"""
Exponentially weighted last-two persistence for short-lag origins.

Mechanism:
- Read task.json for target_end_date and history.csv for observed admissions.
- Compute target_lag_days = (target_end_date - last_observed_date).days.
- If n_rows == 0: prediction = 0.0.
- If target_lag_days <= 14 and n_rows >= 2:
    prediction = 0.7 * last_value + 0.3 * second_last_value
  This blends the most recent two observations with 70% recency weight,
  reducing single-week noise during high-volatility flu ramp-up periods.
- If n_rows == 1 or target_lag_days > 14:
    prediction = last_value (pure persistence fallback).

Applicability: During the flu season ramp-up, the last single weekly observation
carries high variance relative to the underlying trend. A 0.7/0.3 exponential
blend of the last two values reduces single-week noise while retaining 70%
recency weight, expected to reduce MAE on short-lag origins by a small margin
in periods of high week-to-week volatility.

Deviation from parent: The parent used pure persistence (last value only) for
short-lag and season-intensity ratio scaling for long-lag. This direction
replaces the short-lag branch with a two-point blend and simplifies the
long-lag branch to pure persistence, following the direction's explicit
implementation instructions.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14 and n_rows >= 2:
            # Short-lag with at least 2 rows: 0.7/0.3 exponential blend
            last_val = float(df["admissions"].iloc[-1])
            second_last_val = float(df["admissions"].iloc[-2])
            prediction = 0.7 * last_val + 0.3 * second_last_val
        else:
            # Pure persistence fallback (n_rows == 1 or target_lag_days > 14)
            prediction = float(df["admissions"].iloc[-1])

    # Ensure prediction is finite and nonnegative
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