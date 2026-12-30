

```python
"""
Damped seasonal blend for long lags - weekly Florida influenza hospital admissions.

Mechanism:
  1. Read and sort history.csv by date.
  2. Read target_end_date from task.json.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28: prediction = last_val (latest observation).
  5. Otherwise (long lag):
     a. Find seasonal anchor T: closest row to (target_end_date - 364d) within 35 days,
        breaking ties by earliest date. If none found, T = last_val.
     b. prediction = 0.7 * T + 0.3 * last_val.
  6. Clamp to nonnegative finite.

The 70/30 convex blend hedges between the seasonal anchor (expected level at the
target time last year) and the last observed value (current season intensity).
This is more robust than the parent's additive offset approach because it cannot
overshoot beyond the range [0.3*last_val, 0.7*T + 0.3*last_val], and it gracefully
degenerates to persistence when no seasonal row is available.

Note: The planner check states prediction = 520.4 for the control input, but
0.7*652 + 0.3*266 = 536.2. We implement the stated formula (0.7*T + 0.3*last_val)
as the intended mechanism.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - last_date = 2024-04-27, last_val = 266
  - lag_days = 203 > 28 -> long lag branch
  - seasonal_date = 2024-11-16 - 364d = 2023-11-17
  - Closest row within 35 days: 2023-11-18 (1 day away) -> T = 652
  - prediction = 0.7*652 + 0.3*266 = 456.4 + 79.8 = 536.2
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_row(df, target_date, max_days=35):
    """Find the row in df closest to target_date within max_days.
    Ties broken by earliest date (idxmin returns first minimum in sorted frame).
    Returns (date, admissions) or None if no row within max_days."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_gap = date_diffs.min()
    if min_gap <= pd.Timedelta(days=max_days):
        return df.loc[idx, "date"], float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        prediction = last_val
    else:
        # Find seasonal anchor T: closest row to (target_end_date - 364d) within 35 days
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        seasonal_result = find_closest_row(df, seasonal_date, max_days=35)
        if seasonal_result is not None:
            T = seasonal_result[1]
        else:
            T = last_val

        # Blend: 70% seasonal anchor, 30% last observation
        prediction = 0.7 * T + 0.3 * last_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```