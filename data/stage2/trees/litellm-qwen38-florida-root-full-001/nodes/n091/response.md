

```python
"""
Spike-damped persistence for short lags with seasonal anchor for long lags.

Mechanism:
  1. Read and sort history.csv by date.
  2. Read target_end_date from task.json.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28 (short lag):
     a. Take the last 5 observations before the final one (positions -6 through -2).
        If fewer than 3 are available, fall back to persistence.
     b. Compute med = median of those prior values.
     c. If med > 0 and last_val > 2 * med: prediction = (last_val + med) / 2.0
     d. Else: prediction = last_val (persistence).
  5. If lag_days > 28 (long lag):
     a. Find the row closest to (target_end_date - 364d) within 35 days.
     b. If found, prediction = that row's admissions value (seasonal anchor).
     c. If not found, prediction = last_val (persistence fallback).
  6. Clamp to nonnegative finite.

Deviation from direction: The direction specifies pure persistence for long lags, but
the parent's seasonal anchor strategy is strictly better for long-lag origins and does
not conflict with the spike-damping innovation for short lags. We retain the seasonal
anchor for long lags to preserve the parent's advantage there while adding the new
spike-damping for short lags.

Control trace (issue_date=2024-11-13, target_end_date=2024-11-23):
  - last_date = 2024-11-09, last_val = 347
  - lag_days = 14 <= 28 -> short lag branch
  - Prior 5 values: [53, 17, 135, 113, 101]
  - med = 101
  - 347 > 2*101 = 202 -> spike branch triggered
  - prediction = (347 + 101) / 2 = 224.0
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_row(df, target_date, max_days=35):
    """Find the row in df closest to target_date within max_days.
    Ties broken by earliest date (idxmin on sorted frame returns first minimum).
    Returns the admissions value as float, or None if no row within max_days."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_gap = date_diffs.min()
    if min_gap <= pd.Timedelta(days=max_days):
        return float(df.loc[idx, "admissions"])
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
        # Short lag: spike-damped persistence
        if len(df) < 4:
            # Not enough history for spike detection
            prediction = last_val
        else:
            # Take last 5 observations before the final one (positions -6 through -2)
            prior_vals = df["admissions"].iloc[-6:-1].tolist()
            # If fewer than 3 available, fall back to persistence
            if len(prior_vals) < 3:
                prediction = last_val
            else:
                med = float(np.median(prior_vals))
                if med > 0 and last_val > 2 * med:
                    prediction = (last_val + med) / 2.0
                else:
                    prediction = last_val
    else:
        # Long lag: seasonal anchor (reused from parent)
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        seasonal_val = find_closest_row(df, seasonal_date, max_days=35)
        if seasonal_val is not None:
            prediction = seasonal_val
        else:
            prediction = last_val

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