

```python
#!/usr/bin/env python3
"""
Seasonal ratio uplift for short-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. anchor_target = target_end_date - 365 days. Find nearest row within 14 days → py_target.
  2. anchor_current = last_date - 365 days. Find nearest row within 14 days → py_current.
  3. If both found and py_current > 0: prediction = last_obs * (py_target / py_current).
  4. Otherwise: prediction = last_obs (persistence fallback).

- If the gap exceeds 28 days (long lag):
  prediction = last_obs (persistence).

- If history is empty, prediction = 0.0. Clip to nonnegative.

Rationale: During active flu season growth, the prior-year ratio of target-period to
current-period captures expected week-over-week growth that pure persistence misses.
The 14-day search window (wider than the parent's 7-day) improves match rate given
weekly data with occasional gaps. The fallback to persistence protects against
over-prediction when the ratio is unavailable or the season is declining.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=14):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return float(candidate["admissions"])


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
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: seasonal ratio uplift
            anchor_target = target_end_date - timedelta(days=365)
            py_target = find_nearest_value(df, anchor_target, max_days=14)

            anchor_current = last_date - timedelta(days=365)
            py_current = find_nearest_value(df, anchor_current, max_days=14)

            if py_target is not None and py_current is not None and py_current > 0:
                ratio = py_target / py_current
                prediction = last_obs * ratio
            else:
                # Fallback to persistence
                prediction = last_obs
        else:
            # Long lag: persistence
            prediction = last_obs

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```