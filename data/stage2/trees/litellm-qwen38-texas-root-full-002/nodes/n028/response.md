

```python
#!/usr/bin/env python3
"""
Short-lag persistence with long-lag seasonal naive for weekly Texas influenza
hospital admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Compute target_lag_days = (target_end_date - last_date).days.
- If target_lag_days <= 28: prediction = admissions of the last row (persistence).
- If target_lag_days > 28:
  1. anchor = target_end_date - 365 days.
  2. Find nearest row to anchor within 7 days (ties broken by earlier date).
  3. If none, find nearest row within 35 days.
  4. If still none, prediction = median of last min(12, len) rows (or all if fewer).
  5. If a seasonal row is found, prediction = that row's admissions.
- Clip to >= 0 and write finite JSON.

Deviation from parent: The parent used mean of last 3 weeks for short lag.
This implementation uses the single latest observation (persistence) for short lag,
which is more responsive to recent level changes and avoids flattening across
adjacent origins. A 35-day fallback window is added before the median fallback.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value as float, or None if no row is within max_days.
    Ties are broken by earlier date.
    """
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

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long lag branch: seasonal naive
            anchor = target_end_date - timedelta(days=365)

            # Try 7-day window first
            seasonal_val = find_nearest_value(df, anchor, max_days=7)

            if seasonal_val is None:
                # Try 35-day window
                seasonal_val = find_nearest_value(df, anchor, max_days=35)

            if seasonal_val is not None:
                prediction = seasonal_val
            else:
                # Fallback: median of last min(12, len(df)) rows
                n = min(12, len(df))
                prediction = float(df["admissions"].iloc[-n:].median())

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```