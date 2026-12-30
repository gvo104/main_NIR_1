

```python
#!/usr/bin/env python3
"""
Seasonal ratio scaling for short lag, prior-year seasonal for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation:
  (1) Compute anchor_last = last_date - 365 days. Find the row in df whose
      date is closest to anchor_last within 7 days; call its value py_last.
  (2) Compute anchor_target = target_end_date - 365 days. Find the row in df
      whose date is closest to anchor_target within 7 days; call its value py_target.
  (3) If both py_last and py_target are found and py_last > 0:
      prediction = py_target * (last_value / py_last).
  (4) Fallback: if either prior-year observation is not found within 7 days,
      or py_last == 0, use prediction = last_value (persistence).
- If the gap exceeds 28 days, use the same long-lag logic as the parent:
  nearest prior-year within 7 days of target-365, else median of last 12,
  else median of all.
- Output is clipped to be nonnegative.

Applicability: The short-lag seasonal ratio captures expected seasonal
trajectory over the 1-4 week gap between last observation and target.
During building or declining seasons, the ratio of current to prior-year
at the last observation date, applied to the prior-year target value,
provides a better estimate than pure persistence.

Deviation from parent: Replaced pure last-value persistence in the short-lag
branch with seasonal ratio scaling, per planner direction n004-d000.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the admissions value from the row closest to anchor_date within max_days.
    Ties broken by earlier date. Returns None if no row within max_days."""
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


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
        last_value = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Seasonal ratio scaling for short lag
            anchor_last = last_date - timedelta(days=365)
            anchor_target = target_end_date - timedelta(days=365)

            py_last = find_nearest_value(df, anchor_last, max_days=7)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if py_last is not None and py_target is not None and py_last > 0:
                prediction = py_target * (last_value / py_last)
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag logic (same as parent)
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=7):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```