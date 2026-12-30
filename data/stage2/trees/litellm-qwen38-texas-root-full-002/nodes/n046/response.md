

```python
#!/usr/bin/env python3
"""
Single-week seasonal ratio for short lag, prior-year seasonal for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short-lag branch):
  (1) recent_value = last_value (single most recent observation, W=1).
  (2) Compute anchor_last = last_date - 365 days. Find nearest row within 7 days -> py_recent.
  (3) Compute anchor_target = target_end_date - 365 days. Find nearest row within 7 days -> py_target.
  (4) If py_recent is not None and py_recent > 0 and py_target is not None:
      prediction = py_target * (recent_value / py_recent).
  (5) Fallback: if any prerequisite fails (missing prior-year value, zero denominator),
      prediction = last_value (persistence).

- If the gap exceeds 28 days (long-lag branch):
  Nearest prior-year within 7 days of target-365, else median of last 12,
  else median of all.

- Output is clipped to be nonnegative.

Applicability: The single-week ratio captures trend signals during surges and
declines more accurately than a multi-week mean. During uptrends, the 3-week
mean dilutes the current level relative to the prior-year baseline, causing
systematic under-forecasting. The single-week value preserves the current
momentum. Ancestor n010 (single-week ratio) achieved MAE 339.18 vs parent's
403.53, confirming less smoothing is better for this volatile weekly series.

Deviation from parent: Replaced W=min(3, len(df)) with W=1 in the short-lag
branch, per planner direction n022-d000.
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
            # Single-week seasonal ratio for short lag (W=1)
            recent_value = last_value

            # Find prior-year value for the last observation date
            anchor_last = last_date - timedelta(days=365)
            py_recent = find_nearest_value(df, anchor_last, max_days=7)

            # Find prior-year value for target
            anchor_target = target_end_date - timedelta(days=365)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if (
                py_recent is not None
                and py_recent > 0
                and py_target is not None
            ):
                prediction = py_target * (recent_value / py_recent)
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag logic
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