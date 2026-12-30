

```python
#!/usr/bin/env python3
"""
Multi-week seasonal ratio for short lag, scaled prior-year for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short-lag branch):
  (1) W = min(3, len(df)). Compute recent_mean = mean of last W admissions.
  (2) For each of the last W dates d_i, compute anchor_i = d_i - 365 days.
      Find the nearest row within 7 days; collect values into py_recent_vals.
  (3) If all W prior-year values are found and all > 0:
      py_recent_mean = mean(py_recent_vals).
  (4) Compute anchor_target = target_end_date - 365. Find nearest row within 7 days -> py_target.
  (5) If py_target is not None and py_recent_mean > 0:
      prediction = py_target * (recent_mean / py_recent_mean).
  (6) Fallback: if any prerequisite fails, prediction = last_value (persistence).

- If the gap exceeds 28 days (long-lag branch):
  (1) Compute anchor_target = target_end_date - 365 days. Find nearest row within 7 days -> py_target.
  (2) Compute anchor_last = last_date - 365 days. Find nearest row within 7 days -> py_last.
  (3) If py_target is not None and py_last is not None and py_last > 0:
      prediction = py_target * (last_value / py_last).
  (4) Fallback: if py_target is found but py_last is missing or zero, use py_target (raw prior-year).
  (5) If py_target is not found, use median of last min(12, len(df)) values.

- Output is clipped to be nonnegative.

Applicability: The inter-year level ratio corrects for seasonal severity differences
when the last observation is far from the target date. If the current season is running
hotter or cooler than the prior year at the same calendar point, the raw prior-year
target value would be biased. Scaling by the ratio of current level to prior-year level
at the last observation date adjusts for this shift.

Deviation from parent: Replaced the raw prior-year lookup in the long-lag branch with
a level-scaled prior-year forecast, per planner direction n022-d001.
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
            # Multi-week seasonal ratio for short lag
            W = min(3, len(df))
            recent_values = df["admissions"].iloc[-W:]
            recent_mean = recent_values.mean()

            # Find prior-year values for each of the last W dates
            py_recent_vals = []
            for i in range(W):
                d_i = df["date"].iloc[-(W - i)]
                anchor_i = d_i - timedelta(days=365)
                val = find_nearest_value(df, anchor_i, max_days=7)
                if val is not None:
                    py_recent_vals.append(val)

            # Find prior-year value for target
            anchor_target = target_end_date - timedelta(days=365)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if (
                len(py_recent_vals) == W
                and all(v > 0 for v in py_recent_vals)
                and py_target is not None
            ):
                py_recent_mean = sum(py_recent_vals) / len(py_recent_vals)
                if py_recent_mean > 0:
                    prediction = py_target * (recent_mean / py_recent_mean)
                else:
                    prediction = last_value
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag branch: scale prior-year target by inter-year level ratio
            anchor_target = target_end_date - timedelta(days=365)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            anchor_last = last_date - timedelta(days=365)
            py_last = find_nearest_value(df, anchor_last, max_days=7)

            if py_target is not None:
                if py_last is not None and py_last > 0:
                    # Scale prior-year target by current/prior-year level ratio
                    prediction = py_target * (last_value / py_last)
                else:
                    # Fallback: raw prior-year value
                    prediction = py_target
            else:
                # Fallback: median of last min(12, len(df)) values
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