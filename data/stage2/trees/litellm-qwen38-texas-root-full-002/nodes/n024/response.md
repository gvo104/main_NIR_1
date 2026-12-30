

```python
#!/usr/bin/env python3
"""
Damped 4-week trend for short lag with seasonal anchor for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Find the row closest to (last.date - 28 days), accepting only if within 14 days.
  2. If found, compute slope = (last.admissions - old.admissions) / ((last.date - old.date).days / 7).
     If the denominator is zero (same date), set slope = 0.
  3. prediction = last.admissions + 0.5 * slope (damped trend).
  4. If no suitable old row exists, fall back to persistence (last.admissions).
- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row within 14 days of anchor (tie-break: earlier date).
  3. If found, prediction = that row's admissions.
  4. Fallback: persistence (last.admissions).
- Output is clipped to nonnegative.

Deviation from parent:
- The short-lag branch now adds a damped 4-week slope instead of pure persistence.
  This captures recent momentum when admissions are clearly rising or falling,
  while producing nearly the same forecast when the trend is flat.
"""

import json
import os
from datetime import datetime, timedelta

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
        last_admissions = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: damped 4-week trend
            target_old_date = last_date - timedelta(days=28)
            distances = (df["date"] - target_old_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                old_row = candidates.sort_values("date").iloc[0]
                old_date = old_row["date"]
                old_admissions = old_row["admissions"]

                delta_days = (last_date - old_date).days
                if delta_days == 0:
                    slope = 0.0
                else:
                    slope = (last_admissions - old_admissions) / (delta_days / 7.0)

                prediction = last_admissions + 0.5 * slope
            else:
                # No suitable old row, fall back to persistence
                prediction = last_admissions
        else:
            # Long lag: seasonal anchor
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                prediction = last_admissions

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```