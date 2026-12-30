

```python
#!/usr/bin/env python3
"""
Seasonal ratio scaling for short lag with seasonal anchor for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Compute seasonal_target_date = target_end_date - 365 days.
     Find the row in df closest to this date within 14 days (tie-break: earlier date).
     Call its admissions 'st_adm'.
  2. Compute seasonal_current_date = last_date - 365 days.
     Find the row in df closest to this date within 14 days (tie-break: earlier date).
     Call its admissions 'sc_adm'.
  3. If both found and sc_adm > 0: ratio = st_adm / sc_adm; prediction = last_admissions * ratio.
  4. Fallback (either not found or sc_adm == 0): use damped 4-week trend
     (find row near last_date - 28 days within 14 days, compute slope,
     prediction = last_admissions + 0.5*slope; if no suitable row, prediction = last_admissions).
- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row within 14 days of anchor (tie-break: earlier date).
  3. If found, prediction = that row's admissions.
  4. Fallback: persistence (last.admissions).
- Output is clipped to nonnegative.

Rationale:
The prior-year ratio between the target week and the current week captures seasonal
acceleration/deceleration better than a local linear trend. When admissions are in a
rising seasonal phase, the ratio > 1 amplifies the current level; in a falling phase,
ratio < 1 dampens it. This is expected to reduce MAE on short-lag origins where the
seasonal shape is non-linear.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_closest_row(df, target_date, max_days=14):
    """Find the row in df closest to target_date within max_days.
    Tie-break: earlier date. Returns the row or None."""
    distances = (df["date"] - target_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    return candidates.sort_values("date").iloc[0]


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
        last_admissions = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: seasonal ratio scaling
            seasonal_target_date = target_end_date - timedelta(days=365)
            seasonal_current_date = last_date - timedelta(days=365)

            st_row = find_closest_row(df, seasonal_target_date, max_days=14)
            sc_row = find_closest_row(df, seasonal_current_date, max_days=14)

            if st_row is not None and sc_row is not None and sc_row["admissions"] > 0:
                st_adm = float(st_row["admissions"])
                sc_adm = float(sc_row["admissions"])
                ratio = st_adm / sc_adm
                prediction = last_admissions * ratio
            else:
                # Fallback: damped 4-week trend
                target_old_date = last_date - timedelta(days=28)
                old_row = find_closest_row(df, target_old_date, max_days=14)
                if old_row is not None:
                    old_date = old_row["date"]
                    old_admissions = float(old_row["admissions"])
                    delta_days = (last_date - old_date).days
                    if delta_days == 0:
                        slope = 0.0
                    else:
                        slope = (last_admissions - old_admissions) / (delta_days / 7.0)
                    prediction = last_admissions + 0.5 * slope
                else:
                    prediction = last_admissions
        else:
            # Long lag: seasonal anchor
            anchor_date = target_end_date - timedelta(days=365)
            anchor_row = find_closest_row(df, anchor_date, max_days=14)
            if anchor_row is not None:
                prediction = float(anchor_row["admissions"])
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