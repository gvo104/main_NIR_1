

```python
#!/usr/bin/env python3
"""
Level-adjusted seasonal anchor for long lag with damped 4-week trend for short lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Find the row closest to (last.date - 28 days), accepting only if within 14 days.
  2. If found, compute slope = (last.admissions - old.admissions) / ((last.date - old.date).days / 7).
     If the denominator is zero (same date), set slope = 0.
  3. prediction = last.admissions + 0.5 * slope (damped trend).
  4. If no suitable old row exists, fall back to persistence (last.admissions).
- If the gap exceeds 28 days (long lag):
  1. Compute seasonal_target_date = target_end_date - 365 days.
     Find the row closest to this date within 14 days (tie-break: earlier date).
     Call its admissions 'st_adm'.
  2. Compute seasonal_current_date = last_date - 365 days.
     Find the row closest to this date within 14 days (tie-break: earlier date).
     Call its admissions 'sc_adm'.
  3. If both found and sc_adm > 0:
       scale = last_admissions / sc_adm
       prediction = st_adm * scale
  4. Fallback (either not found or sc_adm == 0): prediction = st_adm (parent behavior).
     If st_adm also not found: prediction = last_admissions.
- Output is clipped to nonnegative.

Rationale:
When the current flu season is running at a different level than last year, the raw
prior-year seasonal anchor is biased. Scaling by the ratio of current to prior-year
levels at the last observed date corrects for inter-year level shifts, reducing MAE
on long-lag origins where the current season's trajectory diverges from last year.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_closest(df, target_date, max_days=14):
    """Find the row in df closest to target_date within max_days.
    Tie-break: earlier date. Returns (date, admissions) or (None, None)."""
    distances = (df["date"] - target_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None, None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["date"], candidate["admissions"]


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
            # Long lag: level-adjusted seasonal anchor
            # Step 1: Find seasonal target value (prior year at target date)
            seasonal_target_date = target_end_date - timedelta(days=365)
            st_date, st_adm = find_closest(df, seasonal_target_date, max_days=14)

            # Step 2: Find seasonal current value (prior year at last observed date)
            seasonal_current_date = last_date - timedelta(days=365)
            sc_date, sc_adm = find_closest(df, seasonal_current_date, max_days=14)

            # Step 3: Apply level scaling or fallback
            if st_adm is not None and sc_adm is not None and sc_adm > 0:
                scale = last_admissions / sc_adm
                prediction = st_adm * scale
            elif st_adm is not None:
                # Fallback: parent behavior (use seasonal anchor without scaling)
                prediction = st_adm
            else:
                # If st_adm not found either, fall back to persistence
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