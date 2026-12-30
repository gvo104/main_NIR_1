

```python
"""
Seasonal ratio method for both short-lag and long-lag origins in Texas influenza
hospital admissions.

Mechanism:
- For short-lag origins (last obs within 28 days of target_end_date):
  Seasonal ratio with single observation (unchanged from parent).

- For long-lag origins (last obs more than 28 days before target_end_date):
  1. Compute ref_date = last_obs_date - 364 days.
  2. Find the closest history row to ref_date within 7 days.
  3. If found and its admissions > 0: ratio = last_obs_admissions / matched_ly_admissions.
  4. Find same-week-last-year for target_end_date (target_end_date - 364 days) within 7 days.
  5. If found: forecast = max(0, ratio * target_ly_value).
  Fallback chain: if ref match not found or denominator <= 0, use same-week-last-year
  of target (parent's method). If that's also not found, use last observation.

- If history is empty, predict 0.0.

This extends the parent's seasonal ratio to long-lag origins, capturing interannual
intensity differences that the parent's unadjusted same-week-last-year misses.
When the current season is running above or below last year at the same calendar
point, projecting that ratio forward to the target week reduces error.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])

        # Compute lag in days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: seasonal ratio method (unchanged from parent)
            ref_date = last_obs_date - timedelta(days=364)
            date_diffs_ref = (df["date"] - ref_date).abs()
            ref_pos = int(np.argmin(date_diffs_ref.values))
            ref_diff_days = date_diffs_ref.iloc[ref_pos].days

            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs_target = (df["date"] - seasonal_target).abs()
            target_pos = int(np.argmin(date_diffs_target.values))
            target_diff_days = date_diffs_target.iloc[target_pos].days

            if (
                ref_diff_days <= 7
                and target_diff_days <= 7
                and float(df["admissions"].iloc[ref_pos]) > 0
            ):
                ref_admissions = float(df["admissions"].iloc[ref_pos])
                target_admissions = float(df["admissions"].iloc[target_pos])
                ratio = last_obs_admissions / ref_admissions
                prediction = max(0.0, ratio * target_admissions)
            else:
                prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: seasonal ratio extended (new direction)
            # Step 1: Find same-week-last-year as the last observation
            ref_date = last_obs_date - timedelta(days=364)
            date_diffs_ref = (df["date"] - ref_date).abs()
            ref_pos = int(np.argmin(date_diffs_ref.values))
            ref_diff_days = date_diffs_ref.iloc[ref_pos].days

            # Step 2: Find same-week-last-year as the target
            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs_target = (df["date"] - seasonal_target).abs()
            target_pos = int(np.argmin(date_diffs_target.values))
            target_diff_days = date_diffs_target.iloc[target_pos].days

            # Step 3: Try the ratio method
            if (
                ref_diff_days <= 7
                and target_diff_days <= 7
                and float(df["admissions"].iloc[ref_pos]) > 0
            ):
                ref_admissions = float(df["admissions"].iloc[ref_pos])
                target_admissions = float(df["admissions"].iloc[target_pos])
                ratio = last_obs_admissions / ref_admissions
                prediction = max(0.0, ratio * target_admissions)
            elif target_diff_days <= 7:
                # Fallback: use same-week-last-year of target (parent's method)
                prediction = max(0.0, float(df["admissions"].iloc[target_pos]))
            else:
                # Fallback: use last observation
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```