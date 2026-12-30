"""
Seasonal ratio method for short-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), we use a seasonal ratio forecast:
  1. Compute ref_date = last_obs_date - 364 days (same week last year as the last observation).
  2. Find the history row closest to ref_date; if within 7 days and its admissions > 0,
     compute ratio = last_obs_admissions / that_admissions.
  3. Compute seasonal_target = target_end_date - 364 days (same week last year as the target).
  4. Find the history row closest to seasonal_target; if within 7 days,
     prediction = max(0, ratio * that_admissions).
  Fallbacks: if either seasonal row is not found within 7 days, or the denominator
  is <= 0, use prediction = max(0, last_obs_admissions).

- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), use the same-week-last-year observation (target_end_date
  minus 364 days) as the forecast. Fallback: if no seasonal match within 7 days,
  use the last observation.

- If history is empty, predict 0.0.

This method captures the current flu season's relative intensity via the ratio of
the latest observation to its same-week-last-year counterpart, then projects that
intensity onto last year's target-week value. It adapts to both seasonal timing
and interannual variation, which pure persistence or trend extrapolation cannot.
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
            # Short-lag: seasonal ratio method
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

            # Check conditions for the ratio method
            if (
                ref_diff_days <= 7
                and date_diffs_target.iloc[target_pos].days <= 7
                and float(df["admissions"].iloc[ref_pos]) > 0
            ):
                ref_admissions = float(df["admissions"].iloc[ref_pos])
                target_admissions = float(df["admissions"].iloc[target_pos])
                ratio = last_obs_admissions / ref_admissions
                prediction = max(0.0, ratio * target_admissions)
            else:
                # Fallback: use last observation
                prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: use same-week-last-year (364 days before target)
            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs = (df["date"] - seasonal_target).abs()
            min_pos = int(np.argmin(date_diffs.values))
            min_diff_days = date_diffs.iloc[min_pos].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_pos])
                prediction = max(0.0, seasonal_admissions)
            else:
                # Fallback: no seasonal match within 7 days, use last observation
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
