"""
Damped seasonal blend for long-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins, 28 of 35), the last observation is the best predictor (short-run persistence).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins, 7 of 35 with 161-203 day gaps), we blend 60% of the
  same-week-last-year observation (target_end_date minus 364 days) with 40% of the
  last observation. This damps the seasonal signal to reduce systematic
  over-prediction observed when using the pure seasonal value alone.
- Fallback: if no history row exists within 7 days of the seasonal target, use the
  last observation. If history is empty, use 0.0.

This improves over the parent (pure seasonal value) by reducing over-prediction on
long-lag origins where the seasonal value tends to be ~78 units too high on average.
"""

import json
import os
from datetime import timedelta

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
            # Short-lag: use last observation
            prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: blend seasonal (60%) and last observation (40%)
            seasonal_target = target_end_date - timedelta(days=364)

            # Find the row in history whose date is closest to seasonal_target
            date_diffs = (df["date"] - seasonal_target).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff_days = date_diffs.loc[min_diff_idx].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_diff_idx])
                prediction = max(
                    0.0, 0.6 * seasonal_admissions + 0.4 * last_obs_admissions
                )
            else:
                # Fallback: no seasonal match within 7 days, use last observation
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
