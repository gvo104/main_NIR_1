

```python
"""
Smoothed seasonal ratio (3-week mean) for short-lag origins in Texas influenza
hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), we use a smoothed seasonal ratio forecast:
  1. Take the last 3 observations from history.
  2. For each, compute ref_date = obs_date - 364 days and find the closest
     history row within 7 days.
  3. If all 3 matches found and all matched admissions > 0:
     ratio = mean(3 obs values) / mean(3 matched last-year values).
  4. Find same-week-last-year for target_end_date (within 7 days).
  5. Forecast = max(0, ratio * target_ly_value).
  Fallback: if fewer than 3 matches found, use the available matches (minimum 1).
  If 0 matches or any denominator <= 0, fall back to last observation.

- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), use the same-week-last-year observation (target_end_date
  minus 364 days) as the forecast. Fallback: if no seasonal match within 7 days,
  use the last observation.

- If history is empty, predict 0.0.

Deviation from parent: Instead of using a single-observation ratio (last_obs /
last_year_last_obs), we average over up to 3 consecutive weeks to reduce variance
in the intensity estimate, which should lower MAE during peak season when
week-to-week noise is high relative to the underlying trend.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_closest(df, target_date, max_diff_days=7):
    """Find the row in df closest to target_date within max_diff_days.
    Returns (position, diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    min_pos = int(np.argmin(date_diffs.values))
    min_diff_days = date_diffs.iloc[min_pos].days
    if min_diff_days <= max_diff_days:
        return min_pos, min_diff_days
    return None, None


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
            # Short-lag: smoothed seasonal ratio method (3-week mean)
            n_recent = min(3, len(df))
            recent = df.iloc[-n_recent:].reset_index(drop=True)

            # For each of the last up-to-3 observations, find same-week-last-year
            obs_values = []
            ly_values = []

            for i in range(n_recent):
                obs_date = recent["date"].iloc[i]
                obs_val = float(recent["admissions"].iloc[i])
                ref_date = obs_date - timedelta(days=364)
                pos, diff = find_closest(df, ref_date, max_diff_days=7)
                if pos is not None and float(df["admissions"].iloc[pos]) > 0:
                    obs_values.append(obs_val)
                    ly_values.append(float(df["admissions"].iloc[pos]))

            # Find same-week-last-year for target
            seasonal_target = target_end_date - timedelta(days=364)
            target_pos, target_diff = find_closest(df, seasonal_target, max_diff_days=7)

            if len(obs_values) >= 1 and target_pos is not None:
                ratio = np.mean(obs_values) / np.mean(ly_values)
                target_ly_value = float(df["admissions"].iloc[target_pos])
                prediction = max(0.0, ratio * target_ly_value)
            else:
                # Fallback: use last observation
                prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: use same-week-last-year (364 days before target)
            seasonal_target = target_end_date - timedelta(days=364)
            pos, diff = find_closest(df, seasonal_target, max_diff_days=7)

            if pos is not None:
                seasonal_admissions = float(df["admissions"].iloc[pos])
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
```