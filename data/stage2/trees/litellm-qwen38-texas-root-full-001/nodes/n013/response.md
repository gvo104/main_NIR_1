

```python
"""
Trend-adjusted persistence for short-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), we use a trend-adjusted persistence forecast. If the 2-week trend
  (last_obs - obs_2_weeks_ago, i.e. iloc[-3]) is positive, we add half that trend
  to the last observation to capture upward momentum. If the trend is non-positive,
  we fall back to simple persistence (last observation).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), we use the same-week-last-year observation (target_end_date
  minus 364 days) as in the parent.
- Fallback: if no history row exists within 7 days of the seasonal target, use the
  last observation. If history is empty, use 0.0.

Note: The planner check references a 1-week change (182 - 95 = 87), but both the
hypothesis ("2-week change") and the implementation instructions ("iloc[-3],
observation 2 weeks ago") specify a 2-week lookback. We implement the 2-week
change as stated in the instructions.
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
            # Short-lag: trend-adjusted persistence
            if len(df) >= 3:
                obs_2_weeks_ago = float(df["admissions"].iloc[-3])
                trend = last_obs_admissions - obs_2_weeks_ago
                if trend > 0:
                    prediction = max(0.0, last_obs_admissions + 0.5 * trend)
                else:
                    prediction = max(0.0, last_obs_admissions)
            else:
                prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: use same-week-last-year (364 days before target)
            seasonal_target = target_end_date - timedelta(days=364)

            # Find the row in history whose date is closest to seasonal_target
            date_diffs = (df["date"] - seasonal_target).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff_days = date_diffs.loc[min_diff_idx].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_diff_idx])
                prediction = max(0.0, seasonal_admissions)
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
```