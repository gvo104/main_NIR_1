

```python
"""
Simple persistence for short-lag, seasonal match for long-lag origins in Texas
influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, filter to rows with date <= issue_date.
- If no rows remain, predict 0.0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28 (short-lag): prediction = max(0, last_obs_admissions).
  This is pure persistence — no trend adjustment. The parent's trend adjustment
  (adding half the 2-week change) was found to add noise without improving
  accuracy, so it is removed here.
- If lag_days > 28 (long-lag): compute seasonal_target = target_end_date - 364 days.
  Find the history row whose date is closest to seasonal_target. If within 7 days,
  use that row's admissions; otherwise fall back to the last observation.
- Write {"prediction": value} to ./working/prediction.json.

Deviation from parent: The parent added 0.5 * (last_obs - obs_2_weeks_ago) when
the 2-week trend was positive. This direction removes that adjustment entirely,
using pure persistence for all short-lag origins. The rationale is that n000
(pure persistence) scored MAE 514.29 and n005 (persistence + seasonal) scored
529.8, both substantially better than the parent's 564.67.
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
            # Short-lag: pure persistence (no trend adjustment)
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