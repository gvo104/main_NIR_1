

```python
#!/usr/bin/env python3
"""
Multi-year seasonal ratio for short lag, latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short lag):
  1. Get ISO week number of last_obs_date (last_week) and ISO week number of
     target_end_date (target_week).
  2. For each distinct calendar year present in history, compute the Saturday of
     last_week and the Saturday of target_week in that year using
     saturday_of_iso_week.
  3. Use find_closest_value (within 7 days) to retrieve both values from history.
  4. For each year where both values are found and the denominator > 0, compute
     ratio_y = target_val_y / last_val_y.
  5. If at least one ratio exists: prediction = last_val * mean(all ratios).
  6. Fallback: if no year yields a valid ratio, use persistence (prediction = last_val).
- If w > 4 (long lag): latest-season analogue (most recent year with matching ISO week).
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
- The parent uses only the previous calendar year's ratio (e.g., 2023 week-47 /
  2023 week-45 when last observation is in 2024). A single flu season can have an
  anomalous peak timing, making that single ratio noisy. This implementation
  averages the target-week/last-week ratio across ALL available years in the
  history, reducing sensitivity to any one year's atypical seasonal shape.
  The 28 short-lag origins dominate the MAE, so robustifying this ratio has the
  largest expected leverage.

Note on the check description:
- The check mentions "week-47 value 3422 at 2023-11-18" but 2023-11-18 falls in
  ISO week 46, not 47. The correct week-47 Saturday in 2023 is 2023-11-25
  (value 4387 from calendar_rows). The implementation uses ISO week numbers
  derived from the actual dates, so it correctly identifies the right Saturdays.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def find_closest_value(df, target_ts, max_days=7):
    """Find the admissions value closest to target_ts within max_days. Return None if not found."""
    diffs = (df["date"] - target_ts).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = diffs.idxmin()
        return float(df["admissions"].iloc[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short lag: multi-year seasonal ratio
            last_iso = last_obs_date.isocalendar()
            last_week = last_iso[1]  # ISO week number of last observed date

            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number of target

            years = sorted(df["date"].dt.year.unique())

            ratios = []
            for year in years:
                sat_last_week = saturday_of_iso_week(int(year), last_week)
                sat_target_week = saturday_of_iso_week(int(year), target_week)

                last_val_y = find_closest_value(df, pd.Timestamp(sat_last_week))
                target_val_y = find_closest_value(df, pd.Timestamp(sat_target_week))

                if (
                    last_val_y is not None
                    and target_val_y is not None
                    and last_val_y > 0
                ):
                    ratios.append(target_val_y / last_val_y)

            if len(ratios) > 0:
                prediction = last_val * float(np.mean(ratios))
            else:
                # Fallback: persistence when no year yields a valid ratio
                prediction = last_val
        else:
            # Long lag: latest-season analogue
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            years = sorted(df["date"].dt.year.unique(), reverse=True)

            prediction = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    prediction = float(df["admissions"].iloc[idx])
                    break

            if prediction is None:
                # Fallback: median of admissions in the same calendar month
                target_month = target_end_date.month
                same_month = df[df["date"].dt.month == target_month]
                if len(same_month) > 0:
                    prediction = float(same_month["admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```