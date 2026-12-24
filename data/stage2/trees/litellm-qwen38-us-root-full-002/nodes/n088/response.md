

```python
#!/usr/bin/env python3
"""
Seasonal-blend momentum for short lag, latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short-lag branch):
  1. Compute momentum_pred = last_val + 0.3*(last_val - prev_val).
  2. Determine target ISO week from target_end_date.
  3. Compute the Saturday of that ISO week in the year (last_obs_date.year - 1).
  4. Find the closest history date to that Saturday; if within 7 days, set
     seasonal_ref to its admissions value.
  5. If seasonal_ref found: prediction = 0.7*momentum_pred + 0.3*seasonal_ref.
  6. Fallback: if no seasonal reference within 7 days, use momentum_pred alone.
- If w > 4 (long-lag branch, unchanged from parent):
  - Determine target ISO week number from target_end_date.
  - For each distinct calendar year present in history in descending order:
    Compute the Saturday of that ISO week in that year.
    Find the closest history date to that Saturday.
    If within 7 days, select that admissions value and stop.
  - If no candidate found, fallback to median of admissions in the same calendar
    month as target_end_date if any, else overall median.
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
The short-lag branch now blends momentum-adjusted persistence (70%) with the
same-ISO-week value from the previous year (30%). This anchors the forecast to
the typical seasonal level while retaining the current trajectory signal. The
seasonal reference is most informative during onset/decline when the 2-week
momentum is noisy or atypical. The long-lag branch is unchanged.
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
            # Momentum-adjusted persistence for short lag
            prev_val = float(df["admissions"].iloc[-2])
            delta = last_val - prev_val
            alpha = 0.3
            momentum_pred = last_val + alpha * delta

            # Seasonal reference from previous year
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            prev_year = int(last_obs_date.year) - 1
            candidate = saturday_of_iso_week(prev_year, target_week)
            candidate_ts = pd.Timestamp(candidate)

            # Find closest row in history to the candidate Saturday
            diffs = (df["date"] - candidate_ts).abs()
            min_diff = diffs.min()

            seasonal_ref = None
            if min_diff <= pd.Timedelta(days=7):
                idx = diffs.idxmin()
                seasonal_ref = float(df["admissions"].iloc[idx])

            if seasonal_ref is not None:
                prediction = 0.7 * momentum_pred + 0.3 * seasonal_ref
            else:
                prediction = momentum_pred
        else:
            # Latest-season analogue: find the most recent year with a matching ISO week
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            # Get distinct calendar years present in history, in descending order
            years = sorted(df["date"].dt.year.unique(), reverse=True)

            prediction = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                # Find closest row in history to the candidate Saturday
                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                # Only accept if within 7 days (one week) of the target Saturday
                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    prediction = float(df["admissions"].iloc[idx])
                    break  # Stop at the most recent matching year

            if prediction is None:
                # Fallback: median of admissions in the same calendar month as target_end_date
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