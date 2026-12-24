

```python
#!/usr/bin/env python3
"""
Multi-year seasonal target-week average blended with last observation for weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    (1) Determine the ISO week of target_end_date.
    (2) For each distinct calendar year in history, compute the Saturday of that ISO week.
        Find the closest history date within 7 days; collect its admissions value.
    (3) seasonal_avg = mean of all collected values.
        Fallback: if no values collected, use the last observation value.
    (4) prediction = 0.7 * last_obs_value + 0.3 * seasonal_avg.
    Clip to >= 0.
- If n >= 2 and w > 4 (long-lag branch):
    Retain parent's multi-year same-week average unchanged.
    Determine target ISO week from target_end_date.
    For each distinct calendar year in history, compute the Saturday of that ISO week.
    Find the closest history date to that Saturday; include it only if within 7 days.
    prediction = mean of collected values.
    Fallback: if no values collected, use overall median of admissions.
- Clip to >= 0. Write finite JSON.

Deviation from parent: The short-lag branch replaces the shrunken OLS trend with a
seasonal blend (0.7 * last_obs + 0.3 * multi-year same-week average). This anchors
the forecast to the expected seasonal magnitude while respecting the current year's
actual level, reducing error from pure persistence or pure seasonal extrapolation.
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


def compute_seasonal_avg(df, target_end_date):
    """Compute multi-year average of the target ISO week across available prior years.
    
    Returns the mean of matched values, or None if no values are found.
    """
    target_iso = target_end_date.isocalendar()
    target_week = target_iso[1]  # ISO week number

    years = sorted(df["date"].dt.year.unique())

    values = []
    for year in years:
        candidate = saturday_of_iso_week(int(year), target_week)
        candidate_ts = pd.Timestamp(candidate)

        diffs = (df["date"] - candidate_ts).abs()
        min_diff = diffs.min()

        if min_diff <= pd.Timedelta(days=7):
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

    if len(values) >= 1:
        return float(np.mean(values))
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
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short-lag branch: seasonal blend with last observation
            last_val = float(df["admissions"].iloc[-1])
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = 0.7 * last_val + 0.3 * seasonal_avg
            else:
                # Fallback: no seasonal values found, use last observation
                prediction = last_val
            prediction = max(0.0, prediction)

        else:
            # Long-lag branch: multi-year same-week average (unchanged from parent)
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = seasonal_avg
            else:
                prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```