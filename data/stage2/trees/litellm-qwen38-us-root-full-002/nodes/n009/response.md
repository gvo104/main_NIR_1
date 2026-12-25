

```python
#!/usr/bin/env python3
"""
Multi-year same-week average for long-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4: fit OLS on last min(6, n) observations, extrapolate to target, clip >= 0 (short-lag linear trend, same as parent).
- If n >= 2 and w > 4: determine target ISO week number from target_end_date. For each distinct calendar year Y present in the history dates, compute candidate_date = the Saturday in ISO week (target_week) of year Y. Find the row in history whose date is closest to candidate_date, but only include it if within 7 days. prediction = mean of collected values.
- Fallback: if fewer than 1 value collected, use the overall median of history admissions.
- Clip to >= 0. If n == 1: use that value. If n == 0: prediction = 0.0.

Deviation from instructions: A 7-day proximity threshold is added to exclude years where no observation exists near the target ISO week (e.g., the current year when history ends well before the target date). Without this, the "closest row" for a missing year would be hundreds of days away, contaminating the average with an irrelevant value.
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
    last_obs_date = df["date"].iloc[-1]

    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # Linear trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        b = ss_xy / ss_xx
        a = y_mean - b * x_mean

        x_target = (m - 1) + w
        prediction = a + b * x_target
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Multi-year same-week average
        target_iso = target_end_date.isocalendar()
        target_week = target_iso[1]  # ISO week number

        # Get distinct calendar years present in history
        years = sorted(df["date"].dt.year.unique())

        values = []
        for year in years:
            candidate = saturday_of_iso_week(int(year), target_week)
            candidate_ts = pd.Timestamp(candidate)

            # Find closest row in history
            diffs = (df["date"] - candidate_ts).abs()
            min_diff = diffs.min()

            # Only include if within 7 days (one week) of the target Saturday
            if min_diff <= pd.Timedelta(days=7):
                idx = diffs.idxmin()
                values.append(float(df["admissions"].iloc[idx]))

        if len(values) >= 1:
            prediction = float(np.mean(values))
        else:
            # Fallback: overall median of all admissions
            prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

    elif n == 1:
        prediction = float(df["admissions"].iloc[0])

    else:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```