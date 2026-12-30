

```python
#!/usr/bin/env python3
"""
Short-lag 3-week linear trend for weekly Texas influenza hospital admissions.

Mechanism: When the gap between the last observation and the target date is
small (0 to 21 days), we fit a linear trend through the last 3 (or fewer)
observations and extrapolate to the target date. This captures within-season
acceleration or decline that a fixed prior-year analogue would discard.

If the gap exceeds 21 days (or is negative), we fall back to the 52-week
seasonal analogue: find the history row closest to target_end_date - 364 days
within 14 days. If no such row exists, use the mean of the last 4 observations.

Applicability: The trend branch is most useful during active flu seasons when
admissions are changing rapidly week-over-week. The analogue branch handles
longer lags where the last observation is too stale for a meaningful trend.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= tolerance_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        d_last = df["date"].iloc[-1]
        gap_days = (target_end_date - d_last.to_pydatetime()).days

        if 0 <= gap_days <= 21:
            # Trend branch: last 3 rows or fewer
            n = min(3, len(df))
            recent = df.tail(n).reset_index(drop=True)

            if n == 1:
                prediction = float(recent["admissions"].iloc[0])
            else:
                # Fit y = alpha + beta * ((date - first_date).days / 7)
                first_date = recent["date"].iloc[0]
                x = ((recent["date"] - first_date).dt.days / 7.0).values.astype(float)
                y = recent["admissions"].values.astype(float)

                x_mean = x.mean()
                y_mean = y.mean()
                sxx = float(np.sum((x - x_mean) ** 2))

                if sxx == 0.0 or not math.isfinite(sxx):
                    prediction = float(recent["admissions"].iloc[-1])
                else:
                    sxy = float(np.sum((x - x_mean) * (y - y_mean)))
                    beta = sxy / sxx
                    alpha = y_mean - beta * x_mean

                    x_target = (target_end_date - first_date.to_pydatetime()).days / 7.0
                    prediction = alpha + beta * x_target

                    if not math.isfinite(prediction):
                        prediction = float(recent["admissions"].iloc[-1])

            # Replace negative values by 0
            if prediction < 0:
                prediction = 0.0
        else:
            # Analogue branch: 52-week seasonal analogue
            d0 = pd.Timestamp(target_end_date - timedelta(days=364))
            v1 = find_analogue_value(df, d0, tolerance_days=14)

            if v1 is not None:
                prediction = v1
            else:
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```