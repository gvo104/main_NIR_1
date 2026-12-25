

```python
"""
Recent Linear Trend Extrapolation for weekly California influenza hospital admissions.

Mechanism: Fit OLS to the last 6 observations (x = 0..5), extrapolate to
target_end_date using the calendar-day gap. Falls back to seasonal naive
(same-week-last-year, i.e., closest observation to target_end_date - 364d)
when the gap from the last observation to target exceeds 28 days.
Uses the mean of all available rows if fewer than 3 observations exist.

Applicability: Optimal for short-lag regimes (gap <= 28 days) where recent
momentum is informative. The seasonal fallback handles long-lag origins where
the last observation is far from the target and trend extrapolation would be
unreliable.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # --- Edge case: fewer than 3 rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # --- Main mechanism: linear trend extrapolation (gap <= 28 days) ---
    if 0 <= gap_days <= 28:
        recent = df.tail(6)
        y = recent["admissions"].values.astype(float)
        x = np.arange(len(y), dtype=float)

        if len(y) >= 2:
            # np.polyfit returns [slope, intercept] for degree 1
            slope, intercept = np.polyfit(x, y, 1)
            target_week_offset = gap_days / 7.0
            pred = intercept + slope * (len(y) - 1 + target_week_offset)
        else:
            pred = float(y.mean())

    # --- Fallback: seasonal naive (gap > 28 days) ---
    else:
        # Same week last year: 364 days = 52 weeks, preserves day-of-week
        target_ly = target_end_date - pd.Timedelta(days=364)
        # Find the observation whose date is closest to target_ly
        diffs = (df["date"] - target_ly).abs()
        idx = diffs.idxmin()
        pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```