

```python
"""
OLS linear trend with 8-point window for short-lag origins, with 52-week seasonal
analogue fallback for long-lag origins, for weekly California influenza hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date (gap <= 14):
  - Take the last min(8, len(history)) rows.
  - If fewer than 3 rows, forecast = last value (persistence fallback).
  - Otherwise, fit OLS with x = 0..n-1, y = admissions.
  - forecast = intercept + slope * (n-1+h) where h = max(1, gap//7).
  - Clamp to >= 0.
- If gap > 14: use the 52-week seasonal analogue logic (unchanged from parent).

This direction (n023-d000) reverts from the parent's Holt's double exponential smoothing
back to OLS linear trend, but widens the window from 6 to 8 points. The hypothesis is that
8 points yield a more stable slope than 6, reducing variance in trend extrapolation during
flu onset. The parent (Holt's) achieved MAE 515.39; the earlier OLS-6 variant achieved 482.90.
Widening to 8 points keeps the proven OLS mechanism while stabilizing the slope estimate
without introducing stale data—8 weeks is still well within a single seasonal phase.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep only rows on or before issue_date (safety filter)
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Check if all admissions are 0
    if history["admissions"].sum() == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # OLS linear trend branch with 8-point window
        n_recent = min(8, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 3:
            # Persistence fallback: not enough data for OLS
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)

            # Check for NaN/Inf
            if not np.all(np.isfinite(y)):
                forecast = 0.0
            else:
                x = np.arange(n_recent, dtype=float)
                # OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xy = np.sum((x - x_mean) * (y - y_mean))
                ss_xx = np.sum((x - x_mean) ** 2)

                if ss_xx == 0:
                    # Degenerate case (shouldn't happen with n >= 2)
                    forecast = float(y[-1])
                else:
                    slope = ss_xy / ss_xx
                    intercept = y_mean - slope * x_mean
                    h = max(1, gap // 7)
                    forecast = intercept + slope * (n_recent - 1 + h)
    else:
        # Seasonal analogue branch
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Find the row closest to the analogue date
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

        min_dist_idx = history["dist_days"].idxmin()
        min_dist = int(history.loc[min_dist_idx, "dist_days"])

        if min_dist <= 14:
            # Primary mechanism: direct 52-week analogue (tolerance up to 14 days)
            forecast = float(history.loc[min_dist_idx, "admissions"])
        else:
            # Fallback 1: ISO week match in the analogue's ISO year
            iso_year, iso_week, _ = analogue_date.isocalendar()
            iso_cal = history["date"].dt.isocalendar()
            mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
            candidates = history.loc[mask, "admissions"]

            if len(candidates) > 0:
                forecast = float(candidates.median())
            else:
                # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
                year = analogue_date.year
                nov_start = pd.Timestamp(year=year, month=11, day=1)
                jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
                mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
                candidates2 = history.loc[mask2, "admissions"]

                if len(candidates2) > 0:
                    forecast = float(candidates2.median())
                else:
                    # Fallback 3: overall median
                    forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```