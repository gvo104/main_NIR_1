

```python
"""
Holt's double exponential smoothing for short-lag origins with 52-week seasonal
analogue fallback for weekly California influenza hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date (gap <= 14):
  - Take the last min(6, len(history)) rows.
  - If fewer than 2 rows, use the last value (persistence fallback).
  - Apply Holt's double exponential smoothing with fixed alpha=0.5, beta=0.3.
  - Initialize: L = y[0], T = 0.
  - For t=1..n-1: L_new = alpha*y[t] + alpha*(L+T); T = beta*(L_new - L) + (1-beta)*T.
  - h = gap // 7 (weeks ahead).
  - forecast = L + h * T. Clamp to >= 0.
- If gap > 14: use the 52-week seasonal analogue logic (unchanged from parent).

This improves upon the parent's OLS linear trend extrapolation for short-lag origins
by adaptively tracking level and trend separately with exponential weighting.
Holt's method naturally damps the trend projection, which reduces overshoot on
non-monotonic recent patterns (e.g., dips before spikes in flu season onset).
All parameters are fixed, making execution fully deterministic and fast.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def holt_forecast(y, alpha, beta, h):
    """Apply Holt's double exponential smoothing and forecast h periods ahead."""
    n = len(y)
    L = float(y[0])
    T = 0.0
    for t in range(1, n):
        L_old = L
        L = alpha * float(y[t]) + alpha * (L_old + T)
        T = beta * (L - L_old) + (1.0 - beta) * T
    return L + h * T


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
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Holt's exponential smoothing branch
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 2:
            # Persistence fallback: not enough data for Holt's
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)

            # Check for NaN/Inf
            if not np.all(np.isfinite(y)):
                forecast = 0.0
            else:
                alpha = 0.5
                beta = 0.3
                h = max(1, gap // 7)
                forecast = holt_forecast(y, alpha, beta, h)
    else:
        # Seasonal analogue branch (parent logic unchanged)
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