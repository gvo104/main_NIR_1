

```python
"""
Damped bidirectional OLS trend for short-lag origins with 52-week seasonal
analogue fallback for weekly California influenza hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date (gap <= 14):
  - Take the last min(6, len(history)) rows.
  - If fewer than 3 rows, use the last value (persistence fallback).
  - Fit OLS linear regression with x = 0..n-1 (week indices) and y = admissions.
  - If R² >= 0.2 (any slope sign): forecast = intercept + 0.8 * slope * target_x,
    where target_x = n + gap//7 - 1. Clamp to >= 0.
  - If R² < 0.2: forecast = last value (persistence).
- If gap > 14: use 52-week seasonal analogue logic (closest date, ISO week match,
  seasonal median, overall median fallbacks).

Deviation from parent: The parent only extrapolates when slope > 0. This version
allows negative slopes as well, but applies a 0.8 damping factor to the slope in
all cases. This reduces overestimation on post-peak (declining) origins where
persistence would overestimate by the amount of decline over the forecast horizon,
and slightly reduces overshoot on rising origins by tempering the extrapolation.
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
        # Damped bidirectional trend branch
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 3:
            # Persistence fallback: not enough data for a meaningful trend
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            # OLS linear regression via numpy polyfit
            slope, intercept = np.polyfit(x, y, 1)

            # Compute R²
            y_hat = intercept + slope * x
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)

            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                r_squared = 0.0

            if r_squared >= 0.2:
                # Damped trend extrapolation (works for both positive and negative slopes)
                weeks_ahead = gap // 7
                target_x = n_recent + weeks_ahead - 1
                forecast = intercept + 0.8 * slope * target_x
            else:
                # Persistence fallback: trend not significant
                forecast = float(y[-1])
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