

```python
"""
OLS 6-point with slope sign gate for weekly California influenza hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date (gap <= 14):
  - Take the last min(6, len(history)) rows.
  - If fewer than 2 rows, forecast = last value (persistence fallback).
  - Otherwise, fit OLS with x = 0..n-1, y = admissions.
  - If slope >= 0: forecast = intercept + slope*(n-1+h) where h = max(1, gap//7).
    This captures the rising trend during flu season onset.
  - If slope < 0: forecast = last_observed_value (persistence).
    During a declining flu season, linear extrapolation undershoots the true floor;
    persistence is more reliable.
  - Clamp to >= 0.
- If gap > 14: use the 52-week seasonal analogue logic.
  - Find the history row closest to target_end_date - 364 days (tolerance 14 days).
  - Fallback: ISO-week match in analogue's ISO year (median).
  - Fallback: median of Nov 1 – Jan 31 in analogue's calendar year.
  - Fallback: overall median.

This direction gates OLS extrapolation on the sign of the fitted slope to avoid
worst-case undershoot during decline while preserving OLS's strength during rise.
Expected to match or beat the parent's 515.39 MAE.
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
        # Short-lag branch: OLS 6-point with slope sign gate
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 2:
            # Persistence fallback: not enough data for OLS
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)

            if not np.all(np.isfinite(y)):
                forecast = 0.0
            else:
                x = np.arange(n_recent, dtype=float)
                # OLS: slope and intercept
                x_mean = np.mean(x)
                y_mean = np.mean(y)
                x_centered = x - x_mean
                y_centered = y - y_mean
                ss_xx = np.sum(x_centered ** 2)

                if ss_xx == 0:
                    # All x values are the same (shouldn't happen with n>=2)
                    forecast = float(y[-1])
                else:
                    slope = np.sum(x_centered * y_centered) / ss_xx
                    intercept = y_mean - slope * x_mean

                    h = max(1, gap // 7)

                    if slope >= 0:
                        # Rising trend: extrapolate with OLS
                        forecast = intercept + slope * (n_recent - 1 + h)
                    else:
                        # Declining trend: use persistence (last observed value)
                        forecast = float(y[-1])
    else:
        # Long-lag branch: seasonal analogue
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