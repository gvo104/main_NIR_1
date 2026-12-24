

```python
"""
Blend damped trend with 52-week seasonal analogue for short-lag origins,
with seasonal analogue fallback for long-lag origins.

Mechanism:
- If gap <= 14 (short-lag branch):
  a) Compute damped OLS trend on last min(6, len) rows (0.8 damping, R² threshold 0.2).
  b) Compute 52-week seasonal analogue: closest history row within 14 days of
     (target_end_date - 364 days); else ISO-week median; else Nov-Jan seasonal median;
     else overall median.
  c) If R² >= 0.2 and analogue available: forecast = 0.6 * trend + 0.4 * analogue.
  d) If R² < 0.2 and analogue available: forecast = analogue (seasonal anchor replaces persistence).
  e) If no analogue available: fall back to parent logic (trend or persistence).
- If gap > 14 (long-lag branch): use parent's seasonal analogue logic unchanged.
- Clamp to >= 0, ensure finite. If history < 3 rows, use last value directly.

Deviation from parent: In the short-lag branch, instead of using only the damped trend
(or persistence when R² < 0.2), we blend with the 52-week seasonal analogue to provide
a floor reflecting seasonal expectations. This reduces under-forecasting on origins where
the season is still ascending toward its peak, while the trend still dominates when strong.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def compute_analogue(history, target_end_date):
    """Compute 52-week seasonal analogue value. Returns None if not computable."""
    if len(history) < 3:
        return None

    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)

    # Primary: closest row within 14 days of analogue date
    dist_days = (history["date"] - analogue_ts).abs().dt.days
    min_dist_idx = dist_days.idxmin()
    min_dist = int(dist_days.loc[min_dist_idx])

    if min_dist <= 14:
        return float(history.loc[min_dist_idx, "admissions"])

    # Fallback 1: ISO week match in the analogue's ISO year
    iso_year, iso_week, _ = analogue_date.isocalendar()
    iso_cal = history["date"].dt.isocalendar()
    mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
    candidates = history.loc[mask, "admissions"]

    if len(candidates) > 0:
        return float(candidates.median())

    # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
    year = analogue_date.year
    nov_start = pd.Timestamp(year=year, month=11, day=1)
    jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
    mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
    candidates2 = history.loc[mask2, "admissions"]

    if len(candidates2) > 0:
        return float(candidates2.median())

    # Fallback 3: overall median
    return float(history["admissions"].median())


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

    # If history has < 3 rows, use last value directly
    if len(history) < 3:
        forecast = float(history["admissions"].iloc[-1])
        if not np.isfinite(forecast):
            forecast = 0.0
        forecast = max(0.0, forecast)
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days
    gap = max(0, gap)  # safety: ensure non-negative

    if gap <= 14:
        # Short-lag branch: blend damped trend with seasonal analogue
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        y = recent["admissions"].values.astype(float)
        x = np.arange(n_recent, dtype=float)

        # OLS linear regression
        slope, intercept = np.polyfit(x, y, 1)

        # Compute R²
        y_hat = intercept + slope * x
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot > 0:
            r_squared = 1.0 - ss_res / ss_tot
        else:
            r_squared = 0.0

        # Damped trend forecast
        weeks_ahead = gap // 7
        target_x = n_recent + weeks_ahead - 1
        trend_forecast = intercept + 0.8 * slope * target_x

        # Compute seasonal analogue
        analogue = compute_analogue(history, target_end_date)

        if r_squared >= 0.2 and analogue is not None:
            # Blend: trend dominates but seasonal anchor provides a floor
            forecast = 0.6 * trend_forecast + 0.4 * analogue
        elif r_squared < 0.2 and analogue is not None:
            # Weak trend: use seasonal anchor instead of persistence
            forecast = analogue
        else:
            # No analogue available: fall back to parent logic
            if r_squared >= 0.2:
                forecast = trend_forecast
            else:
                forecast = float(y[-1])
    else:
        # Long-lag branch: parent's seasonal analogue logic unchanged
        analogue = compute_analogue(history, target_end_date)
        if analogue is not None:
            forecast = analogue
        else:
            # Safety fallback (should not trigger with >= 3 rows)
            forecast = float(history["admissions"].iloc[-1])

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