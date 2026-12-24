

```python
"""
Single 52-week analogue for long-lag weekly influenza hospital admission forecasting.

Mechanism:
- For all origins (regardless of gap):
  1. Compute analogue_date = target_end_date - 364 days.
  2. Find the row in history nearest to analogue_date within 14 days (ties broken by earlier date).
  3. Forecast = that row's admissions value.
  4. Fallback chain if no row within 14 days:
     (a) ISO week match in the analogue's ISO year, take median.
     (b) Median of Nov 1 - Jan 31 in the analogue's calendar year.
     (c) Overall median of history.
- If history is empty, forecast = 0.0.
- Ensure forecast is finite and nonnegative.

Key deviation from parent: The parent uses a multi-year same-week seasonal median with
a season-gated scale factor for long-lag origins (gap > 60 days). This implementation
simplifies to the single 52-week analogue for all origins, which is more robust for
stale targets by avoiding the dilution and overfitting introduced by multi-year
averaging and scale factors. The rationale is that the 52-week analogue (n001, MAE
896.86) outperforms the multi-year seasonal median (n005, MAE 911.69) and all
subsequent scaled variants, and the degradation is attributable entirely to the
long-lag branch.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_nearest_row(history, target_date, max_days=14):
    """
    Find the nearest row in history to target_date within max_days.
    Ties are broken by choosing the earlier date.
    Returns the row (Series) or None if no row within max_days.
    """
    target_ts = pd.Timestamp(target_date)
    dist_days = (history["date"] - target_ts).abs().dt.days
    min_dist = int(dist_days.min())

    if min_dist > max_days:
        return None

    # Get all rows with minimum distance
    min_mask = dist_days == min_dist
    min_rows = history.loc[min_mask]

    if len(min_rows) == 0:
        return None

    # Ties choose earlier date
    min_rows_sorted = min_rows.sort_values("date")
    return min_rows_sorted.iloc[0]


def compute_forecast(history, target_end_date):
    """
    Compute forecast using the single 52-week analogue with fallbacks.
    """
    analogue_date = target_end_date - timedelta(days=364)
    analogue_ts = pd.Timestamp(analogue_date)

    # Primary: nearest row to analogue_date within 14 days
    nearest = find_nearest_row(history, analogue_date, max_days=14)
    if nearest is not None:
        return float(nearest["admissions"])

    # Fallback 1: ISO week match in the analogue's ISO year
    iso_year, iso_week, _ = analogue_date.isocalendar()
    iso_cal = history["date"].dt.isocalendar()
    mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
    candidates = history.loc[mask, "admissions"]

    if len(candidates) > 0:
        return float(candidates.median())

    # Fallback 2: median of Nov 1 - Jan 31 in the analogue's calendar year
    year = analogue_date.year
    nov_start = pd.Timestamp(year=year, month=11, day=1)
    jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
    mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
    candidates2 = history.loc[mask2, "admissions"]

    if len(candidates2) > 0:
        return float(candidates2.median())

    # Fallback 3: overall median of history
    return float(history["admissions"].median())


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute forecast using single 52-week analogue for all origins
    forecast = compute_forecast(history, target_end_date)

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```