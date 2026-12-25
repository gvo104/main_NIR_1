

```python
"""
52-week analogue primary for long-lag origins in weekly California influenza
hospital admissions forecasting.

Mechanism:
- If the latest released observation is within 14 days of target_end_date, use it
  directly as a persistence forecast (captures current level for short-lag origins).
- If gap > 14 days (long-lag), compute the 52-week analogue date (target_end_date - 364 days).
  Find the row in history whose date is closest to the analogue date.
  If the absolute distance is <= 21 days, use that row's admissions value as the forecast.
  If no row is within 21 days, fall back to multi-year seasonal median:
  collect rows whose month is in {target_month-1, target_month, target_month+1} (mod 12);
  if >= 2 rows, use their median.
  If fewer than 2 seasonal rows, use overall median of all admissions.
  If history is empty, output 0.

This approach is motivated by the observation that the 52-week analogue captures
the specific seasonal week position more accurately than a broad month-window median,
particularly for the 7 long-lag origins where the parent's seasonal median approach
was less effective.
"""

import json
import os
from datetime import datetime, timedelta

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

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Persistence branch: latest observation is a direct estimate of current level
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Long-lag branch: 52-week analogue primary
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Find the row closest to the analogue date
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days
        min_dist_idx = history["dist_days"].idxmin()
        min_dist = int(history.loc[min_dist_idx, "dist_days"])

        if min_dist <= 21:
            # Primary mechanism: 52-week analogue
            forecast = float(history.loc[min_dist_idx, "admissions"])
        else:
            # Fallback 1: multi-year seasonal median
            target_month = target_end_date.month
            window_months = set()
            for offset in [-1, 0, 1]:
                m = (target_month - 1 + offset) % 12 + 1
                window_months.add(m)

            month_mask = history["date"].dt.month.isin(window_months)
            seasonal_rows = history.loc[month_mask, "admissions"]

            if len(seasonal_rows) >= 2:
                forecast = float(seasonal_rows.median())
            else:
                # Fallback 2: overall median
                forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    if not (forecast == forecast):  # NaN check
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```