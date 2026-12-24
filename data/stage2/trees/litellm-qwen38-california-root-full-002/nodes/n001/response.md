

```python
"""
Annual Analogue (52-week prior) forecasting for weekly California influenza hospital admissions.

Mechanism: The value from the same week last year (target_end_date minus 364 days)
captures seasonal peak magnitude. Most accurate when target falls in flu season
(Nov-Feb) and the current season resembles the prior year.

Fallbacks:
- If no row within 14 days of the analogue date: use median of rows matching
  the ISO week number in the analogue's ISO year.
- If no ISO week match: use median of rows from Nov 1 to Jan 31 in the analogue's
  calendar year.
- If history has fewer than 53 rows: use overall median.

Applies to all origins; primary signal for long-lag origins (gap > 60 days)
where recent data is stale.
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

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Compute analogue date: exactly 52 weeks (364 days) before target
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
                # Fallback 3: overall median (e.g., very short history)
                forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```