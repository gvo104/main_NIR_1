

```python
"""
Long-lag 364-day seasonal analogue primary for weekly California influenza
hospital admissions forecasting.

Mechanism:
- If the latest released observation is within 14 days of target_end_date
  (short-lag), compute a weighted average of the last 3 observations with
  weights 0.5 (most recent), 0.3 (second most recent), 0.2 (third most recent).
  If only 2 rows exist, use weights 0.6/0.4. If only 1 row, use pure persistence.
- If gap > 14 days (long-lag), first attempt a 364-day seasonal analogue:
  compute analogue_date = target_end_date - 364 days, find the released history
  row with the smallest absolute day distance to analogue_date (ties broken by
  earliest date). If the minimum distance is <= 14 days, use that row's
  admissions value as the forecast.
- If no row is within 14 days of the 364-day analogue, fall back to the
  multi-year month-window median: collect all rows whose calendar month falls
  within [target_month-1, target_month, target_month+1] (mod 12). If at least
  2 rows match, use their median. Otherwise fall back to the 52-week analogue
  chain: ISO-week match, season median, overall median.

All values are clamped to be nonnegative and finite.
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
        # Short-lag branch: weighted average of last 3 observations
        n = len(history)
        last_val = float(history["admissions"].iloc[-1])

        if n >= 3:
            second_last = float(history["admissions"].iloc[-2])
            third_last = float(history["admissions"].iloc[-3])
            forecast = 0.5 * last_val + 0.3 * second_last + 0.2 * third_last
        elif n == 2:
            second_last = float(history["admissions"].iloc[-2])
            forecast = 0.6 * last_val + 0.4 * second_last
        else:
            forecast = last_val
    else:
        # Long-lag branch
        # Step 1: 364-day seasonal analogue
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Compute absolute day distance to analogue for each row
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

        # Sort by distance then by date (earliest first for ties)
        sorted_hist = history.sort_values(["dist_days", "date"]).reset_index(
            drop=True
        )
        min_dist = int(sorted_hist["dist_days"].iloc[0])
        min_dist_val = float(sorted_hist["admissions"].iloc[0])

        if min_dist <= 14:
            # Direct 364-day seasonal analogue found
            forecast = min_dist_val
        else:
            # Step 2: Fall back to parent's long-lag logic
            target_month = target_end_date.month
            # Build the month window with modular arithmetic (1-based months)
            window_months = set()
            for offset in [-1, 0, 1]:
                m = (target_month - 1 + offset) % 12 + 1
                window_months.add(m)

            # Filter history rows whose month is in the seasonal window
            month_mask = history["date"].dt.month.isin(window_months)
            seasonal_rows = history.loc[month_mask, "admissions"]

            if len(seasonal_rows) >= 2:
                # Median across all years in the month window
                forecast = float(seasonal_rows.median())
            else:
                # Fallback 1: ISO week match in the analogue's ISO year
                iso_year, iso_week, _ = analogue_date.isocalendar()
                iso_cal = history["date"].dt.isocalendar()
                mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
                candidates = history.loc[mask, "admissions"]

                if len(candidates) > 0:
                    forecast = float(candidates.median())
                else:
                    # Fallback 2: median of Nov 1 – Jan 31 in the analogue's
                    # calendar year
                    year = analogue_date.year
                    nov_start = pd.Timestamp(year=year, month=11, day=1)
                    jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
                    mask2 = (history["date"] >= nov_start) & (
                        history["date"] <= jan_end
                    )
                    candidates2 = history.loc[mask2, "admissions"]

                    if len(candidates2) > 0:
                        forecast = float(candidates2.median())
                    else:
                        # Fallback 3: overall median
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