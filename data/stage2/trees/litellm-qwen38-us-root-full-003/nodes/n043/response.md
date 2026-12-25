

```python
"""
Seasonal analog for long-lag origins with persistence for short-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date = max date, y_last = its admissions.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 21: forecast = y_last (persistence).
  7. If gap_days > 21: compute anchor = target_end_date - 364 days.
     Find the row in the filtered history whose date is closest to anchor
     (within +/- 7 days to ensure same week alignment). If found, forecast =
     that row's admissions. If no row within +/- 7 days of anchor exists,
     fall back to forecast = y_last.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  For long-lag origins where the last observation is more than 3 weeks before
  the target week, the previous year's value at the same calendar week (364
  days prior, preserving Saturday alignment) is a better predictor than the
  last stale spring observation because it directly captures the seasonal
  level at the target time.

Deviation from parent:
  The parent used a 12-week EW average for long-lag origins, which averages
  declining spring values and discards the direct seasonal reference. This
  implementation replaces that with the exact seasonal analog (364 days prior),
  which is a stronger signal for the target week's level.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 21:
            forecast = y_last
        else:
            # Seasonal analog: target_end_date minus 364 days (exactly 52 weeks)
            anchor = target_end_date - pd.Timedelta(days=364)
            # Find the row closest to anchor within +/- 7 days
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=7)

            if mask.any():
                closest_idx = date_diffs[mask].idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback to persistence if no seasonal analog available
                forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```