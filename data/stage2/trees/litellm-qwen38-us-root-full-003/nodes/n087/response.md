

```python
"""
Short-lag positive trend with prior-year cap.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date/y_last be the last row and prev_date/y_prev the previous row.
  5. gap = (target_end_date - last_date).days
  6. If gap <= 21, len >= 2, y_last > 0, y_prev > 0, and y_last > y_prev:
     a. days_between = (last_date - prev_date).days
     b. If days_between > 0: trend = y_last + ((y_last - y_prev) / days_between) * gap
        Else: trend = y_last
     c. If trend is nonfinite, use y_last.
     d. Find seasonal row with date == target_end_date - 364 days.
     e. If seasonal exists and seasonal >= y_last: forecast = min(trend, seasonal)
        Else: forecast = trend if trend > y_last else y_last
  7. All other cases: forecast = y_last (persistence).
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  This improves upon pure persistence by extrapolating the last positive
  day-to-day change to the actual target gap when the gap is short (<= 21 days)
  and the series is rising. The prior-year same-week value (364 days before
  target_end_date) serves as a cap to prevent over-extrapolation.

  On flat or declining weeks, persistence is retained as the forecast.
  On long-gap origins (> 21 days), persistence is also retained since the
  trend extrapolation would be unreliable over multi-month horizons.

Control trace (sample n087):
  issue_date=2024-11-13, target_end_date=2024-11-23
  last_date=2024-11-09, y_last=2516
  prev_date=2024-11-02, y_prev=1440
  gap=14, days_between=7
  trend = 2516 + (1076/7)*14 = 2516 + 2152 = 4668
  seasonal_date = 2024-11-23 - 364d = 2023-11-25, admissions=4387
  4387 >= 2516, so forecast = min(4668, 4387) = 4387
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
        gap = (target_end_date - last_date).days

        if (
            gap <= 21
            and len(df) >= 2
            and y_last > 0
            and float(df["admissions"].iloc[-2]) > 0
            and y_last > float(df["admissions"].iloc[-2])
        ):
            prev_date = df["date"].iloc[-2]
            y_prev = float(df["admissions"].iloc[-2])
            days_between = (last_date - prev_date).days

            if days_between > 0:
                trend = y_last + ((y_last - y_prev) / days_between) * gap
            else:
                trend = y_last

            if not np.isfinite(trend):
                forecast = y_last
            else:
                # Find seasonal row: date == target_end_date - 364 days
                seasonal_date = target_end_date - pd.Timedelta(days=364)
                seasonal_mask = df["date"] == seasonal_date
                if seasonal_mask.any():
                    seasonal_val = float(df.loc[seasonal_mask, "admissions"].iloc[0])
                    if seasonal_val >= y_last:
                        forecast = min(trend, seasonal_val)
                    else:
                        forecast = trend if trend > y_last else y_last
                else:
                    forecast = trend if trend > y_last else y_last
        else:
            forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```