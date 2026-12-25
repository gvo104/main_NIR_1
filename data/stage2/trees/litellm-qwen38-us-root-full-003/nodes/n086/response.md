

```python
"""
Long-lag latest prior-year same-week analog for weekly US influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let y_last = admissions of the last row, gap = (target_end_date - last_date).days.
  5. If gap >= 56: for k=1,2,3,4,5 compute anchor = target_end_date - 364*k days;
     find the first kept row with date == anchor. If found, forecast = that row's
     admissions and stop. If no anchor is found across all k, fallback forecast = y_last.
  6. If gap < 56, forecast = y_last (pure persistence).
  7. Clip to max(0, forecast), replace nonfinite with 0.0.
  8. Write prediction.json.

Applicability:
  When the latest observation lags target_end_date by more than 56 days, pure
  persistence uses a stale spring level. A latest prior-year same-Saturday-week
  analog supplies the relevant fall/winter seasonal magnitude and should reduce
  MAE on the 7 long-lag origins while leaving the 28 short-lag origins as
  persistence.

Deviation from parent:
  The parent used pure persistence for all origins. This version adds a targeted
  seasonal branch for long-lag origins (gap >= 56 days) that looks up the
  same-week-last-year value (364-day lag = 52 weeks), which is more representative
  of the target period's seasonal level than a stale spring observation.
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
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        y_last = float(df["admissions"].iloc[-1])
        last_date = df["date"].iloc[-1]
        gap = (target_end_date - last_date).days

        if gap >= 56:
            forecast = None
            for k in range(1, 6):
                anchor = target_end_date - pd.Timedelta(days=364 * k)
                mask = df["date"] == anchor
                if mask.any():
                    forecast = float(df.loc[mask, "admissions"].iloc[0])
                    break
            if forecast is None:
                forecast = y_last
        else:
            forecast = y_last

    # Ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```