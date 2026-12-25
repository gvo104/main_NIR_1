

```python
"""
Momentum-adjusted persistence for short-lag origins with seasonal analog for long-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date = max date, y_last = its admissions.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days > 21: use seasonal analog (anchor = target_end_date - 364 days,
     find closest row within +/-7 days, fallback to y_last).
  7. If gap_days <= 21 (short-lag):
     a. ref_date = last_date - 21 days. Find closest row within +/-7 days.
     b. If no such row, forecast = y_last.
     c. Compute ratio = y_last / y_ref (guard: if y_ref == 0, use 1.0).
     d. If ratio > 1.5 or ratio < 0.67:
        avg_weekly_change = (y_last - y_ref) / 3.0
        forecast = y_last + 0.5 * avg_weekly_change
     e. Otherwise: forecast = y_last (pure persistence).
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  When the epidemic is in a clear growth or decline phase (last value differs
  by >50% from value 3 weeks prior), the next week continues in that direction.
  Adding a damped momentum term (half the average weekly change) to pure
  persistence captures the trend in the short-lag origins.

Deviation from parent:
  The parent used pure persistence for all short-lag origins. This implementation
  adds a damped momentum adjustment when the recent trend is strong (ratio > 1.5
  or ratio < 0.67), which should reduce MAE on origins where the epidemic is
  clearly growing or declining.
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
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days > 21:
            # Seasonal analog: target_end_date minus 364 days (exactly 52 weeks)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=7)

            if mask.any():
                closest_idx = date_diffs[mask].idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback to persistence if no seasonal analog available
                forecast = y_last
        else:
            # Short-lag: momentum-adjusted persistence
            ref_date = last_date - pd.Timedelta(days=21)
            date_diffs = (df["date"] - ref_date).abs()
            mask = date_diffs <= pd.Timedelta(days=7)

            if not mask.any():
                # No reference row available, fall back to persistence
                forecast = y_last
            else:
                closest_idx = date_diffs[mask].idxmin()
                y_ref = float(df.loc[closest_idx, "admissions"])

                # Guard against zero denominator
                if y_ref == 0.0:
                    y_ref_for_ratio = 1.0
                else:
                    y_ref_for_ratio = y_ref

                ratio = y_last / y_ref_for_ratio

                if ratio > 1.5 or ratio < 0.67:
                    avg_weekly_change = (y_last - y_ref) / 3.0
                    forecast = y_last + 0.5 * avg_weekly_change
                else:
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