

```python
"""
Linear trend extrapolation for short-lag, previous-year same-week for long-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Compute gap_days = (target_end_date - last_date).days.
  5. If gap_days > 28: use the parent's long-lag logic (prev-year same-week, fallback to y_last).
  6. If gap_days <= 28 (short-lag): take the last N = min(6, len(df)) observations.
     Let x = day offset from first of these N points (0, 7, 14, ...).
     Let y = admissions. Fit a degree-1 polynomial (np.polyfit).
     Extrapolate to x_target = (target_end_date - first_of_N).days.
     forecast = predicted value at x_target.
  7. Fallback: if N < 3, or polyfit produces non-finite result, or predicted value < 0,
     use y_last (persistence).
  8. Clip to max(0, forecast). Replace non-finite with 0.0.
  9. Write prediction.json.

Applicability:
  When the flu season is in a clear rising or falling phase, the target value
  14 days ahead differs from the last observation by the trend increment.
  A linear fit to the last 4-6 observations captures this direction and magnitude,
  reducing MAE on the 28 short-lag origins where the parent uses pure persistence.

Control check:
  issue_date=2024-11-13, target_end_date=2024-11-23, last obs=2024-11-09 (2516).
  gap_days=14 <= 28, N=6, x=[0,7,14,21,28,35], y=[287,261,548,1070,1440,2516].
  x_target=49. Linear extrapolation gives ~2975 > 2516 (persistence), as expected.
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

        if gap_days <= 28:
            # Short-lag: linear trend extrapolation
            N = min(6, len(df))
            if N < 3:
                forecast = y_last
            else:
                recent = df.iloc[-N:]
                first_of_N = recent["date"].iloc[0]
                x = (recent["date"] - first_of_N).dt.days.astype(float).values
                y = recent["admissions"].astype(float).values
                x_target = (target_end_date - first_of_N).days

                try:
                    coeffs = np.polyfit(x, y, 1)
                    predicted = np.polyval(coeffs, x_target)
                    if not np.isfinite(predicted) or predicted < 0:
                        forecast = y_last
                    else:
                        forecast = float(predicted)
                except Exception:
                    forecast = y_last
        else:
            # Long-gap branch: use previous year same-week
            candidate = target_end_date - pd.Timedelta(days=364)

            # Check if candidate is exactly in the history
            mask_exact = df["date"] == candidate
            if mask_exact.any():
                forecast = float(df.loc[mask_exact, "admissions"].iloc[0])
            else:
                # Search for nearest row within 7 days of candidate
                day_diffs = (df["date"] - candidate).dt.days
                within_7 = day_diffs.abs() <= 7
                if within_7.any():
                    candidates = df[within_7].copy()
                    candidates["abs_diff"] = (
                        candidates["date"] - candidate
                    ).dt.days.abs()
                    # Sort by abs_diff ascending, then by date ascending (earlier preferred)
                    candidates = candidates.sort_values(
                        ["abs_diff", "date"], ascending=[True, True]
                    )
                    forecast = float(candidates["admissions"].iloc[0])
                else:
                    # Fallback to y_last
                    forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```