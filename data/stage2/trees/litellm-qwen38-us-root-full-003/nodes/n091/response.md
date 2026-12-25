

```python
"""
Multi-year seasonal average for long-lag, linear trend for short-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Compute gap_days = (target_end_date - last_date).days.
  5. If gap_days <= 28 (short-lag): linear trend extrapolation on last min(6, len) observations.
     Fallback to y_last if N < 3 or non-finite/negative result.
  6. If gap_days > 28 (long-lag): multi-year seasonal average.
     For k = 1, 2, 3, 4: anchor = target_end_date - 364*k days.
     Find all rows within ±7 days of anchor. Collect their admissions values.
     Forecast = mean of all collected values.
     Fallback: y_last if no rows found for any k.
  7. Clip to max(0, forecast). Replace non-finite with 0.0.
  8. Write prediction.json.

Applicability:
  The long-lag case (gap > 28 days) occurs when the last observation is far from
  the target date, typically during the off-season. In these cases, the same
  calendar week in previous years provides the best seasonal signal. Averaging
  across multiple years (up to 4) reduces sensitivity to a single atypical season,
  providing a more robust estimate than the parent's single-year lookup.

  The short-lag case (gap <= 28 days) uses linear trend extrapolation on the
  most recent observations, which captures the direction and magnitude of
  seasonal change.

Control check:
  issue_date=2024-11-06, target_end_date=2024-11-16, last obs=2024-04-27 (2337).
  gap_days=203 > 28, enters long-lag branch.
  k=1: anchor=2023-11-18, finds 3422.
  k=2: anchor=2022-11-19, should find a value from history (history starts 2022-10-01).
  k=3: anchor=2021-11-20, before history, no rows.
  k=4: anchor=2020-11-21, before history, no rows.
  Forecast = mean of found values (at least 3422 and the 2022 value),
  differing from the parent's single-year value of 3422.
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
            # Long-lag: multi-year seasonal average
            collected = []
            for k in range(1, 5):
                anchor = target_end_date - pd.Timedelta(days=364 * k)
                day_diffs = (df["date"] - anchor).dt.days
                within_7 = day_diffs.abs() <= 7
                if within_7.any():
                    vals = df.loc[within_7, "admissions"].values
                    collected.extend(vals.tolist())

            if collected:
                forecast = float(np.mean(collected))
            else:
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