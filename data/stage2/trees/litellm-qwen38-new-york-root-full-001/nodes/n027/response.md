

```python
"""
Damped trend for short-lag, seasonal 3-week window average for long-lag
forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days
    (short-lag branch):
      a. If at least 2 observations exist:
         prediction = last_val + 0.5 * (last_val - prev_val)
         where prev_val is the second-to-last admissions value.
      b. If only 1 observation exists:
         prediction = last_val (persistence fallback).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the observation in history whose date is closest to anchor - 7 days.
      c. Find the observation in history whose date is closest to anchor.
      d. Find the observation in history whose date is closest to anchor + 7 days.
      e. prediction = mean of the 3 collected values.
      f. Fallback if no observations found: prediction = last_val.
  - Clamp prediction to max(0, prediction).

Rationale:
  In short-lag origins (14-day gap), the flu season is often in a dynamic phase
  (rising onset or falling recovery). Pure persistence ignores recent momentum.
  A damped trend prediction = last_val + 0.5*(last_val - prev_val) captures half
  the recent weekly change, reducing error when the season is trending consistently,
  while the 0.5 damping limits over-extrapolation at peaks or troughs.

  In long-lag origins, the seasonal 3-week window average around the same time
  last year provides the dominant signal.

Control check (sample n012):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - last_val = 55, prev_val = 15
  - prediction = 55 + 0.5 * (55 - 15) = 55 + 20 = 75.0
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: damped trend
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            prediction = last_val + 0.5 * (last_val - prev_val)
        else:
            prediction = last_val
    else:
        # Long-lag branch: 3-week window average around seasonal anchor
        anchor = target_end_date - pd.Timedelta(days=364)

        target_dates = [
            anchor - pd.Timedelta(days=7),
            anchor,
            anchor + pd.Timedelta(days=7),
        ]

        values = []
        for td in target_dates:
            diffs = (df["date"] - td).abs()
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

        if len(values) > 0:
            prediction = sum(values) / len(values)
        else:
            prediction = last_val

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```