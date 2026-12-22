

```python
"""
Same-week-last-year anchor for long-lag, two-week mean for short-lag.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      a. If len(df) >= 2: prediction = mean of the last two admissions values.
      b. If len(df) == 1: prediction = the single value (fallback).
  - If the gap > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. prediction = seasonal_val.
      d. Fallback: if history is empty, prediction = 0.0; if no seasonal row can be found
         but a last row exists, use the last admissions.
  - Clamp to nonnegative and write prediction.json.

Rationale:
  The parent's geometric blend (sqrt(seasonal_val * last_val)) for long-lag cases
  can pull the forecast toward a stale current value that represents a different
  seasonal phase. Using the same-week-last-year value directly as the sole level
  signal should reduce long-lag error, particularly when the stale current value
  is far from the target season.

Control check (sample n029):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - target_last_year = 2024-11-16 - 364 days = 2023-11-18
  - Row at 2023-11-18 has admissions = 123
  - prediction = 123.0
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

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: mean of last two observations
            if len(df) >= 2:
                prev_val = float(df["admissions"].iloc[-2])
                prediction = (last_val + prev_val) / 2.0
            else:
                # Fallback: only one observation available
                prediction = last_val
        else:
            # Long-lag branch: same-week-last-year anchor
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```