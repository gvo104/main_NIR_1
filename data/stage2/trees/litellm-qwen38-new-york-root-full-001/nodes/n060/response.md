

```python
"""
Persistence for short-lag, same-week-last-year for long-lag.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      prediction = last observed admissions value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. prediction = seasonal_val.
      d. Fallback: if history is empty, prediction = 0.0; if no seasonal row can be found
         but a last row exists, use the last admissions.
  - Clamp to nonnegative and write prediction.json.

Rationale:
  The parent (n029) used mean of last two for short-lag and achieved MAE 429.43.
  The n001 ancestor used persistence (last value) for short-lag with the same long-lag
  mechanism and achieved MAE 349.74. The ~80 MAE regression is attributable to the
  short-lag change from last-value to two-week mean across the 28 short-lag origins.
  Reverting to persistence should recover this improvement.

Control check (sample n060):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - prediction = 55.0 (last observed admissions value)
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
            # Short-lag branch: persistence (last observed value)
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