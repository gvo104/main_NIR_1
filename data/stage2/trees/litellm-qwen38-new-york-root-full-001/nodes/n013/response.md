

```python
"""
Two-week mean for short-lag branch with geometric-mean seasonal blend for long-lag.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      a. If len(df) >= 2: prediction = mean of the last two admissions values.
      b. If len(df) == 1: prediction = the single value (fallback).
  - If the gap > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. Let last_val = last observed admissions value.
      d. If seasonal_val > 0 and last_val > 0: prediction = sqrt(seasonal_val * last_val).
      e. If one is zero: prediction = max(seasonal_val, last_val).
      f. If both zero: prediction = 0.
  - Clamp to max(0, prediction).

Rationale:
  The short-lag case (gap <= 28 days) accounts for 28 of 35 validation origins and
  dominates overall MAE. Week-to-week variability in the most recent values can be
  high (e.g., 7, 0, 5, 7, 15, 55). Using the mean of the last two observations
  instead of the last value alone reduces the impact of single-week spikes or dips,
  producing a more stable estimate that is still responsive to the current level.

  The long-lag branch is unchanged from the parent: it blends the seasonal anchor
  (same calendar period last year) with the last observed value via geometric mean.

Control check (sample n013):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - len(df) = 111 >= 2
  - Last two values: 55 (2024-11-09) and 15 (2024-11-02)
  - prediction = (55 + 15) / 2 = 35.0
"""

import json
import os
import math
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
        # Short-lag branch: mean of last two observations
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            prediction = (last_val + prev_val) / 2.0
        else:
            # Fallback: only one observation available
            prediction = last_val
    else:
        # Long-lag branch: geometric-mean seasonal blend
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx])

        if seasonal_val > 0 and last_val > 0:
            prediction = math.sqrt(seasonal_val * last_val)
        elif seasonal_val > 0 or last_val > 0:
            prediction = max(seasonal_val, last_val)
        else:
            prediction = 0.0

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```