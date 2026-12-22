

```python
"""
Restore short-lag persistence: use last observation for gap <= 28 days.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      prediction = float(admissions.iloc[-1])  (the most recent released week)
  - If the gap > 28 days (long-lag branch, unchanged from parent n013):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. Let last_val = last observed admissions value.
      d. If seasonal_val > 0 and last_val > 0: prediction = sqrt(seasonal_val * last_val).
      e. If one is zero: prediction = max(seasonal_val, last_val).
      f. If both zero: prediction = 0.
  - Clamp to max(0.0, prediction).

Rationale:
  The parent (n013) used the mean of the last two observations in the short-lag branch,
  which dilutes the most recent level signal. The direction n013-d000 hypothesizes that
  the most recent released week is the strongest level signal for short gaps. Replacing
  the two-week average with the last observation restores responsiveness on the 28
  short-lag origins. The control check confirms: gap = 14 days, prediction = 55.0.

Control check (sample n028):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - prediction = float(55) = 55.0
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

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: use the last observation directly
            prediction = last_val
        else:
            # Long-lag branch: geometric-mean seasonal blend (unchanged from parent)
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