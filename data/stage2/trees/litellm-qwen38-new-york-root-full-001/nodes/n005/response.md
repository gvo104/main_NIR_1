

```python
"""
Geometric-mean seasonal blend for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. Let last_val = last observed admissions value.
      d. If seasonal_val > 0 and last_val > 0: prediction = sqrt(seasonal_val * last_val).
      e. If one is zero: prediction = max(seasonal_val, last_val).
      f. If both zero: prediction = 0.
  - Clamp to max(0, prediction).

Rationale:
  In the long-lag case, the last observation is from a different seasonal phase
  (e.g., end of spring peak) while the target is in a different season (e.g.,
  fall). The seasonal anchor (same calendar period last year) captures the
  expected seasonal level, but the last observed value reflects current-year
  activity intensity. The geometric mean blends both: it preserves the seasonal
  anchor while incorporating current-year strength as a floor, preventing
  underprediction when the current season is stronger than last year's at the
  same calendar period.

Control check (sample n005):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - target_last_year = 2023-11-18, seasonal_val = 123
  - last_val = 163
  - prediction = sqrt(123 * 163) = sqrt(20049) ≈ 141.6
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
        # Persistence: last observed value is the best single estimate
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