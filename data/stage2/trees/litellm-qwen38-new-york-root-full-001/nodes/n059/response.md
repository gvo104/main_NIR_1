

```python
"""
Long-lag seasonal target with missing-value guard.

Mechanism:
  - Read task.json for target_end_date and issue_date; read history.csv.
  - Filter history to date <= issue_date, sort by date.
  - If empty or last admissions nonfinite, write 0.
  - Let last_date, last_val = final row.
  - gap = (target_end_date - last_date).days
  - If gap <= 28: prediction = last_val (short-lag persistence).
  - If gap > 28 (long-lag branch):
      t_ly = target_end_date - 364 days
      Find the closest history row to t_ly (tie broken by earlier date via sorted idxmin).
      If no row exists or the closest row is more than 28 days from t_ly:
          prediction = last_val
      Else:
          seasonal_val = that row's admissions
          If seasonal_val is finite and > 0: prediction = seasonal_val
          Else: prediction = last_val
  - Clamp to max(0.0, prediction) and write prediction.json.

Deviation from parent (n028):
  The parent used the geometric mean sqrt(seasonal_val * last_val) in the long-lag
  branch. This direction replaces it with the seasonal value directly, based on the
  hypothesis that when the last observation is 5-6 months stale, the last-year
  same-calendar-week value is a more accurate level estimate than blending with
  the stale value. Ancestor n001 (persistence + seasonal-naive fallback) scored
  349.74 vs parent's 356.90, supporting direct seasonal use over geometric blend.

Control check (sample n059):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, last_val = 163
  - gap = 203 days > 28 → long branch
  - t_ly = 2024-11-16 - 364d = 2023-11-18
  - Closest history row to 2023-11-18 is 2023-11-18 (0 days away), value = 123
  - 123 is finite and > 0 → prediction = 123.0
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
    issue_date = pd.Timestamp(task["issue_date"])

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        if not math.isfinite(last_val):
            prediction = 0.0
        else:
            gap_days = (target_end_date - last_date).days

            if gap_days <= 28:
                # Short-lag branch: persistence on last observation
                prediction = last_val
            else:
                # Long-lag branch: use last-year same-calendar-week value directly
                t_ly = target_end_date - pd.Timedelta(days=364)
                diffs = (df["date"] - t_ly).abs()
                idx = diffs.idxmin()

                # Guard: if closest row is more than 28 days from t_ly, fall back
                closest_diff = diffs.iloc[idx]
                if closest_diff > pd.Timedelta(days=28):
                    prediction = last_val
                else:
                    seasonal_val = float(df["admissions"].iloc[idx])
                    if math.isfinite(seasonal_val) and seasonal_val > 0:
                        prediction = seasonal_val
                    else:
                        prediction = last_val

    # Clamp to finite nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```