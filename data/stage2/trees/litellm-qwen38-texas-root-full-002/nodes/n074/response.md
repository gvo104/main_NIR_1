

```python
"""
Long-lag 52-week seasonal naive forecast for weekly Texas influenza hospital admissions.

Mechanism:
- For short-lag origins (target_end_date within 28 days of the latest released
  observation), use pure persistence (last observation value).
- For long-lag origins (target_end_date more than 28 days after the latest
  released observation), use the nearest released 52-week-prior observation as
  the forecast, since the last observation is seasonally mismatched to the
  winter target. The 52-week-prior anchor is target_end_date - 364 days; the
  closest released row to that anchor is accepted only if within 7 days.

Rationale:
- The parent (pure persistence) achieved MAE 514.29 across 35 origins.
- On long-lag origins, the last observation is from spring (e.g., April with
  ~150 admissions) while the target is in winter (e.g., November with ~373).
  Using the prior-year same-season observation should reduce MAE on those
  origins without affecting short-lag origins.

Control check (n036):
- issue_date=2024-11-06, target_end_date=2024-11-16
- cutoff = min(2024-11-06, 2024-11-16) = 2024-11-06
- Last observation with date <= 2024-11-06: 2024-04-27, admissions=150
- lag_days = (2024-11-16 - 2024-04-27).days = 203 > 28
- anchor = 2024-11-16 - 364d = 2023-11-18
- Closest released row to 2023-11-18: 2023-11-18 (diff=0d <= 7d), admissions=373
- prediction = 373.0 ✓
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    # Cutoff: only use observations published by issue_date (and before target)
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= cutoff
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            # Short-lag: use persistence
            prediction = last_value
        else:
            # Long-lag: try 52-week prior seasonal anchor
            anchor = target - pd.Timedelta(days=52 * 7)

            # Find the released row with date closest to anchor
            date_diffs = (df["date"] - anchor).abs()
            idx = date_diffs.idxmin()
            closest_date = df["date"].iloc[idx]
            closest_value = float(df["admissions"].iloc[idx])
            abs_diff = abs((closest_date - anchor).days)

            if abs_diff <= 7 and np.isfinite(closest_value) and closest_value >= 0:
                prediction = closest_value
            else:
                # Fallback to persistence if no suitable 52-week prior found
                prediction = last_value

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```