

```python
"""
Single-year (k=1) seasonal ratio for short-lag and single-year (k=1) annual
analogue for long-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - row_a = closest observation to (last_date - 364 days) within 14 days.
  - row_b = closest observation to (target_end_date - 364 days) within 14 days.
  - If both found and row_a admissions > 0:
      prediction = last_value * (row_b_admissions / row_a_admissions)
  - Else: prediction = last_value (fallback).
- If gap > 60 days (long-lag):
  - Find the closest observation to (target_end_date - 364 days) within 14 days.
  - If found: prediction = that observation's admissions value.
  - Fallback: median of all observations if not found.
- Clamp to max(0, prediction).

Rationale: The most recent year's value at the target time (k=1) is the
strongest single predictor. Averaging with k=2 and k=3 analogues from older,
potentially different flu seasons introduces noise and dilutes the signal.
Expected benefit: reduced MAE on the 7 long-lag origins by removing variance
from older-year analogues.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short-lag: single-year (k=1) seasonal ratio
        row_a_target = last_date - pd.Timedelta(days=364)
        row_b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, row_a_target, max_diff_days=14)
        idx_b = find_closest(df, row_b_target, max_diff_days=14)

        if idx_a is not None and idx_b is not None:
            row_a_value = float(df.iloc[idx_a]["admissions"])
            row_b_value = float(df.iloc[idx_b]["admissions"])
            if row_a_value > 0:
                prediction = last_value * (row_b_value / row_a_value)
            else:
                prediction = last_value
        else:
            # Fallback: no valid ratio found
            prediction = last_value
    else:
        # Long-lag: single-year (k=1) annual analogue only
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx = find_closest(df, analogue_target, max_diff_days=14)

        if idx is not None:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            # Fallback: median of all observations
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```