

```python
"""
Short-lag: blend seasonal ratio with absolute annual analogue for weekly
Florida influenza hospital admissions forecasting.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - row_a = closest observation to (last_date - 364 days) within 14 days.
  - row_b = closest observation to (target_end_date - 364 days) within 14 days.
  - If both found and row_a admissions > 0:
      ratio_pred = last_value * (row_b_admissions / row_a_admissions)
      abs_pred = row_b_admissions
      prediction = 0.7 * ratio_pred + 0.3 * abs_pred
  - Else: prediction = last_value (fallback).
- If gap > 60 days (long-lag):
  - For k=1,2,3: find closest observation to (target_end_date - 364*k) within
    14 days.
  - Prediction = mean of all found analogue values.
  - Fallback: median of all observations if none found.
- Clamp to max(0, prediction).

Rationale: The pure seasonal ratio can overshoot when the current season's
trajectory is atypical relative to last year. Blending 70% ratio with 30%
absolute annual analogue hedges against ratio noise while preserving the
level-adjustment signal. This reduces sensitivity to a single noisy week
while still tracking the current season's elevated level.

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
        # Short-lag: blend seasonal ratio with absolute annual analogue
        row_a_target = last_date - pd.Timedelta(days=364)
        row_b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, row_a_target, max_diff_days=14)
        idx_b = find_closest(df, row_b_target, max_diff_days=14)

        if idx_a is not None and idx_b is not None:
            row_a_value = float(df.iloc[idx_a]["admissions"])
            row_b_value = float(df.iloc[idx_b]["admissions"])
            if row_a_value > 0:
                ratio_pred = last_value * (row_b_value / row_a_value)
                abs_pred = row_b_value
                prediction = 0.7 * ratio_pred + 0.3 * abs_pred
            else:
                prediction = last_value
        else:
            # Fallback: no valid ratio found
            prediction = last_value
    else:
        # Long-lag: multi-year averaged annual analogue (unchanged from parent)
        values = []
        for k in range(1, 4):
            analogue_target = target_end_date - pd.Timedelta(days=364 * k)
            idx = find_closest(df, analogue_target, max_diff_days=14)
            if idx is not None:
                values.append(float(df.iloc[idx]["admissions"]))

        if values:
            prediction = float(np.mean(values))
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