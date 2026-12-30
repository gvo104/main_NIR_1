

```python
"""
Seasonal ratio adjustment for short-lag origins in weekly Florida influenza
hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days:
  - Find row_a: the observation closest to (last_date - 364 days) within 14 days
  - Find row_b: the observation closest to (target_end_date - 364 days) within 14 days
  - If both found and row_a admissions > 0:
    prediction = last_value * (row_b_admissions / row_a_admissions)
  - Otherwise: prediction = last_value (fallback to parent's short-lag behavior)
- If gap > 60 days: use the parent's annual analogue logic unchanged:
  - Find the observation closest to (target_end_date - 364 days) within 14 days
  - If found: use its value
  - Otherwise: use median of all observations

Applicability: The seasonal ratio captures the typical week-over-week change in
flu admissions at this time of year, rather than assuming flat persistence.
For long-lag origins, the annual analogue provides a seasonally-appropriate estimate.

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
        # Short lag: seasonal ratio adjustment
        # Find row_a: closest to (last_date - 364 days)
        row_a_target = last_date - pd.Timedelta(days=364)
        # Find row_b: closest to (target_end_date - 364 days)
        row_b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, row_a_target, max_diff_days=14)
        idx_b = find_closest(df, row_b_target, max_diff_days=14)

        if idx_a is not None and idx_b is not None:
            row_a_value = float(df.iloc[idx_a]["admissions"])
            row_b_value = float(df.iloc[idx_b]["admissions"])
            if row_a_value > 0:
                ratio = row_b_value / row_a_value
                prediction = last_value * ratio
            else:
                # Zero denominator fallback
                prediction = last_value
        else:
            # Either row not found, fallback to last value
            prediction = last_value
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        idx = find_closest(df, analogue_target, max_diff_days=14)

        if idx is not None:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            # Final fallback: median of all observations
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