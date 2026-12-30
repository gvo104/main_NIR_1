

```python
"""
Single-year (k=1) seasonal ratio for short-lag, single-year annual analogue for long-lag.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - Compute a = last_date - 364 days and b = target_end_date - 364 days.
  - Find the closest observation to date a within 14 days (row_a).
  - Find the closest observation to date b within 14 days (row_b).
  - If both found and row_a admissions > 0: prediction = last_value * row_b_value / row_a_value.
  - Fallback: if row_b found, use row_b_value; else use last_value.

- If gap > 60 days (long-lag):
  - Compute analogue_target = target_end_date - 364 days.
  - Find the closest observation to analogue_target within 14 days.
  - If found: prediction = that observation's admissions value.
  - Else: prediction = median of all observations.
  - Clamp to max(0, prediction).

Rationale: Using only the immediately prior year's target/current admissions ratio
for short-lag origins better captures the imminent seasonal step-up than averaging
older years. The most recent season's trajectory is the most relevant predictor.
This is supported by n007 (single-year ratio, MAE 370.82) outperforming n017
(multi-year averaged ratio, MAE 391.08) and the parent (MAE 402.01).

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
        a_target = last_date - pd.Timedelta(days=364)
        b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, a_target, max_diff_days=14)
        idx_b = find_closest(df, b_target, max_diff_days=14)

        if idx_a is not None and idx_b is not None:
            a_value = float(df.iloc[idx_a]["admissions"])
            b_value = float(df.iloc[idx_b]["admissions"])
            if a_value > 0:
                prediction = last_value * b_value / a_value
            else:
                # a_value is 0, fallback to b_value
                prediction = b_value
        elif idx_b is not None:
            # a not found, fallback to b_value
            prediction = float(df.iloc[idx_b]["admissions"])
        else:
            # Neither found, fallback to last_value
            prediction = last_value
    else:
        # Long-lag: single-year (k=1) annual analogue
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