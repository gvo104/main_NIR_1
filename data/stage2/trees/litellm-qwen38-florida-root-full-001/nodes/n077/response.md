

```python
"""
Multi-year long-lag annual analogue, multi-year averaged seasonal ratio for short-lag.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - For k=1,2,3: find row_a_k (closest observation to last_date - 364*k within
    14 days) and row_b_k (closest observation to target_end_date - 364*k within
    14 days).
  - If both found and row_a_k admissions > 0, record ratio_k = row_b_k / row_a_k.
  - Prediction = last_value * mean(ratios) if any ratios exist.
  - Fallback: last_value if no ratios found.

- If gap > 60 days (long-lag):
  - For k=1,2,3: compute t = target_end_date - 364*k, find closest observation
    to t within 14 days. If found, append its admissions to an analogue list.
  - If the list is nonempty, prediction = mean(analogues).
  - If no analogue is found, prediction = median(all admissions) if history is
    nonempty, else 0.
  - Clamp to max(0, prediction).

Rationale: Averaging the closest prior-year observations for the target week over
all available years should reduce single-season noise in the long-lag origins,
especially when the most recent year is an outlier. n017 which averaged available
annual analogues for long-lag scored 391.08 MAE vs parent's 402.01.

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
        # Short-lag: multi-year averaged seasonal ratio (unchanged from parent)
        ratios = []
        for k in range(1, 4):
            row_a_target = last_date - pd.Timedelta(days=364 * k)
            row_b_target = target_end_date - pd.Timedelta(days=364 * k)

            idx_a = find_closest(df, row_a_target, max_diff_days=14)
            idx_b = find_closest(df, row_b_target, max_diff_days=14)

            if idx_a is not None and idx_b is not None:
                row_a_value = float(df.iloc[idx_a]["admissions"])
                row_b_value = float(df.iloc[idx_b]["admissions"])
                if row_a_value > 0:
                    ratios.append(row_b_value / row_a_value)

        if ratios:
            prediction = last_value * float(np.mean(ratios))
        else:
            # Fallback: no valid ratios found
            prediction = last_value
    else:
        # Long-lag: multi-year annual analogue (k=1,2,3)
        analogues = []
        for k in range(1, 4):
            analogue_target = target_end_date - pd.Timedelta(days=364 * k)
            idx = find_closest(df, analogue_target, max_diff_days=14)
            if idx is not None:
                analogues.append(float(df.iloc[idx]["admissions"]))

        if analogues:
            prediction = float(np.mean(analogues))
        else:
            # Fallback: median of all observations
            if len(df) > 0:
                prediction = float(np.median(df["admissions"].values))
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```