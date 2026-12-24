

```python
"""
Direct level blend long-lag for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (gap_days <= 21): use naive prediction (last observed value).
- For long-lag origins (gap_days > 21): compute a prior-year anchor at
  target_end_date - 52 weeks using a robust lookup (exact match, nearest within
  7 days, or median of +/-4 week window). The final prediction is a 50/50
  average of the last observed value (last_y) and the prior-year anchor.
- If anchor is None or <= 0, fall back to last_y.
- Clamp prediction to >= 0.

This replaces the parent's ratio-based mechanism (last_y / base at last_date - 52
weeks, clipped to [0.5, 2.0]) with a direct additive blend. The ratio mechanism
introduces multiplicative distortion and clipping bias in sparse spring data.
The direct blend captures both the current season's intensity (last_y) and the
seasonal timing (anchor) without the indirect and noisy ratio step.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def lookup_value(df, target_date):
    """Look up a value near target_date: exact, nearest within 7 days, median of +/-4 weeks."""
    # Exact match
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target_date - 4 weeks and target_date + 4 weeks
    lower = target_date - timedelta(weeks=4)
    upper = target_date + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 21:
            # Short-lag: naive
            prediction = last_y
        else:
            # Long-lag: direct level blend
            anchor_date = target - timedelta(weeks=52)
            anchor = lookup_value(df, anchor_date)

            if anchor is None or anchor <= 0:
                prediction = last_y
            else:
                prediction = 0.5 * last_y + 0.5 * anchor

        prediction = max(0.0, prediction)

    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```