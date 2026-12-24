

```python
"""
Seasonal naive long-lag for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (gap_days <= 21): prediction = last observed value (naive).
- For long-lag origins (gap_days > 21): compute anchor_date = target_end_date - 52 weeks.
  Look up the value at anchor_date using exact match, nearest within 7 days, or median
  of +/-4 week window. If found and > 0, prediction = anchor. Otherwise fall back to last_y.
- Clamp to >= 0.

This implements direction n029-d000: removes the ratio-adjustment from the parent (n029)
which was inflating predictions on long-lag origins. The seasonal naive (prior-year
same-week) is a more direct predictor of the target than a ratio-scaled anchor.

Applicability: All 35 rolling forecast origins. Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def lookup_value(df, target_date):
    """Look up a value near target_date: exact, nearest within 7 days, median of +/-4 weeks."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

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
            # Long-lag: seasonal naive (prior-year same-week)
            anchor_date = target - timedelta(weeks=52)
            anchor = lookup_value(df, anchor_date)

            if anchor is None or anchor <= 0:
                prediction = last_y
            else:
                prediction = anchor

        prediction = max(0.0, prediction)

    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```