

```python
"""
Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), compute a damped linear trend from
  the last up to 4 recent rows (within 35 days of the last observation). The trend
  slope is the median of per-week slopes between consecutive pairs. The forecast
  is last_value + 0.5 * slope * (gap_days / 7). The 0.5 attenuation factor reduces
  overprediction during rapid onset/peak periods relative to the parent's 0.8 factor.
- For long-lag origins or when trend preconditions fail, use a seasonal anchor:
  the observation at target - 52 weeks (exact match, nearest within 7 days, or
  median of the 48-56 week window), falling back to the last observed value or 0.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Changed damping multiplier from 0.8 to 0.5 in the short-lag
trend branch to reduce overprediction during active trend periods.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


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
        # Compute seasonal anchor as fallback
        seasonal_anchor = compute_seasonal_anchor(df, target)

        # Last observation
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag damped trend branch
        if 0 < gap_days <= 21:
            # Find rows with date >= last_date - 35 days
            cutoff = last_date - timedelta(days=35)
            recent = df[df["date"] >= cutoff]

            if len(recent) >= 3:
                # Take the last up to 4 rows
                recent_tail = recent.tail(4).reset_index(drop=True)

                # Compute per-week slopes between consecutive pairs
                slopes = []
                for i in range(1, len(recent_tail)):
                    delta_days = (
                        recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]
                    ).days
                    if delta_days > 0:
                        y_curr = float(recent_tail.loc[i, "admissions"])
                        y_prev = float(recent_tail.loc[i - 1, "admissions"])
                        slope_i = (y_curr - y_prev) / (delta_days / 7.0)
                        slopes.append(slope_i)

                if slopes:
                    s = float(np.median(slopes))
                    if s > 0 and np.isfinite(s):
                        p = last_y + 0.5 * s * (gap_days / 7.0)
                        if np.isfinite(p) and p >= 0:
                            prediction = p

        # Fallback to seasonal anchor
        if prediction is None:
            prediction = seasonal_anchor

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```