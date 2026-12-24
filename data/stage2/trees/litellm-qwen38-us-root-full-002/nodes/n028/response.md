

```python
"""
Bounded short-lag prior-year ratio blended with naive for weekly US influenza hospital admissions.

Mechanism:
- For short-lag origins (0 < gap_days <= 21): Compute a seasonal anchor at target-52 weeks
  and a base at last_date-52 weeks using the prev() helper (exact, nearest within 7 days,
  median within ±4 weeks, or None). The ratio r = last_y / base is clipped to [0.5, 2.0].
  The seasonal prediction is anchor * r. The final prediction is a 50/50 blend of the
  last observed value (naive) and the seasonal prediction. This carries seasonal level
  information while limiting overshoot when the season is flat.
- For long-lag origins (gap > 21): Use the parent seasonal anchor (exact target-52 weeks,
  nearest 7 days, median 48-56 weeks, last_y, 0).
- If gap <= 0: prediction = last_y.
- If any component is missing or non-finite: fall back to last_y.

The prev(d) helper finds the observation at date d: exact match, nearest within 7 days,
median of dates within d±4 weeks, or None.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def prev_value(df, d):
    """Find the admissions value at date d using hierarchical fallback."""
    # Exact match
    exact = df[df["date"] == d]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - d).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of dates within d-4 weeks to d+4 weeks
    lower = d - timedelta(weeks=4)
    upper = d + timedelta(weeks=4)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor for long-lag: value near target - 52 weeks."""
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
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        if gap_days <= 0:
            prediction = last_y
        elif gap_days <= 21:
            # Short-lag branch: prior-year ratio blended with naive
            anchor_date = target - timedelta(weeks=52)
            base_date = last_date - timedelta(weeks=52)

            anchor = prev_value(df, anchor_date)
            base = prev_value(df, base_date)

            if anchor is None or anchor <= 0 or base is None or base <= 0:
                prediction = last_y
            else:
                r = last_y / base
                if not np.isfinite(r) or r <= 0:
                    prediction = last_y
                else:
                    r = float(np.clip(r, 0.5, 2.0))
                    seasonal = anchor * r
                    prediction = 0.5 * last_y + 0.5 * seasonal
        else:
            # Long-lag branch: parent seasonal anchor
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, float(prediction))
        if not np.isfinite(prediction):
            prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```