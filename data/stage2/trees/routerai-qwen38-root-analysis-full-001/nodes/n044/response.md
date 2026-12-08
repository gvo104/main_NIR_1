```python
"""
Damped momentum for short-lag origins with seasonal fallback for long-lag origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120: use damped one-step trend pred = last + 0.5*(last - prev)
     (or just last if n == 1).
  6. If lag_days > 120: use seasonal-naive (nearest observation to target_end_date - 364d
     within 14-day window; fallback to last_val).
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  For short lags (<= 120 days), the last observation is fresh. A damped one-step
  trend captures the direction of seasonal change (rising in autumn, falling in spring)
  that pure persistence ignores. The 0.5 damping factor prevents over-extrapolation.
  For long lags (> 120 days), the last observation is from a different season, so a
  calendar-seasonal anchor (prior year same date) is more appropriate.

Deviation from parent: The parent uses pure persistence for short lags. This adds
a damped momentum term that should reduce MAE during periods of strong seasonal
change (rapid autumn build-up or spring decline).
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap=14):
    """Return the value of the observation closest to target_date within max_gap days, else None."""
    if len(dates) == 0:
        return None
    diffs = [abs((d - target_date).days) for d in dates]
    min_diff = min(diffs)
    if min_diff > max_gap:
        return None
    idx = diffs.index(min_diff)
    return float(values[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: date <= min(issue_date, target_end_date) and finite admissions
    cutoff = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )
    df = df[df["date"] <= cutoff]
    df = df[np.isfinite(df["admissions"])]
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    last_date = dates[-1]
    last_val = float(values[-1])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 120:
        if n >= 2:
            prev_val = float(values[-2])
            pred = last_val + 0.5 * (last_val - prev_val)
        else:
            pred = last_val
    else:
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if tp is not None:
            pred = tp
        else:
            pred = last_val

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, last_val) if np.isfinite(last_val) else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


if __name__ == "__main__":
    main()
```