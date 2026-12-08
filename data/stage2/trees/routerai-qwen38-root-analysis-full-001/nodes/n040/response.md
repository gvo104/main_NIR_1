```python
"""
Seasonal ratio trajectory for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the final row.
  4. Compute t52_target = target_end_date - 364 days; find nearest observation within 14 days → y52_target.
  5. Compute t52_last = last_date - 364 days; find nearest observation within 14 days → y52_last.
  6. Fallback: if y52_last < 100 or either seasonal point is unavailable, fall back to
     parent's blend: weight = 14/(14+lag), pred = (1-w)*last_val + w*y52_target.
  7. Otherwise compute ratio = y52_target / y52_last; pred = last_val * ratio.
  8. Clamp pred to [0, 50000].
  9. Write prediction to ./working/prediction.json.

Rationale: Multiplying the last observation by the ratio of seasonal values at
target-time vs last-observation-time captures the direction and acceleration of
the flu season. For short-lag origins where flu is rising (ratio > 1), this yields
a higher and more accurate prediction than the parent's linear blend. The ratio
mechanism naturally amplifies when the season is accelerating and dampens when
declining, which is more informative than a fixed-weight linear blend for the
28 short-lag validation origins.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(dates, values, target_date, max_days=14):
    """Find the value of the observation nearest to target_date within max_days."""
    n = len(dates)
    if n == 0:
        return None
    idx = dates.get_indexer([target_date], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_date).days)
        if diff_days <= max_days:
            return float(values[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = float(values[-1])

    # Step 4: Find seasonal value at target time (52 weeks before target_end_date)
    t52_target = target_end_date - pd.Timedelta(days=364)
    y52_target = find_nearest_value(dates, values, t52_target, max_days=14)

    # Step 5: Find seasonal value at last observation time (52 weeks before last_date)
    t52_last = last_date - pd.Timedelta(days=364)
    y52_last = find_nearest_value(dates, values, t52_last, max_days=14)

    # Compute lag_days for fallback
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Step 6: Check if we can use the ratio mechanism
    use_ratio = (
        y52_target is not None
        and y52_last is not None
        and y52_last >= 100.0
    )

    if use_ratio:
        # Step 7: Seasonal ratio trajectory
        ratio = y52_target / y52_last
        pred = last_val * ratio
    else:
        # Fallback: parent's lag-decayed blend
        if y52_target is None:
            y52_target = last_val
        weight = 14.0 / (14.0 + lag_days)
        pred = (1.0 - weight) * last_val + weight * y52_target

    # Step 8: Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0
    if pred > 50000.0:
        pred = 50000.0

    # Step 9: Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```