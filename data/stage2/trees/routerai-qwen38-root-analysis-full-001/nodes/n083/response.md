```python
"""
Trend-projected seasonal blend for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the final row.
  4. Take the last min(8, n) observations. Fit OLS linear regression: y = a + b*x
     where x is weeks from first of these points (x=0,1,2,...).
  5. Compute x_target = (target_end_date - first_of_window_date).days / 7.0.
     trend_pred = a + b * x_target. Clamp trend_pred to [0, 50000].
  6. Compute t52_target = target_end_date - 364 days; find nearest observation
     within 14 days → y52_target.
  7. Compute lag_days = (target_end_date - last_date).days, clamped to [0,400].
  8. If lag_days <= 30 and y52_target is not None: pred = 0.5 * trend_pred + 0.5 * y52_target.
  9. Else if y52_target is not None: weight = 14.0/(14.0 + lag_days);
     pred = weight * y52_target + (1-weight) * last_val.
  10. Else: pred = last_val.
  11. Clamp pred to [0, 50000]. Write to ./working/prediction.json.

Rationale: For short-lag origins (28/35), a linear trend over the last 6-8 weeks
captures acceleration/deceleration that a single-point seasonal ratio misses.
Blending the trend projection with the 52-week seasonal naive at 50/50 for short lag,
and falling back to seasonal-naive-dominant for long lag, should reduce MAE by
exploiting the recent slope signal. The parent's seasonal ratio (last_val * y52_target/y52_last)
cannot distinguish between steady rise and accelerating rise; the trend can.
"""

import json
import os
import math
import numpy as np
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

    # Step 4: Take last min(8, n) observations, fit OLS linear regression
    window_size = min(8, n)
    window_dates = dates[-window_size:]
    window_values = values[-window_size:]
    first_of_window_date = window_dates[0]

    # x = 0, 1, 2, ..., window_size-1 (weeks from first of window)
    x = np.arange(window_size, dtype=float)
    y = window_values

    # Fit OLS: y = a + b*x
    if window_size >= 2:
        b, a = np.polyfit(x, y, 1)
    else:
        a = float(y[0])
        b = 0.0

    # Step 5: Compute x_target and trend_pred
    x_target = (target_end_date - first_of_window_date).days / 7.0
    trend_pred = a + b * x_target
    trend_pred = max(0.0, min(50000.0, trend_pred))

    # Step 6: Find seasonal value at target time (52 weeks before target_end_date)
    t52_target = target_end_date - pd.Timedelta(days=364)
    y52_target = find_nearest_value(dates, values, t52_target, max_days=14)

    # Step 7: Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, min(400, lag_days))

    # Steps 8-10: Determine prediction based on lag
    if lag_days <= 30 and y52_target is not None:
        pred = 0.5 * trend_pred + 0.5 * y52_target
    elif y52_target is not None:
        weight = 14.0 / (14.0 + lag_days)
        pred = weight * y52_target + (1.0 - weight) * last_val
    else:
        pred = last_val

    # Step 11: Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0
    if pred > 50000.0:
        pred = 50000.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```