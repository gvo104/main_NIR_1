```python
"""
Seasonal-dominant weight for long-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the most recent observation.
  4. Compute t52 = target_end_date - 364 days (52 weeks). Find the nearest observation
     within 14 days of t52 → y52. If unavailable, set y52 = last_val.
  5. Compute lag_days = (target_end_date - last_date).days, clamped to >= 0.
  6. Compute base_weight = 14.0 / (14.0 + lag_days).
  7. If lag_days > 60 and y52 != last_val (a distinct seasonal point was found),
     set weight = max(base_weight, 0.5). Otherwise weight = base_weight.
  8. pred = (1.0 - weight) * last_val + weight * y52.
  9. Clamp to non-negative finite. Write to ./working/prediction.json.

Rationale:
  For long-lag origins (gap > 60 days), the last observation is often from a different
  flu season (e.g., spring tail) while the 52-week seasonal point is from the same season
  (winter) as the target. The parent's weight 14/(14+lag) ≈ 0.06 gives 94% weight to the
  irrelevant spring value. Raising the minimum seasonal weight to 0.5 when a valid distinct
  seasonal point exists should substantially reduce MAE on long-lag origins.

Control trace (target_end_date=2024-11-16, last_date=2024-04-27, last_val=2337,
y52=3422 at 2023-11-18): lag_days=203, base_weight=14/217≈0.0645, since lag>60 and
y52!=last_val, weight=max(0.0645,0.5)=0.5, pred=0.5*2337+0.5*3422=2879.5 > 2800. ✓
"""

import json
import os
import math
import pandas as pd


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
    last_val = values[-1]

    # Compute 52-week target
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find nearest observation to target_52w
    idx = dates.get_indexer([target_52w], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_52w).days)
        if diff_days <= 14:
            y52 = values[idx]
        else:
            y52 = last_val
    else:
        y52 = last_val

    # Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Compute base blend weight
    base_weight = 14.0 / (14.0 + lag_days)

    # Seasonal-dominant adjustment for long-lag origins
    if lag_days > 60 and abs(y52 - last_val) > 1e-9:
        weight = max(base_weight, 0.5)
    else:
        weight = base_weight

    # Blend
    pred = (1.0 - weight) * last_val + weight * y52

    # Clamp to non-negative finite
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```